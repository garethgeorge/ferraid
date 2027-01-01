#![forbid(unsafe_code)]
//! Bit-exact differential tests against compiled upstream **Intel ISA-L**
//! (`intel/isa-l` `erasure_code/ec_base.c`, `BSD-3-Clause`) executed as an
//! external C oracle subprocess over a binary stdin/stdout protocol.
//!
//! No `unsafe`, no `build.rs`, and no C toolchain is required for `cargo build`
//! or downstream crates. These differential tests are **mandatory by default**
//! and fail if no C compiler (`CC` / `cc`) is available; set
//! `FERRAID_SKIP_C_ORACLE=1` to explicitly opt out and skip them.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::LazyLock;

use ferraid_parity::{
    DataShard, DataSlot, Parities, ParityCode, ParityKind, ShardRole, SolveRequest, UpdateRequest,
    VerifyRequest,
};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngCore, SeedableRng};

const OP_ENCODE: u8 = 1;
const OP_RECONSTRUCT: u8 = 2;

const TAG_DATA: u8 = 0;
const TAG_PARITY: u8 = 1;

const STATUS_OK: u8 = 0;

const ALL_PARITY_SUBSETS: &[&[ParityKind]] = &[
    &[ParityKind::P],
    &[ParityKind::Q],
    &[ParityKind::R],
    &[ParityKind::P, ParityKind::Q],
    &[ParityKind::P, ParityKind::R],
    &[ParityKind::Q, ParityKind::R],
    &[ParityKind::P, ParityKind::Q, ParityKind::R],
];

const TEST_LENS: &[usize] = &[
    1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 512, 4096, 4097,
    8193,
];

const UNALIGNED_OFFSETS: &[usize] = &[0, 1, 3, 7];

const DIRTY_BYTE: u8 = 0xA5;

static ORACLE_BIN: LazyLock<Option<PathBuf>> = LazyLock::new(build_isal_oracle);

fn skip_c_oracle() -> bool {
    matches!(std::env::var("FERRAID_SKIP_C_ORACLE").as_deref(), Ok("1"))
}

fn build_isal_oracle() -> Option<PathBuf> {
    if skip_c_oracle() {
        eprintln!("skipping ISA-L C oracle differential tests: FERRAID_SKIP_C_ORACLE=1");
        return None;
    }

    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    match Command::new(&cc)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(st) if st.success() => {}
        _ => {
            panic!(
                "C compiler {:?} is unavailable (required for ISA-L C oracle differential tests; set FERRAID_SKIP_C_ORACLE=1 to skip)",
                cc
            );
        }
    }

    let vendor_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vendor");
    let isal_dir = vendor_dir.join("isa-l");
    let driver_c = vendor_dir.join("oracle_driver.c");
    let ec_base_c = isal_dir.join("ec_base.c");

    const COMPILE_FLAGS: &[&str] = &["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"];
    const EC_BASE_EXTRA_FLAGS: &[&str] = &["-Wno-unused-parameter"];
    const LINK_FLAGS: &[&str] = &["-std=c11", "-O2"];

    let mut hasher = DefaultHasher::new();
    cc.hash(&mut hasher);
    COMPILE_FLAGS.hash(&mut hasher);
    EC_BASE_EXTRA_FLAGS.hash(&mut hasher);
    LINK_FLAGS.hash(&mut hasher);
    std::fs::read(&driver_c)
        .expect("read oracle_driver.c")
        .hash(&mut hasher);
    let mut isal_files: Vec<PathBuf> = std::fs::read_dir(&isal_dir)
        .expect("read isa-l vendor dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    isal_files.sort();
    for path in &isal_files {
        path.file_name().hash(&mut hasher);
        std::fs::read(path)
            .expect("read isa-l source")
            .hash(&mut hasher);
    }
    let cache_key = hasher.finish();

    let out_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("ferraid-isal-oracle");
    std::fs::create_dir_all(&out_dir).expect("create oracle build directory");

    let bin = out_dir.join(format!("isal_oracle-{cache_key:016x}"));
    if bin.is_file() {
        return Some(bin);
    }

    let pid = std::process::id();
    let driver_o = out_dir.join(format!("oracle_driver.{pid}.o"));
    let ec_base_o = out_dir.join(format!("ec_base.{pid}.o"));
    let tmp_bin = out_dir.join(format!("isal_oracle.{pid}.tmp"));

    let compile_one = |src: &Path, obj: &Path, extra_flags: &[&str]| {
        let output = Command::new(&cc)
            .args(COMPILE_FLAGS)
            .args(extra_flags)
            .arg("-I")
            .arg(&isal_dir)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(obj)
            .output();
        let output = match output {
            Ok(out) => out,
            Err(err) => {
                let _ = std::fs::remove_file(obj);
                panic!("invoke C compiler: {err}");
            }
        };
        if !output.status.success() {
            let _ = std::fs::remove_file(&driver_o);
            let _ = std::fs::remove_file(&ec_base_o);
            panic!(
                "failed to compile {:?}:\nstdout:\n{}\nstderr:\n{}",
                src,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    };

    compile_one(&driver_c, &driver_o, &[]);
    // Upstream Intel ISA-L ec_base.c has one unused parameter (`vec`) in gf_vect_mad_base.
    compile_one(&ec_base_c, &ec_base_o, EC_BASE_EXTRA_FLAGS);

    let link = Command::new(&cc)
        .args(LINK_FLAGS)
        .arg(&driver_o)
        .arg(&ec_base_o)
        .arg("-o")
        .arg(&tmp_bin)
        .output();
    let _ = std::fs::remove_file(&driver_o);
    let _ = std::fs::remove_file(&ec_base_o);
    let link = match link {
        Ok(out) => out,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_bin);
            panic!("link ISA-L oracle: {err}");
        }
    };
    if !link.status.success() {
        let _ = std::fs::remove_file(&tmp_bin);
        panic!(
            "failed to link ISA-L oracle:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        );
    }

    if let Err(err) = std::fs::rename(&tmp_bin, &bin) {
        let _ = std::fs::remove_file(&tmp_bin);
        panic!("failed to atomically install ISA-L oracle {bin:?}: {err}");
    }

    Some(bin)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum TestShardId {
    Data(DataSlot),
    Parity(ParityKind),
}

struct IsalOracle {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
}

impl IsalOracle {
    fn spawn(bin: &Path) -> Self {
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn ISA-L oracle subprocess");
        let stdin = child.stdin.take().expect("oracle stdin");
        let stdout = child.stdout.take().expect("oracle stdout");
        Self {
            child,
            stdin: Some(stdin),
            stdout,
        }
    }

    fn write_topology(
        req: &mut Vec<u8>,
        data_slots: &[DataSlot],
        parity_kinds: &[ParityKind],
        len: usize,
    ) {
        req.push(u8::try_from(data_slots.len()).expect("data_slots len <= 255"));
        for &slot in data_slots {
            req.push(slot.get());
        }
        req.push(u8::try_from(parity_kinds.len()).expect("parity_kinds len <= 3"));
        for &kind in parity_kinds {
            req.push(u8::from(kind));
        }
        let len_u32 = u32::try_from(len).expect("len fits in u32");
        req.extend_from_slice(&len_u32.to_le_bytes());
    }

    fn encode(
        &mut self,
        data_slots: &[DataSlot],
        parity_kinds: &[ParityKind],
        len: usize,
        data: &[&[u8]],
    ) -> Vec<Vec<u8>> {
        assert_eq!(data_slots.len(), data.len());
        let mut req = Vec::with_capacity(16 + data_slots.len() + data.len() * len);
        req.push(OP_ENCODE);
        Self::write_topology(&mut req, data_slots, parity_kinds, len);
        for &shard in data {
            assert_eq!(shard.len(), len);
            req.extend_from_slice(shard);
        }

        let stdin = self.stdin.as_mut().expect("oracle stdin open");
        stdin.write_all(&req).expect("write encode request");
        stdin.flush().expect("flush encode request");

        let mut status = [0u8; 1];
        self.stdout
            .read_exact(&mut status)
            .expect("read encode status");
        assert_eq!(status[0], STATUS_OK, "ISA-L oracle encode failed");

        let mut out = Vec::with_capacity(parity_kinds.len());
        for _ in parity_kinds {
            let mut buf = vec![0u8; len];
            self.stdout
                .read_exact(&mut buf)
                .expect("read encoded parity bytes");
            out.push(buf);
        }
        out
    }

    fn reconstruct(
        &mut self,
        data_slots: &[DataSlot],
        parity_kinds: &[ParityKind],
        len: usize,
        present: &[(TestShardId, &[u8])],
        missing_ids: &[TestShardId],
    ) -> Vec<Vec<u8>> {
        let mut req = Vec::with_capacity(32 + data_slots.len() + present.len() * (2 + len));
        req.push(OP_RECONSTRUCT);
        Self::write_topology(&mut req, data_slots, parity_kinds, len);
        req.push(u8::try_from(present.len()).expect("present len <= 258"));
        for &(id, _) in present {
            match id {
                TestShardId::Data(slot) => {
                    req.push(TAG_DATA);
                    req.push(slot.get());
                }
                TestShardId::Parity(kind) => {
                    req.push(TAG_PARITY);
                    req.push(u8::from(kind));
                }
            }
        }
        for &(_, bytes) in present {
            assert_eq!(bytes.len(), len);
            req.extend_from_slice(bytes);
        }
        req.push(u8::try_from(missing_ids.len()).expect("missing len <= 3"));
        for &id in missing_ids {
            match id {
                TestShardId::Data(slot) => {
                    req.push(TAG_DATA);
                    req.push(slot.get());
                }
                TestShardId::Parity(kind) => {
                    req.push(TAG_PARITY);
                    req.push(u8::from(kind));
                }
            }
        }

        let stdin = self.stdin.as_mut().expect("oracle stdin open");
        stdin.write_all(&req).expect("write reconstruct request");
        stdin.flush().expect("flush reconstruct request");

        let mut status = [0u8; 1];
        self.stdout
            .read_exact(&mut status)
            .expect("read reconstruct status");
        assert_eq!(status[0], STATUS_OK, "ISA-L oracle reconstruct failed");

        let mut out = Vec::with_capacity(missing_ids.len());
        for _ in missing_ids {
            let mut buf = vec![0u8; len];
            self.stdout
                .read_exact(&mut buf)
                .expect("read reconstructed shard bytes");
            out.push(buf);
        }
        out
    }
}

impl Drop for IsalOracle {
    fn drop(&mut self) {
        // Close stdin first so the oracle loop observes EOF and exits cleanly.
        drop(self.stdin.take());
        let _ = self.child.wait();
    }
}

thread_local! {
    static THREAD_ORACLE: RefCell<Option<IsalOracle>> = const { RefCell::new(None) };
}

/// Run `f` against a persistent per-thread compiled Intel ISA-L subprocess.
/// Returns `None` only when `FERRAID_SKIP_C_ORACLE=1` is explicitly set.
fn with_oracle<R>(f: impl FnOnce(&mut IsalOracle) -> R) -> Option<R> {
    let bin = ORACLE_BIN.as_ref()?;
    Some(THREAD_ORACLE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let oracle = slot.get_or_insert_with(|| IsalOracle::spawn(bin));
        f(oracle)
    }))
}

fn ds(slot: u8) -> DataSlot {
    DataSlot::new(slot).expect("valid DataSlot 0..=254")
}

fn gen_shards(n: usize, len: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let mut v = vec![0u8; len];
            rng.fill_bytes(&mut v);
            v
        })
        .collect()
}

/// Wrap each shard inside a padded backing buffer at the given byte offset so
/// callers can exercise unaligned sub-slices (`&buf[offset..offset + len]`).
fn pad_with_offset(shards: &[Vec<u8>], offset: usize) -> Vec<Vec<u8>> {
    shards
        .iter()
        .map(|s| {
            let mut backed = vec![0x5Eu8; offset + s.len() + 1];
            backed[offset..offset + s.len()].copy_from_slice(s);
            backed
        })
        .collect()
}

fn dirty_buf(len: usize, offset: usize) -> Vec<u8> {
    vec![DIRTY_BYTE; offset + len + 1]
}

fn pick_slots(n: usize, sparse: bool, rng: &mut StdRng) -> Vec<DataSlot> {
    if sparse {
        let mut pool: Vec<u8> = (0..=DataSlot::MAX).collect();
        pool.shuffle(rng);
        pool.into_iter().take(n).map(ds).collect()
    } else {
        (0..n).map(|i| ds(i as u8)).collect()
    }
}

fn full_shard_data(
    id: TestShardId,
    slots: &[DataSlot],
    data: &[Vec<u8>],
    kinds: &[ParityKind],
    parity: &[Vec<u8>],
) -> Vec<u8> {
    match id {
        TestShardId::Data(s) => {
            let idx = slots.iter().position(|&x| x == s).expect("slot present");
            data[idx].clone()
        }
        TestShardId::Parity(k) => {
            let idx = kinds.iter().position(|&x| x == k).expect("kind present");
            parity[idx].clone()
        }
    }
}

#[test]
fn unraid_disk1_p_equals_q_and_disk2_differs() {
    with_oracle(|oracle| {
        let len = 129;
        let mut d0 = gen_shards(1, len, 0xD1_5C).pop().unwrap();
        // Pin first two bytes so Q = 2 * D0 is verified directly without any Rust GF helper.
        d0[0] = 0x01;
        d0[1] = 0x80;

        // DataSlot(0) (Unraid disk1): P == D0 and Q == 2^0 * D0 == D0.
        let isal_1 = oracle.encode(&[ds(0)], &[ParityKind::P, ParityKind::Q], len, &[&d0]);
        assert_eq!(isal_1[0], d0);
        assert_eq!(isal_1[1], d0);

        let code1 = ParityCode::with_slots(&[ds(0)], &[ParityKind::P, ParityKind::Q]).unwrap();
        let mut p1 = vec![DIRTY_BYTE; len];
        let mut q1 = vec![DIRTY_BYTE; len];
        code1
            .solve(SolveRequest {
                data: &mut [DataShard::new(ds(0), ShardRole::Input(&d0))],
                parity: Parities {
                    p: ShardRole::Output(&mut p1),
                    q: ShardRole::Output(&mut q1),
                    r: ShardRole::Absent,
                },
            })
            .unwrap();
        assert_eq!(p1, isal_1[0]);
        assert_eq!(q1, isal_1[1]);

        // DataSlot(1) (Unraid disk2): P == D0 and Q == 2^1 * D0 != P.
        let isal_2 = oracle.encode(&[ds(1)], &[ParityKind::P, ParityKind::Q], len, &[&d0]);
        assert_eq!(isal_2[0], d0);
        assert_ne!(isal_2[1], isal_2[0]);
        assert_eq!(isal_2[1][0], 0x02);
        assert_eq!(isal_2[1][1], 0x1D);

        let code2 = ParityCode::with_slots(&[ds(1)], &[ParityKind::P, ParityKind::Q]).unwrap();
        let mut p2 = vec![DIRTY_BYTE; len];
        let mut q2 = vec![DIRTY_BYTE; len];
        code2
            .solve(SolveRequest {
                data: &mut [DataShard::new(ds(1), ShardRole::Input(&d0))],
                parity: Parities {
                    p: ShardRole::Output(&mut p2),
                    q: ShardRole::Output(&mut q2),
                    r: ShardRole::Absent,
                },
            })
            .unwrap();
        assert_eq!(p2, isal_2[0]);
        assert_eq!(q2, isal_2[1]);
    });
}

#[test]
fn unraid_nonraid_28_slot_sparse_golden_check() {
    with_oracle(|oracle| {
        let len = 517;
        // Unraid slots {1, 5, 28} -> 0-based DataSlot {0, 4, 27}
        let slots = [ds(0), ds(4), ds(27)];
        let kinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
        let data = gen_shards(3, len, 0xA1_BA);
        let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();

        let isal_par = oracle.encode(&slots, &kinds, len, &data_refs);

        let code = ParityCode::with_slots(&slots, &kinds).unwrap();
        let mut d_shards: Vec<DataShard<ShardRole<'_>>> = slots
            .iter()
            .zip(data.iter())
            .map(|(&s, b)| DataShard::new(s, ShardRole::Input(b)))
            .collect();
        let mut p = vec![DIRTY_BYTE; len];
        let mut q = vec![DIRTY_BYTE; len];
        let mut r = vec![DIRTY_BYTE; len];
        code.solve(SolveRequest {
            data: &mut d_shards,
            parity: Parities {
                p: ShardRole::Output(&mut p),
                q: ShardRole::Output(&mut q),
                r: ShardRole::Output(&mut r),
            },
        })
        .unwrap();

        assert_eq!(p, isal_par[0]);
        assert_eq!(q, isal_par[1]);
        assert_eq!(r, isal_par[2]);
    });
}

#[test]
fn max_data_disks_255_matches_isal() {
    with_oracle(|oracle| {
        let n = 255;
        let len = 67;
        let slots: Vec<DataSlot> = (0..n).map(|i| ds(i as u8)).collect();
        let kinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
        let data = gen_shards(n, len, 0x255_003);
        let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();

        let isal_par = oracle.encode(&slots, &kinds, len, &data_refs);

        let code = ParityCode::new(n, 3).unwrap();
        let mut d_shards: Vec<DataShard<ShardRole<'_>>> = slots
            .iter()
            .zip(data.iter())
            .map(|(&s, b)| DataShard::new(s, ShardRole::Input(b)))
            .collect();
        let mut p = vec![DIRTY_BYTE; len];
        let mut q = vec![DIRTY_BYTE; len];
        let mut r = vec![DIRTY_BYTE; len];
        code.solve(SolveRequest {
            data: &mut d_shards,
            parity: Parities {
                p: ShardRole::Output(&mut p),
                q: ShardRole::Output(&mut q),
                r: ShardRole::Output(&mut r),
            },
        })
        .unwrap();
        assert_eq!(p, isal_par[0]);
        assert_eq!(q, isal_par[1]);
        assert_eq!(r, isal_par[2]);

        let v_shards: Vec<DataShard<Option<&[u8]>>> = slots
            .iter()
            .zip(data.iter())
            .map(|(&s, b)| DataShard::new(s, Some(b.as_slice())))
            .collect();
        let valid = code
            .verify(VerifyRequest {
                data: &v_shards,
                parity: Parities {
                    p: Some(&p),
                    q: Some(&q),
                    r: Some(&r),
                },
            })
            .unwrap();
        assert!(valid);

        // Case 1: Reconstruct {0, 127, 254}.
        let miss_1 = [
            TestShardId::Data(ds(0)),
            TestShardId::Data(ds(127)),
            TestShardId::Data(ds(254)),
        ];
        let present_1: Vec<(TestShardId, &[u8])> = slots
            .iter()
            .zip(data.iter())
            .filter(|&(&s, _)| !miss_1.contains(&TestShardId::Data(s)))
            .map(|(&s, b)| (TestShardId::Data(s), b.as_slice()))
            .chain([
                (TestShardId::Parity(ParityKind::P), p.as_slice()),
                (TestShardId::Parity(ParityKind::Q), q.as_slice()),
                (TestShardId::Parity(ParityKind::R), r.as_slice()),
            ])
            .collect();
        let isal_rec_1 = oracle.reconstruct(&slots, &kinds, len, &present_1, &miss_1);
        let mut rec_d0 = vec![DIRTY_BYTE; len];
        let mut rec_d127 = vec![DIRTY_BYTE; len];
        let mut rec_d254 = vec![DIRTY_BYTE; len];
        {
            let mut r0 = Some(rec_d0.as_mut_slice());
            let mut r127 = Some(rec_d127.as_mut_slice());
            let mut r254 = Some(rec_d254.as_mut_slice());
            let mut req_data: Vec<DataShard<ShardRole<'_>>> = slots
                .iter()
                .zip(data.iter())
                .map(|(&s, b)| {
                    let role = if s == ds(0) {
                        ShardRole::Output(r0.take().unwrap())
                    } else if s == ds(127) {
                        ShardRole::Output(r127.take().unwrap())
                    } else if s == ds(254) {
                        ShardRole::Output(r254.take().unwrap())
                    } else {
                        ShardRole::Input(b)
                    };
                    DataShard::new(s, role)
                })
                .collect();
            code.solve(SolveRequest {
                data: &mut req_data,
                parity: Parities {
                    p: ShardRole::Input(&p),
                    q: ShardRole::Input(&q),
                    r: ShardRole::Input(&r),
                },
            })
            .unwrap();
        }
        assert_eq!(rec_d0, data[0]);
        assert_eq!(rec_d127, data[127]);
        assert_eq!(rec_d254, data[254]);
        assert_eq!(rec_d0, isal_rec_1[0]);
        assert_eq!(rec_d127, isal_rec_1[1]);
        assert_eq!(rec_d254, isal_rec_1[2]);

        // Case 2: Reconstruct {0, 254, Q}.
        let miss_2 = [
            TestShardId::Data(ds(0)),
            TestShardId::Data(ds(254)),
            TestShardId::Parity(ParityKind::Q),
        ];
        let present_2: Vec<(TestShardId, &[u8])> = slots
            .iter()
            .zip(data.iter())
            .filter(|&(&s, _)| s != ds(0) && s != ds(254))
            .map(|(&s, b)| (TestShardId::Data(s), b.as_slice()))
            .chain([
                (TestShardId::Parity(ParityKind::P), p.as_slice()),
                (TestShardId::Parity(ParityKind::R), r.as_slice()),
            ])
            .collect();
        let isal_rec_2 = oracle.reconstruct(&slots, &kinds, len, &present_2, &miss_2);
        let mut rec_d0 = vec![DIRTY_BYTE; len];
        let mut rec_d254 = vec![DIRTY_BYTE; len];
        let mut rec_q = vec![DIRTY_BYTE; len];
        {
            let mut r0 = Some(rec_d0.as_mut_slice());
            let mut r254 = Some(rec_d254.as_mut_slice());
            let mut req_data: Vec<DataShard<ShardRole<'_>>> = slots
                .iter()
                .zip(data.iter())
                .map(|(&s, b)| {
                    let role = if s == ds(0) {
                        ShardRole::Output(r0.take().unwrap())
                    } else if s == ds(254) {
                        ShardRole::Output(r254.take().unwrap())
                    } else {
                        ShardRole::Input(b)
                    };
                    DataShard::new(s, role)
                })
                .collect();
            code.solve(SolveRequest {
                data: &mut req_data,
                parity: Parities {
                    p: ShardRole::Input(&p),
                    q: ShardRole::Output(&mut rec_q),
                    r: ShardRole::Input(&r),
                },
            })
            .unwrap();
        }
        assert_eq!(rec_d0, data[0]);
        assert_eq!(rec_d254, data[254]);
        assert_eq!(rec_q, q);
        assert_eq!(rec_d0, isal_rec_2[0]);
        assert_eq!(rec_d254, isal_rec_2[1]);
        assert_eq!(rec_q, isal_rec_2[2]);
    });
}

#[test]
fn degraded_verify_matches_isal_oracle() {
    with_oracle(|oracle| {
        let len = 131;
        let offset = 3;
        let topologies: &[&[u8]] = &[&[0, 1, 2, 3], &[0, 5, 27, 254]];
        let cases: &[(&[ParityKind], &[usize])] = &[
            (&[ParityKind::P, ParityKind::Q], &[0]),
            (&[ParityKind::P, ParityKind::R], &[1]),
            (&[ParityKind::Q, ParityKind::R], &[3]),
            (&[ParityKind::P, ParityKind::Q, ParityKind::R], &[2]),
            (&[ParityKind::P, ParityKind::Q, ParityKind::R], &[0, 3]),
            (&[ParityKind::P, ParityKind::Q, ParityKind::R], &[1, 2]),
        ];

        for (t_idx, &raw_slots) in topologies.iter().enumerate() {
            let slots: Vec<DataSlot> = raw_slots.iter().map(|&s| ds(s)).collect();
            let data = gen_shards(slots.len(), len, 0xDE6A_0000 + t_idx as u64);
            let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
            let data_backed = pad_with_offset(&data, offset);

            for &(kinds, missing_indices) in cases {
                let isal_par = oracle.encode(&slots, kinds, len, &data_refs);
                let par_backed = pad_with_offset(&isal_par, offset);
                let code = ParityCode::with_slots(&slots, kinds).unwrap();

                let v_data: Vec<DataShard<Option<&[u8]>>> = slots
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let role = if missing_indices.contains(&i) {
                            None
                        } else {
                            Some(&data_backed[i][offset..offset + len])
                        };
                        DataShard::new(s, role)
                    })
                    .collect();

                let mut v_par: Parities<Option<&[u8]>> = Parities::default();
                for (pi, &kind) in kinds.iter().enumerate() {
                    v_par[kind] = Some(&par_backed[pi][offset..offset + len]);
                }

                assert!(
                    code.verify(VerifyRequest {
                        data: &v_data,
                        parity: v_par,
                    })
                    .unwrap(),
                    "clean degraded verify failed: slots={raw_slots:?} kinds={kinds:?} missing={missing_indices:?}"
                );

                // Flip a single bit in each present check parity shard and verify failure.
                for (pi, &corrupt_kind) in kinds.iter().enumerate() {
                    let mut bad_par = par_backed.clone();
                    bad_par[pi][offset + len / 2] ^= 0x01;
                    let mut bad_v_par: Parities<Option<&[u8]>> = Parities::default();
                    for (pj, &kind) in kinds.iter().enumerate() {
                        bad_v_par[kind] = Some(&bad_par[pj][offset..offset + len]);
                    }
                    assert!(
                        !code
                            .verify(VerifyRequest {
                                data: &v_data,
                                parity: bad_v_par,
                            })
                            .unwrap(),
                        "corrupted {corrupt_kind:?} not detected: slots={raw_slots:?} kinds={kinds:?} missing={missing_indices:?}"
                    );
                }
            }
        }
    });
}

#[test]
fn all_subsets_recovery_deterministic_sweep() {
    with_oracle(|oracle| {
        let len = 49;
        let offset = 3;
        let mut rng = StdRng::seed_from_u64(0x5EED_15A1);

        // Include N=1 all-data-erased across every parity subset, plus sparse multi-disk
        // layouts covering slot 254.
        let topologies: &[&[u8]] = &[&[0], &[254], &[0, 5, 27], &[3, 19, 128, 254]];

        for &raw_slots in topologies {
            let slots: Vec<DataSlot> = raw_slots.iter().map(|&s| ds(s)).collect();
            let data = gen_shards(slots.len(), len, rng.random());
            let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();

            for &kinds in ALL_PARITY_SUBSETS {
                let isal_par = oracle.encode(&slots, kinds, len, &data_refs);
                let code = ParityCode::with_slots(&slots, kinds).unwrap();

                let all_ids: Vec<TestShardId> = slots
                    .iter()
                    .map(|&s| TestShardId::Data(s))
                    .chain(kinds.iter().map(|&k| TestShardId::Parity(k)))
                    .collect();

                for erasures in 1..=kinds.len() {
                    // Build all combinations of size `erasures` to cover pure data,
                    // pure parity, and mixed erasures exhaustively for N <= 4.
                    let mut combo = Vec::new();
                    let mut all_combos = Vec::new();
                    collect_combos(&all_ids, erasures, 0, &mut combo, &mut all_combos);

                    for missing_ids in all_combos {
                        let miss_set: BTreeSet<TestShardId> = missing_ids.iter().copied().collect();
                        let present_raw: Vec<(TestShardId, Vec<u8>)> = all_ids
                            .iter()
                            .copied()
                            .filter(|id| !miss_set.contains(id))
                            .map(|id| (id, full_shard_data(id, &slots, &data, kinds, &isal_par)))
                            .collect();
                        let present_backed: Vec<Vec<u8>> = present_raw
                            .iter()
                            .map(|(_, b)| {
                                let mut v = vec![0x7Eu8; offset + b.len() + 1];
                                v[offset..offset + b.len()].copy_from_slice(b);
                                v
                            })
                            .collect();
                        let present: Vec<(TestShardId, &[u8])> = present_raw
                            .iter()
                            .zip(present_backed.iter())
                            .map(|(&(id, _), backed)| (id, &backed[offset..offset + len]))
                            .collect();

                        let isal_rec =
                            oracle.reconstruct(&slots, kinds, len, &present, &missing_ids);

                        let mut out_backed: Vec<Vec<u8>> = (0..missing_ids.len())
                            .map(|_| dirty_buf(len, offset))
                            .collect();
                        {
                            let mut out_slices: Vec<Option<&mut [u8]>> = out_backed
                                .iter_mut()
                                .map(|b| Some(&mut b[offset..offset + len]))
                                .collect();
                            let mut req_data: Vec<DataShard<ShardRole<'_>>> =
                                Vec::with_capacity(slots.len());
                            let mut req_parity: Parities<ShardRole<'_>> = Parities::default();

                            for &(id, bytes) in &present {
                                match id {
                                    TestShardId::Data(s) => {
                                        req_data.push(DataShard::new(s, ShardRole::Input(bytes)));
                                    }
                                    TestShardId::Parity(k) => {
                                        req_parity[k] = ShardRole::Input(bytes);
                                    }
                                }
                            }
                            for (i, &id) in missing_ids.iter().enumerate() {
                                let buf = out_slices[i].take().unwrap();
                                match id {
                                    TestShardId::Data(s) => {
                                        req_data.push(DataShard::new(s, ShardRole::Output(buf)));
                                    }
                                    TestShardId::Parity(k) => {
                                        req_parity[k] = ShardRole::Output(buf);
                                    }
                                }
                            }

                            code.solve(SolveRequest {
                                data: &mut req_data,
                                parity: req_parity,
                            })
                            .unwrap();
                        }

                        for (i, &id) in missing_ids.iter().enumerate() {
                            let expected = full_shard_data(id, &slots, &data, kinds, &isal_par);
                            let got = &out_backed[i][offset..offset + len];
                            assert_eq!(
                                got,
                                expected.as_slice(),
                                "truth mismatch: slots={raw_slots:?} kinds={kinds:?} missing={missing_ids:?}"
                            );
                            assert_eq!(
                                got,
                                isal_rec[i].as_slice(),
                                "ISA-L mismatch: slots={raw_slots:?} kinds={kinds:?} missing={missing_ids:?}"
                            );
                        }
                    }
                }
            }
        }
    });
}

fn collect_combos(
    ids: &[TestShardId],
    k: usize,
    start: usize,
    cur: &mut Vec<TestShardId>,
    out: &mut Vec<Vec<TestShardId>>,
) {
    if cur.len() == k {
        out.push(cur.clone());
        return;
    }
    let need = k - cur.len();
    for i in start..=ids.len().saturating_sub(need) {
        cur.push(ids[i]);
        collect_combos(ids, k, i + 1, cur, out);
        cur.pop();
    }
}

/// Dense and sparse encode across all 7 parity subsets, SIMD-boundary lengths,
/// permuted shard orderings, unaligned sub-slices, and dirty 0xA5 output buffers.
#[test]
fn prop_dense_and_sparse_encode_matches_isal() {
    let generator = (
        (
            1usize..=16,
            0usize..ALL_PARITY_SUBSETS.len(),
            0usize..TEST_LENS.len(),
        ),
        (
            0usize..UNALIGNED_OFFSETS.len(),
            bolero::produce::<bool>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_dense_and_sparse_encode_matches_isal")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(|&((n, subset_idx, len_idx), (offset_idx, sparse, seed))| {
            let len = TEST_LENS[len_idx];
            let offset = UNALIGNED_OFFSETS[offset_idx];
            let kinds = ALL_PARITY_SUBSETS[subset_idx];
            let mut rng = StdRng::seed_from_u64(seed);
            let slots = pick_slots(n, sparse, &mut rng);
            let data = gen_shards(n, len, rng.random());

            let Some(()) = with_oracle(|oracle| {
                let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
                let isal_par = oracle.encode(&slots, kinds, len, &data_refs);

                // Permute both input data order and output parity order.
                let mut data_order: Vec<usize> = (0..n).collect();
                data_order.shuffle(&mut rng);
                let mut parity_order: Vec<usize> = (0..kinds.len()).collect();
                parity_order.shuffle(&mut rng);

                let backed_data = pad_with_offset(&data, offset);
                let mut d_shards: Vec<DataShard<ShardRole<'_>>> = data_order
                    .iter()
                    .map(|&i| {
                        DataShard::new(
                            slots[i],
                            ShardRole::Input(&backed_data[i][offset..offset + len]),
                        )
                    })
                    .collect();

                let mut out_backed: Vec<Vec<u8>> =
                    (0..kinds.len()).map(|_| dirty_buf(len, offset)).collect();
                let mut p_out: Parities<ShardRole<'_>> = Parities::default();
                for (&pi, backed) in parity_order.iter().zip(out_backed.iter_mut()) {
                    p_out[kinds[pi]] = ShardRole::Output(&mut backed[offset..offset + len]);
                }

                let code = ParityCode::with_slots(&slots, kinds).unwrap();
                code.solve(SolveRequest {
                    data: &mut d_shards,
                    parity: p_out,
                })
                .unwrap();

                for (pos, &pi) in parity_order.iter().enumerate() {
                    assert_eq!(
                        &out_backed[pos][offset..offset + len],
                        isal_par[pi].as_slice()
                    );
                }
            }) else {
                return;
            };
        });
}

/// Random erasure recovery across all 7 parity subsets, dense and sparse slots
/// in `0..=254`, mixed data+parity erasures, shuffled shard orders, unaligned
/// sub-slices, and dirty 0xA5 output buffers.
#[test]
fn prop_all_subsets_recovery_matches_isal() {
    let generator = (
        (
            1usize..=12,
            0usize..ALL_PARITY_SUBSETS.len(),
            0usize..TEST_LENS.len(),
            0usize..UNALIGNED_OFFSETS.len(),
        ),
        (
            bolero::produce::<bool>(),
            1usize..=3,
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_all_subsets_recovery_matches_isal")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&((n, subset_idx, len_idx, offset_idx), (sparse, erasure_pick, seed))| {
                let len = TEST_LENS[len_idx];
                let offset = UNALIGNED_OFFSETS[offset_idx];
                let kinds = ALL_PARITY_SUBSETS[subset_idx];
                let erasures = erasure_pick.min(kinds.len());
                let mut rng = StdRng::seed_from_u64(seed);
                let slots = pick_slots(n, sparse, &mut rng);
                let data = gen_shards(n, len, rng.random());

                let Some(()) = with_oracle(|oracle| {
                    let data_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
                    let isal_par = oracle.encode(&slots, kinds, len, &data_refs);

                    let mut all_ids: Vec<TestShardId> = slots
                        .iter()
                        .map(|&s| TestShardId::Data(s))
                        .chain(kinds.iter().map(|&k| TestShardId::Parity(k)))
                        .collect();
                    all_ids.shuffle(&mut rng);
                    let missing_ids: Vec<TestShardId> = all_ids[..erasures].to_vec();
                    let present_ids: Vec<TestShardId> = all_ids[erasures..].to_vec();

                    let present_raw: Vec<Vec<u8>> = present_ids
                        .iter()
                        .map(|&id| full_shard_data(id, &slots, &data, kinds, &isal_par))
                        .collect();
                    let present_backed = pad_with_offset(&present_raw, offset);
                    let present: Vec<(TestShardId, &[u8])> = present_ids
                        .iter()
                        .zip(present_backed.iter())
                        .map(|(&id, backed)| (id, &backed[offset..offset + len]))
                        .collect();

                    let isal_rec = oracle.reconstruct(&slots, kinds, len, &present, &missing_ids);

                    let mut out_backed: Vec<Vec<u8>> = (0..missing_ids.len())
                        .map(|_| dirty_buf(len, offset))
                        .collect();
                    {
                        let mut out_slices: Vec<Option<&mut [u8]>> = out_backed
                            .iter_mut()
                            .map(|b| Some(&mut b[offset..offset + len]))
                            .collect();
                        let mut req_data: Vec<DataShard<ShardRole<'_>>> =
                            Vec::with_capacity(slots.len());
                        let mut req_parity: Parities<ShardRole<'_>> = Parities::default();

                        for &(id, bytes) in &present {
                            match id {
                                TestShardId::Data(s) => {
                                    req_data.push(DataShard::new(s, ShardRole::Input(bytes)));
                                }
                                TestShardId::Parity(k) => {
                                    req_parity[k] = ShardRole::Input(bytes);
                                }
                            }
                        }
                        for (i, &id) in missing_ids.iter().enumerate() {
                            let buf = out_slices[i].take().unwrap();
                            match id {
                                TestShardId::Data(s) => {
                                    req_data.push(DataShard::new(s, ShardRole::Output(buf)));
                                }
                                TestShardId::Parity(k) => {
                                    req_parity[k] = ShardRole::Output(buf);
                                }
                            }
                        }
                        req_data.shuffle(&mut rng);

                        let code = ParityCode::with_slots(&slots, kinds).unwrap();
                        code.solve(SolveRequest {
                            data: &mut req_data,
                            parity: req_parity,
                        })
                        .unwrap();
                    }

                    for (i, &id) in missing_ids.iter().enumerate() {
                        let expected = full_shard_data(id, &slots, &data, kinds, &isal_par);
                        assert_eq!(&out_backed[i][offset..offset + len], expected.as_slice());
                        assert_eq!(&out_backed[i][offset..offset + len], isal_rec[i].as_slice());
                    }
                }) else {
                    return;
                };
            },
        );
}

/// Multi-step `update` (delta RMW) verified bit-exact against full ISA-L re-encode.
#[test]
fn prop_apply_delta_matches_isal_encode() {
    let generator = (
        (
            1usize..=12,
            0usize..ALL_PARITY_SUBSETS.len(),
            0usize..TEST_LENS.len(),
            0usize..UNALIGNED_OFFSETS.len(),
        ),
        (
            1usize..=6,
            bolero::produce::<bool>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_apply_delta_matches_isal_encode")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&((n, subset_idx, len_idx, offset_idx), (steps, sparse, seed))| {
                let len = TEST_LENS[len_idx];
                let offset = UNALIGNED_OFFSETS[offset_idx];
                let kinds = ALL_PARITY_SUBSETS[subset_idx];
                let mut rng = StdRng::seed_from_u64(seed);
                let slots = pick_slots(n, sparse, &mut rng);
                let mut data = gen_shards(n, len, rng.random());

                let Some(()) = with_oracle(|oracle| {
                    let code = ParityCode::with_slots(&slots, kinds).unwrap();

                    let init_refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
                    let init_par = oracle.encode(&slots, kinds, len, &init_refs);
                    let mut par_backed = pad_with_offset(&init_par, offset);

                    for _ in 0..steps {
                        let idx = rng.random_range(0..n);
                        let mut new_shard = vec![0u8; len];
                        rng.fill_bytes(&mut new_shard);

                        let mut old_backed = vec![0x3Cu8; offset + len + 1];
                        old_backed[offset..offset + len].copy_from_slice(&data[idx]);
                        let mut new_backed = vec![0x71u8; offset + len + 1];
                        new_backed[offset..offset + len].copy_from_slice(&new_shard);

                        let mut par_opt: Parities<Option<&mut [u8]>> = Parities::default();
                        for (pi, backed) in par_backed.iter_mut().enumerate() {
                            par_opt[kinds[pi]] = Some(&mut backed[offset..offset + len]);
                        }

                        code.update(UpdateRequest {
                            slot: slots[idx],
                            old: &old_backed[offset..offset + len],
                            new: &new_backed[offset..offset + len],
                            parity: par_opt,
                        })
                        .unwrap();

                        // `old` must never be mutated.
                        assert_eq!(&old_backed[offset..offset + len], data[idx].as_slice());

                        data[idx] = new_shard;
                        let refs: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
                        let isal_par = oracle.encode(&slots, kinds, len, &refs);
                        for (pi, expected) in isal_par.iter().enumerate() {
                            assert_eq!(&par_backed[pi][offset..offset + len], expected.as_slice());
                        }
                    }
                }) else {
                    return;
                };
            },
        );
}

/// `update` with `old = zero` and `new = delta` verified bit-exact against upstream
/// ISA-L single-shard `encode` across all 7 parity subsets, dense/sparse slots,
/// unaligned sub-slices, and permuted parity output order.
#[test]
fn prop_encode_delta_matches_isal() {
    let generator = (
        (
            1usize..=12,
            0usize..ALL_PARITY_SUBSETS.len(),
            0usize..TEST_LENS.len(),
        ),
        (
            0usize..UNALIGNED_OFFSETS.len(),
            bolero::produce::<bool>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_encode_delta_matches_isal")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(|&((n, subset_idx, len_idx), (offset_idx, sparse, seed))| {
            let len = TEST_LENS[len_idx];
            let offset = UNALIGNED_OFFSETS[offset_idx];
            let kinds = ALL_PARITY_SUBSETS[subset_idx];
            let mut rng = StdRng::seed_from_u64(seed);
            let slots = pick_slots(n, sparse, &mut rng);
            let data = gen_shards(n, len, rng.random());

            let Some(()) = with_oracle(|oracle| {
                let code = ParityCode::with_slots(&slots, kinds).unwrap();

                let idx = rng.random_range(0..n);
                let mut new_shard = vec![0u8; len];
                rng.fill_bytes(&mut new_shard);

                let zero_backed = vec![0u8; offset + len + 1];
                let mut delta_backed = vec![0x3Cu8; offset + len + 1];
                for i in 0..len {
                    delta_backed[offset + i] = data[idx][i] ^ new_shard[i];
                }
                let zero_slice = &zero_backed[offset..offset + len];
                let delta_slice = &delta_backed[offset..offset + len];

                let isal_delta = oracle.encode(&[slots[idx]], kinds, len, &[delta_slice]);

                let mut parity_order: Vec<usize> = (0..kinds.len()).collect();
                parity_order.shuffle(&mut rng);

                let mut pd_backed: Vec<Vec<u8>> = (0..kinds.len())
                    .map(|_| vec![0u8; offset + len + 1])
                    .collect();
                let mut pd_opt: Parities<Option<&mut [u8]>> = Parities::default();
                for (&pi, backed) in parity_order.iter().zip(pd_backed.iter_mut()) {
                    pd_opt[kinds[pi]] = Some(&mut backed[offset..offset + len]);
                }

                code.update(UpdateRequest {
                    slot: slots[idx],
                    old: zero_slice,
                    new: delta_slice,
                    parity: pd_opt,
                })
                .unwrap();

                for (pos, &pi) in parity_order.iter().enumerate() {
                    assert_eq!(
                        &pd_backed[pos][offset..offset + len],
                        isal_delta[pi].as_slice()
                    );
                }
            }) else {
                return;
            };
        });
}
