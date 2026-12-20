//! Deterministic simulator tests for partial-granule geometry, epoch-bound
//! intent logs, and external-intent degradation & boot recovery:
//!
//! 1. Partial final granule clamping across RMW writes, degraded reads, crash +
//!    `recover`, `rebuild` (both data and parity targets), and `scrub` repair:
//!    - `P = 1` XOR (`[132 KiB, 68 KiB]` + `132 KiB` parity, 64 KiB granule,
//!      4 KiB `io_align`, final `span = 4 KiB`)
//!    - `P = 2` Reed-Solomon (`[132 KiB, 68 KiB, 100 KiB]` + `2 × 132 KiB`
//!      parity, 64 KiB granule, 4 KiB `io_align`, final `span = 4 KiB`)
//!    - `512 B`-aligned non-4K tail (`[65_536 + 512]` and `P = 2` RS
//!      `[65_536 + 512, 512]` with `atomic_unit = 512`, final `span = 512 B`)
//! 2. Epoch-bound `IntentLog` header (`IntentHeaderPage`, `SealedPage`, `parity_epoch: u64`):
//!    - round-trip across create, mark, clear, clean shutdown, and reopen
//!    - legacy SVP v1 header & bad-magic/version v2 header rejected (`IntentError::NoValidHeader`)
//!    - epoch mismatch detection & all-dirty recreation at new epoch
//! 3. `IntentLocation::External` `intent_degraded` resilience on fatal `EIO`:
//!    - `ExternalIntentErrorPolicy::DegradeIntent` (writes continue, parity HDD
//!      stays `Healthy`, `intent_degraded == true`, `clear_idle` & `settle`
//!      refuse to clear/mark clean, crash + recreate all-dirty + `recover`
//!      restores 100% consistent parity, `replace_log` resets `intent_degraded`)
//!    - `ExternalIntentErrorPolicy::FailClosed` (clean-region write returns
//!      `Err`, already-dirty region still writes, parity HDD stays `Healthy`,
//!      `intent_degraded == true`)

use std::rc::Rc;

use ferraid_core::array::{
    ArrayCore, ArrayError, DiskHealth, ExternalIntentErrorPolicy, IntentLocation,
};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole as SealedPageRole, SEALED_BODY_LEN,
    SealedPage,
};
use ferraid_core::intent::{
    IntentError, IntentHeaderPage, IntentLog, IntentParams, device_len_required,
};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::parity::{DataShard, DataSlot, ParityCode, ParityKind, ParityShardMut};
use ferraid_sim::testkit::drive;
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE_64K: u64 = 64 * 1024;
const REGION_64K: u64 = 64 * 1024;
const UUID: [u8; 16] = [0xD1; 16];

fn make_buf(len: usize, rng: &mut impl Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    for byte in b.as_mut_slice() {
        *byte = rng.random();
    }
    b
}

/// Pure durable parity audit over exact `[0, parity_cover)`, clamping the final
/// partial granule to `span = (parity_cover - gstart).min(granule)`.
fn check_parity_exact(
    data: &[SimDev],
    parity: &[SimDev],
    data_lens: &[u64],
    granule: u64,
    parity_cover: u64,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let dsnaps: Vec<Vec<u8>> = data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = parity.iter().map(|p| p.durable_snapshot()).collect();
    let n_parity = parity.len();
    let all: Vec<usize> = (0..n_parity).collect();
    let indices: &[usize] = live.unwrap_or(&all);
    let code = ParityCode::new(data_lens.len(), n_parity).unwrap();

    for gpos in 0..parity_cover.div_ceil(granule) {
        let gs = (gpos * granule) as usize;
        let span = (parity_cover - gpos * granule).min(granule) as usize;
        let shards: Vec<Vec<u8>> = dsnaps
            .iter()
            .map(|s| {
                let mut v = vec![0u8; span];
                if gs < s.len() {
                    let n = (s.len() - gs).min(span);
                    v[..n].copy_from_slice(&s[gs..gs + n]);
                }
                v
            })
            .collect();
        let data_shards: Vec<DataShard<'_>> = shards
            .iter()
            .enumerate()
            .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), v.as_slice()))
            .collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; span]).collect();
        let mut par_shards: Vec<ParityShardMut<'_>> = pout
            .iter_mut()
            .enumerate()
            .map(|(j, v)| {
                ParityShardMut::new(ParityKind::try_from(j as u8).unwrap(), v.as_mut_slice())
            })
            .collect();
        code.encode(&data_shards, &mut par_shards).unwrap();
        for &j in indices {
            if pout[j].as_slice() != &psnaps[j][gs..gs + span] {
                return Err(format!(
                    "parity {j} inconsistent at granule {gpos} (span {span})"
                ));
            }
        }
    }
    Ok(())
}

/// Read every vdev completely through `core` (using `io_align`-sized final
/// chunks so partial tails are read cleanly) and compare against `shadow`.
async fn verify_all_exact(
    core: &ArrayCore<SimDev>,
    data_lens: &[u64],
    shadow: &[Vec<u8>],
    granule: u64,
) -> Result<(), String> {
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = granule.min(vlen - off) as usize;
            let mut buf = AlignedBuf::new(chunk);
            core.read(v, off, &mut buf)
                .await
                .map_err(|e| format!("read vdev {v} off {off} len {chunk}: {e}"))?;
            if buf.as_slice() != &shadow[v][off as usize..off as usize + chunk] {
                return Err(format!("content mismatch vdev {v} off {off} len {chunk}"));
            }
            off += chunk as u64;
        }
    }
    Ok(())
}

struct ExactRig {
    core: Rc<ArrayCore<SimDev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intents: Vec<SimDev>,
}

fn build_exact_rig(
    ex: &mut SimExecutor,
    seed: u64,
    data_lens: &[u64],
    parity_len: u64,
    n_parity: u32,
    atomic_unit: u32,
) -> ExactRig {
    let layout =
        ArrayLayout::new(GRANULE_64K, REGION_64K, data_lens.len() as u32, n_parity).unwrap();
    let expected_pc =
        layout.required_parity_len_aligned(data_lens.iter().copied(), atomic_unit as u64);
    assert!(parity_len >= expected_pc);

    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::with_atomic_unit(l, atomic_unit, substream(seed, &format!("d{i}"))))
        .collect();
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| {
            SimDev::with_atomic_unit(parity_len, atomic_unit, substream(seed, &format!("p{j}")))
        })
        .collect();

    let rc = expected_pc.div_ceil(REGION_64K);
    let intent_len = device_len_required(rc);
    let intents: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(intent_len, substream(seed, &format!("i{j}"))))
        .collect();

    let mut logs = Vec::with_capacity(n_parity as usize);
    for idev in &intents {
        let d = idev.clone();
        let params = IntentParams::new(UUID, REGION_64K, rc);
        let log = drive(ex, async move { IntentLog::create(d, params).await }).unwrap();
        logs.push(log);
    }

    let core = ArrayCore::new(layout, data.clone(), parity.clone(), logs).unwrap();
    assert_eq!(core.parity_cover(), expected_pc);
    ExactRig {
        core,
        data,
        parity,
        intents,
    }
}

fn reopen_exact_rig(
    ex: &mut SimExecutor,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intents: Vec<SimDev>,
    recreate_all_dirty: bool,
    parity_epoch: u64,
) -> Rc<ArrayCore<SimDev>> {
    let layout = ArrayLayout::new(
        GRANULE_64K,
        REGION_64K,
        data.len() as u32,
        parity.len() as u32,
    )
    .unwrap();
    let io_align = data
        .iter()
        .chain(parity.iter())
        .map(|d| d.io_align() as u64)
        .max()
        .unwrap_or(4096)
        .max(2);
    let pc = layout.required_parity_len_aligned(data.iter().map(|d| d.len_bytes()), io_align);
    let rc = pc.div_ceil(REGION_64K);

    let mut logs = Vec::with_capacity(parity.len());
    for idev in &intents {
        let d = idev.clone();
        let log = if recreate_all_dirty {
            let params = IntentParams::new(UUID, REGION_64K, rc).with_epoch(parity_epoch);
            drive(ex, async move {
                let l = IntentLog::create(d, params).await.unwrap();
                l.mark_dirty(0..rc).await.unwrap();
                l
            })
        } else {
            drive(ex, async move { IntentLog::open(d).await }).unwrap()
        };
        logs.push(log);
    }
    ArrayCore::new(layout, data, parity, logs).unwrap()
}

// ============================================================================
// 1. Partial Final Granule Sweeps (P=1 4K, P=2 RS 4K, and 512B non-4K tail)
// ============================================================================

#[test]
fn partial_final_granule_p1_4k_sweep() {
    let seed = 0xD0C1_0001u64;
    let data_lens = [132 * 1024u64, 68 * 1024u64];
    let parity_len = 132 * 1024u64; // 2 * 64 KiB + 4 KiB (NOT 64 KiB aligned!)
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "payload");

    // Verify a too-small parity disk (128 KiB < 132 KiB) is still rejected.
    {
        let layout = ArrayLayout::new(GRANULE_64K, REGION_64K, 2, 1).unwrap();
        let d0 = SimDev::with_atomic_unit(data_lens[0], 4096, substream(seed, "chk-d0"));
        let d1 = SimDev::with_atomic_unit(data_lens[1], 4096, substream(seed, "chk-d1"));
        let small_p = SimDev::with_atomic_unit(128 * 1024, 4096, substream(seed, "chk-p"));
        let idev = SimDev::new(device_len_required(3), substream(seed, "chk-i"));
        let log = drive(&mut ex, async move {
            IntentLog::create(idev, IntentParams::new(UUID, REGION_64K, 3)).await
        })
        .unwrap();
        let err = match ArrayCore::new(layout, vec![d0, d1], vec![small_p], vec![log]) {
            Ok(_) => panic!("128 KiB parity must fail for 132 KiB max data"),
            Err(e) => e,
        };
        assert!(matches!(err, ArrayError::Geometry(_)));
    }

    let mut rig = build_exact_rig(&mut ex, seed, &data_lens, parity_len, 1, 4096);
    assert_eq!(rig.core.parity_cover(), 132 * 1024);

    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // (a) RMW writes covering full granules, ragged Data(1) tail, boundary
    // crossing 124 KiB..132 KiB, and overwriting the final 4 KiB partial granule.
    for &(v, off, len) in &[
        (0usize, 0u64, 8192usize),
        (1, 0, 4096),
        (1, 64 * 1024, 4096),  // Data(1) ragged tail
        (0, 124 * 1024, 8192), // straddles granule 1 -> final partial granule 2
        (0, 128 * 1024, 4096), // RMW overwrite of exact final 4 KiB partial granule
    ] {
        let buf = make_buf(len, &mut rng);
        let bytes = buf.as_slice().to_vec();
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(v, off, &buf).await }).unwrap();
        shadow[v][off as usize..off as usize + len].copy_from_slice(&bytes);
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // (b) Degraded reads on Data(0), including exact partial final granule and
    // straddling read across 124 KiB..132 KiB.
    rig.core.fail_disk(DiskRef::Data(0));
    rig.data[0].kill();
    {
        let c = rig.core.clone();
        let sh = shadow.clone();
        drive(&mut ex, async move {
            verify_all_exact(&c, &data_lens, &sh, GRANULE_64K).await
        })
        .unwrap();
        let c = rig.core.clone();
        let mut straddle = AlignedBuf::new(8192);
        let got = drive(&mut ex, async move {
            c.read(0, 124 * 1024, &mut straddle).await.unwrap();
            straddle.as_slice().to_vec()
        });
        assert_eq!(got, shadow[0][124 * 1024..132 * 1024]);
    }

    // (c) Rebuild Data(0) onto an exact 132 KiB 4Kn spare (`total == 3` granules).
    let spare_d0 = SimDev::with_atomic_unit(data_lens[0], 4096, substream(seed, "spare-d0"));
    rig.core
        .replace_disk(DiskRef::Data(0), spare_d0.clone(), None)
        .unwrap();
    rig.data[0] = spare_d0;
    let mut steps = 0u64;
    loop {
        let c = rig.core.clone();
        let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
        assert_eq!(rep.progress.total, 3);
        steps += 1;
        if rep.progress.done {
            break;
        }
    }
    assert_eq!(steps, 3);
    assert_eq!(rig.data[0].durable_snapshot(), shadow[0]);
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // (d) Rebuild Parity(0) onto an exact 132 KiB 4Kn spare (`total == 3`,
    // final granule clamped to 4 KiB).
    rig.core.fail_disk(DiskRef::Parity(0));
    rig.parity[0].kill();
    let spare_p0 = SimDev::with_atomic_unit(parity_len, 4096, substream(seed, "spare-p0"));
    let spare_i0 = SimDev::new(device_len_required(3), substream(seed, "spare-i0"));
    let spare_log = {
        let d = spare_i0.clone();
        drive(&mut ex, async move {
            let l = IntentLog::create(d, IntentParams::new(UUID, REGION_64K, 3))
                .await
                .unwrap();
            l.mark_dirty(0..3).await.unwrap();
            l
        })
    };
    rig.core
        .replace_disk(DiskRef::Parity(0), spare_p0.clone(), Some(spare_log))
        .unwrap();
    rig.parity[0] = spare_p0;
    rig.intents[0] = spare_i0;
    loop {
        let c = rig.core.clone();
        let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
        assert_eq!(rep.progress.total, 3);
        if rep.progress.done {
            break;
        }
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // (e) Scrub repairs parity corruption inside the final 4 KiB partial granule.
    rig.parity[0].corrupt_durable(128 * 1024 + 512, 128, &mut rng);
    assert!(
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None
        )
        .is_err()
    );
    let scrub_rep = {
        let c = rig.core.clone();
        drive(&mut ex, async move {
            loop {
                let r = c.scrub_step(1).await.unwrap();
                assert_eq!(r.progress.total, 3);
                if r.progress.done {
                    return r;
                }
            }
        })
    };
    assert_eq!(scrub_rep.clean, 2);
    assert_eq!(scrub_rep.repaired_parity, 1);
    assert_eq!(scrub_rep.repairs.items, vec![2]);
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // Second scrub must report all 3 granules clean.
    let scrub_rep2 = {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.scrub_step(16).await.unwrap() })
    };
    assert!(scrub_rep2.progress.done);
    assert_eq!(scrub_rep2.clean, 3);
    assert_eq!(scrub_rep2.repaired_parity, 0);

    // (f) Crash + recover when data lands in the final partial granule and
    // parity's volatile write is lost.
    let new_tail = make_buf(4096, &mut rng);
    let tail_bytes = new_tail.as_slice().to_vec();
    {
        let c = rig.core.clone();
        drive(&mut ex, async move {
            c.write(0, 128 * 1024, &new_tail).await.unwrap();
        });
    }
    shadow[0][128 * 1024..132 * 1024].copy_from_slice(&tail_bytes);
    // Data write survives, parity write lost -> classic write-hole crash in final partial granule.
    rig.data[0].power_cut_deterministic(|_| true);
    rig.data[1].power_cut_deterministic(|_| true);
    rig.parity[0].power_cut_deterministic(|_| false);
    rig.intents[0].power_cut_deterministic(|_| false);
    assert!(
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None
        )
        .is_err()
    );

    let core2 = reopen_exact_rig(
        &mut ex,
        rig.data.clone(),
        rig.parity.clone(),
        rig.intents.clone(),
        false,
        0,
    );
    let rec = {
        let c = core2.clone();
        drive(&mut ex, async move { c.recover().await.unwrap() })
    };
    assert!(!rec.was_clean);
    assert_eq!(rec.progress.total, 1); // region 2 only
    assert_eq!(rec.granules_rewritten, 1); // final 4 KiB granule
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();
    {
        let c = core2.clone();
        let sh = shadow.clone();
        drive(&mut ex, async move {
            verify_all_exact(&c, &data_lens, &sh, GRANULE_64K).await
        })
        .unwrap();
    }
}

#[test]
fn partial_final_granule_p2_rs_4k_sweep() {
    let seed = 0xD0C1_0002u64;
    let data_lens = [132 * 1024u64, 68 * 1024u64, 100 * 1024u64];
    let parity_len = 132 * 1024u64; // 2 × 132 KiB parity, final span = 4 KiB
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "payload-rs");

    let mut rig = build_exact_rig(&mut ex, seed, &data_lens, parity_len, 2, 4096);
    assert_eq!(rig.core.parity_cover(), 132 * 1024);

    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Populate every disk including every ragged tail and the final 4 KiB granule.
    for &(v, off, len) in &[
        (0usize, 0u64, 16 * 1024usize),
        (1, 0, 8 * 1024),
        (1, 64 * 1024, 4096), // d1 tail
        (2, 0, 12 * 1024),
        (2, 64 * 1024, 36 * 1024), // d2 tail
        (0, 124 * 1024, 8192),     // straddles into final 4 KiB granule
        (0, 128 * 1024, 4096),     // RMW overwrite in final 4 KiB granule
    ] {
        let buf = make_buf(len, &mut rng);
        let bytes = buf.as_slice().to_vec();
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(v, off, &buf).await }).unwrap();
        shadow[v][off as usize..off as usize + len].copy_from_slice(&bytes);
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // 2-disk degraded reads: fail BOTH Data(0) (132 KiB) and Data(2) (100 KiB).
    rig.core.fail_disk(DiskRef::Data(0));
    rig.core.fail_disk(DiskRef::Data(2));
    rig.data[0].kill();
    rig.data[2].kill();
    {
        let c = rig.core.clone();
        let sh = shadow.clone();
        drive(&mut ex, async move {
            verify_all_exact(&c, &data_lens, &sh, GRANULE_64K).await
        })
        .unwrap();
    }

    // Rebuild Data(0) (132 KiB, 3 granules) then Data(2) (100 KiB, 2 granules).
    for (idx, expect_granules) in [(0usize, 3u64), (2usize, 2u64)] {
        let sp =
            SimDev::with_atomic_unit(data_lens[idx], 4096, substream(seed, &format!("sp-d{idx}")));
        rig.core
            .replace_disk(DiskRef::Data(idx as u32), sp.clone(), None)
            .unwrap();
        rig.data[idx] = sp;
        loop {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
            assert_eq!(rep.progress.total, expect_granules);
            if rep.progress.done {
                break;
            }
        }
        assert_eq!(rig.data[idx].durable_snapshot(), shadow[idx]);
    }
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // Rebuild Parity(1) onto an exact 132 KiB spare (3 granules, final 4 KiB).
    rig.core.fail_disk(DiskRef::Parity(1));
    rig.parity[1].kill();
    let sp_p1 = SimDev::with_atomic_unit(parity_len, 4096, substream(seed, "sp-p1"));
    let sp_i1 = SimDev::new(device_len_required(3), substream(seed, "sp-i1"));
    let log1 = {
        let d = sp_i1.clone();
        drive(&mut ex, async move {
            let l = IntentLog::create(d, IntentParams::new(UUID, REGION_64K, 3))
                .await
                .unwrap();
            l.mark_dirty(0..3).await.unwrap();
            l
        })
    };
    rig.core
        .replace_disk(DiskRef::Parity(1), sp_p1.clone(), Some(log1))
        .unwrap();
    rig.parity[1] = sp_p1;
    rig.intents[1] = sp_i1;
    loop {
        let c = rig.core.clone();
        let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
        assert_eq!(rep.progress.total, 3);
        if rep.progress.done {
            break;
        }
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // Corrupt BOTH RS parity disks in the final 4 KiB partial granule and repair with scrub.
    rig.parity[0].corrupt_durable(128 * 1024, 64, &mut rng);
    rig.parity[1].corrupt_durable(128 * 1024 + 2048, 64, &mut rng);
    let rep = {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.scrub_step(16).await.unwrap() })
    };
    assert!(rep.progress.done);
    assert_eq!(rep.progress.total, 3);
    assert_eq!(rep.clean, 2);
    assert_eq!(rep.repaired_parity, 1);
    assert_eq!(rep.repairs.items, vec![2]);
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();

    // Crash with uncommitted final-partial-granule write on Data(0) -> recover restores both P0 and P1.
    let tail_buf = make_buf(4096, &mut rng);
    {
        let c = rig.core.clone();
        drive(&mut ex, async move {
            c.write(0, 128 * 1024, &tail_buf).await.unwrap();
        });
    }
    for d in &rig.data {
        d.power_cut_deterministic(|_| true);
    }
    for p in &rig.parity {
        p.power_cut_deterministic(|_| false);
    }
    for i in &rig.intents {
        i.power_cut_deterministic(|_| false);
    }
    let core2 = reopen_exact_rig(
        &mut ex,
        rig.data.clone(),
        rig.parity.clone(),
        rig.intents.clone(),
        false,
        0,
    );
    let rec = {
        let c = core2.clone();
        drive(&mut ex, async move { c.recover().await.unwrap() })
    };
    assert!(!rec.was_clean);
    assert_eq!(rec.granules_rewritten, 1);
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();
}

#[test]
fn partial_final_granule_512b_non_4k_tail_sweep() {
    // Test BOTH P=1 XOR ([65_536 + 512]) and P=2 RS ([65_536 + 512, 512]) with
    // atomic_unit = 512 so final partial granule span is exact 512 bytes.
    for (case_idx, (data_lens, n_parity)) in [
        (vec![65_536 + 512u64], 1u32),
        (vec![65_536 + 512u64, 512u64], 2u32),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 0xD0C1_0010u64 + case_idx as u64;
        let parity_len = 65_536 + 512u64;
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "payload-512");

        let mut rig = build_exact_rig(&mut ex, seed, &data_lens, parity_len, n_parity, 512);
        assert_eq!(rig.core.parity_cover(), parity_len);
        assert_eq!(rig.core.vdev_io_align(0), Some(512));

        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

        // Writes touching start, straddling 64 KiB boundary, and overwriting the 512 B tail.
        let mut writes: Vec<(usize, u64, usize)> = vec![
            (0, 0, 1024),
            (0, 65_536 - 512, 1024), // straddles granule 0 -> 512 B final granule 1
            (0, 65_536, 512),        // exact 512 B final partial granule
        ];
        if data_lens.len() > 1 {
            writes.push((1, 0, 512));
        }
        for (v, off, len) in writes {
            let buf = make_buf(len, &mut rng);
            let bytes = buf.as_slice().to_vec();
            let c = rig.core.clone();
            drive(&mut ex, async move { c.write(v, off, &buf).await }).unwrap();
            shadow[v][off as usize..off as usize + len].copy_from_slice(&bytes);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None,
        )
        .unwrap();

        // Degraded read of Data(0)'s 512 B final tail + full disk verify.
        rig.core.fail_disk(DiskRef::Data(0));
        rig.data[0].kill();
        {
            let c = rig.core.clone();
            let dl = data_lens.clone();
            let sh = shadow.clone();
            drive(&mut ex, async move {
                verify_all_exact(&c, &dl, &sh, GRANULE_64K).await
            })
            .unwrap();
        }

        // Rebuild Data(0) onto an exact 66_048 B 512e spare (2 granules).
        let sp_d0 = SimDev::with_atomic_unit(data_lens[0], 512, substream(seed, "sp-d0"));
        rig.core
            .replace_disk(DiskRef::Data(0), sp_d0.clone(), None)
            .unwrap();
        rig.data[0] = sp_d0;
        loop {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
            assert_eq!(rep.progress.total, 2);
            if rep.progress.done {
                break;
            }
        }
        assert_eq!(rig.data[0].durable_snapshot(), shadow[0]);

        // Rebuild Parity(0) onto an exact 66_048 B 512e spare (2 granules).
        rig.core.fail_disk(DiskRef::Parity(0));
        rig.parity[0].kill();
        let sp_p0 = SimDev::with_atomic_unit(parity_len, 512, substream(seed, "sp-p0"));
        let sp_i0 = SimDev::new(device_len_required(2), substream(seed, "sp-i0"));
        let log0 = {
            let d = sp_i0.clone();
            drive(&mut ex, async move {
                let l = IntentLog::create(d, IntentParams::new(UUID, REGION_64K, 2))
                    .await
                    .unwrap();
                l.mark_dirty(0..2).await.unwrap();
                l
            })
        };
        rig.core
            .replace_disk(DiskRef::Parity(0), sp_p0.clone(), Some(log0))
            .unwrap();
        rig.parity[0] = sp_p0;
        rig.intents[0] = sp_i0;
        loop {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
            assert_eq!(rep.progress.total, 2);
            if rep.progress.done {
                break;
            }
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None,
        )
        .unwrap();

        // Corrupt parity inside the 512 B partial tail and scrub-repair it.
        rig.parity[0].corrupt_durable(65_536 + 17, 32, &mut rng);
        let srep = {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.scrub_step(8).await.unwrap() })
        };
        assert!(srep.progress.done);
        assert_eq!(srep.progress.total, 2);
        assert_eq!(srep.clean, 1);
        assert_eq!(srep.repaired_parity, 1);
        assert_eq!(srep.repairs.items, vec![1]);
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None,
        )
        .unwrap();

        // Crash + recover on uncommitted 512 B final tail write.
        let tail = make_buf(512, &mut rng);
        {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(0, 65_536, &tail).await.unwrap();
            });
        }
        for d in &rig.data {
            d.power_cut_deterministic(|_| true);
        }
        for p in &rig.parity {
            p.power_cut_deterministic(|_| false);
        }
        for i in &rig.intents {
            i.power_cut_deterministic(|_| false);
        }
        let core2 = reopen_exact_rig(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            false,
            0,
        );
        let rec = {
            let c = core2.clone();
            drive(&mut ex, async move { c.recover().await.unwrap() })
        };
        assert!(!rec.was_clean);
        assert_eq!(rec.granules_rewritten, 1);
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None,
        )
        .unwrap();
    }
}

// ============================================================================
// 2. IntentLog parity_epoch round-trip, v1 33-byte compat, & mismatch checks
// ============================================================================

#[test]
fn intent_log_parity_epoch_roundtrip_v1_compat_and_mismatch() {
    let seed = 0xD0C1_0020u64;
    let mut ex = SimExecutor::from_seed(seed);
    let rc = 64u64;
    let dev = SimDev::new(device_len_required(rc), substream(seed, "intent-v2"));

    // Part A: v2 header round-trip with non-zero parity_epoch across every header rewrite.
    let epoch = 42u64;
    let params = IntentParams::new(UUID, REGION_64K, rc).with_epoch(epoch);
    assert_eq!(params.parity_epoch(), epoch);
    {
        let d = dev.clone();
        let p = params.clone();
        let log = drive(&mut ex, async move { IntentLog::create(d, p).await }).unwrap();
        assert_eq!(log.params().parity_epoch(), epoch);
        assert!(log.was_clean_shutdown());
    }
    // Reopen fresh: epoch preserved.
    {
        let d = dev.clone();
        let log = drive(&mut ex, async move { IntentLog::open(d).await }).unwrap();
        assert_eq!(log.params(), &params);
        assert_eq!(log.params().parity_epoch(), epoch);
        // mark_dirty rewrites header slot with clean_shutdown = false -> must preserve epoch!
        let l = Rc::new(log);
        let l2 = l.clone();
        drive(&mut ex, async move {
            l2.mark_dirty(3..6).await.unwrap();
        });
    }
    // Reopen after unclean mark: epoch still 42, clean_shutdown == false, bits == [3, 4, 5].
    {
        let d = dev.clone();
        let log = Rc::new(drive(&mut ex, async move { IntentLog::open(d).await }).unwrap());
        assert_eq!(log.params().parity_epoch(), epoch);
        assert!(!log.was_clean_shutdown());
        assert_eq!(log.dirty_regions(), vec![3, 4, 5]);
        // Clear and set_clean_shutdown rewrites header slot -> must preserve epoch!
        let l2 = log.clone();
        drive(&mut ex, async move {
            l2.clear_dirty(&[3, 4, 5]).await.unwrap();
            l2.set_clean_shutdown().await.unwrap();
        });
    }
    // Reopen after clean shutdown: epoch still 42, clean_shutdown == true.
    {
        let d = dev.clone();
        let log = drive(&mut ex, async move { IntentLog::open(d).await }).unwrap();
        assert_eq!(log.params().parity_epoch(), epoch);
        assert!(log.was_clean_shutdown());
        assert!(log.dirty_regions().is_empty());

        // Epoch mismatch detection against expected epoch 43.
        let expected_next = IntentParams::new(UUID, REGION_64K, rc).with_epoch(epoch + 1);
        assert_ne!(log.params(), &expected_next);
        assert_ne!(log.params().parity_epoch(), expected_next.parity_epoch());
    }

    // Part B: Legacy SVP v1 header payloads (both 33-byte and 41-byte) AND
    // malformed v2 headers (bad magic / bad version) are rejected as NoValidHeader.
    for hdr_len in [33usize, 41usize] {
        let v1_dev = SimDev::new(
            device_len_required(16),
            substream(seed ^ hdr_len as u64, "intent-v1"),
        );
        let mut v1_hdr = vec![0u8; hdr_len];
        v1_hdr[0..16].copy_from_slice(&UUID);
        v1_hdr[16..24].copy_from_slice(&16u64.to_le_bytes());
        v1_hdr[24..32].copy_from_slice(&REGION_64K.to_le_bytes());
        v1_hdr[32] = 0;

        let mut bitmap_bytes = vec![0u8; 2];
        bitmap_bytes[0] = 0b0000_0101;

        let seal_legacy_v1 = |role: u8, epoch: u64, payload: &[u8], out: &mut [u8]| {
            out.fill(0);
            out[0..8].copy_from_slice(&0x5356_5031_4645_5252u64.to_le_bytes()); // legacy v1 magic
            out[8..10].copy_from_slice(&1u16.to_le_bytes());
            out[10] = role;
            out[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            out[16..32].copy_from_slice(&UUID);
            out[32..40].copy_from_slice(&epoch.to_le_bytes());
            out[40..40 + payload.len()].copy_from_slice(payload);
            let mut h = xxhash_rust::xxh3::Xxh3::new();
            h.update(&out[..SEALED_BODY_LEN]);
            h.update(&[0u8; 16]);
            out[SEALED_BODY_LEN..PAGE_SIZE].copy_from_slice(&h.digest128().to_le_bytes());
        };

        {
            let d = v1_dev.clone();
            drive(&mut ex, async move {
                let mut page = AlignedBuf::new(PAGE_SIZE);
                for slot in 0..2u64 {
                    seal_legacy_v1(1, slot + 1, &v1_hdr, page.as_mut_slice());
                    d.write_at(slot * PAGE_SIZE as u64, &page).await.unwrap();
                }
                for slot in 0..2u64 {
                    seal_legacy_v1(2, slot + 3, &bitmap_bytes, page.as_mut_slice());
                    d.write_at((2 + slot) * PAGE_SIZE as u64, &page)
                        .await
                        .unwrap();
                }
                d.flush().await.unwrap();
            });
        }

        {
            let d = v1_dev.clone();
            let err = drive(&mut ex, async move { IntentLog::open(d).await.err() });
            assert!(
                matches!(err, Some(IntentError::NoValidHeader)),
                "legacy {hdr_len}-byte SVP intent header must be rejected, got {err:?}"
            );
        }
    }

    // Bad-magic / bad-version v2 SealedPage headers also fail cleanly with NoValidHeader.
    let bad_v2_dev = SimDev::new(device_len_required(16), substream(seed, "intent-bad-v2"));
    {
        let d = bad_v2_dev.clone();
        let bad_magic_hdr = IntentHeaderPage {
            magic: *b"BADMAGIC",
            format_version: FORMAT_VERSION.into(),
            role: SealedPageRole::IntentHeader as u8,
            clean_shutdown: 1,
            reserved: 0u16.into(),
            array_guid: UUID,
            epoch: 1u64.into(),
            region_count: 16u64.into(),
            region_size: REGION_64K.into(),
            parity_epoch: 0u64.into(),
            reserved_tail: [0u8; 4016],
        };
        let bad_ver_hdr = IntentHeaderPage {
            magic: FORMAT_MAGIC,
            format_version: 1u32.into(),
            ..bad_magic_hdr
        };
        drive(&mut ex, async move {
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            SealedPage::seal_into(&bad_magic_hdr, &mut buf);
            d.write_at(0, &buf).await.unwrap();
            SealedPage::seal_into(&bad_ver_hdr, &mut buf);
            d.write_at(PAGE_SIZE as u64, &buf).await.unwrap();
            d.flush().await.unwrap();
        });
        let err = drive(
            &mut ex,
            async move { IntentLog::open(bad_v2_dev).await.err() },
        );
        assert!(
            matches!(err, Some(IntentError::NoValidHeader)),
            "bad-magic/bad-version v2 header must yield NoValidHeader, got {err:?}"
        );
    }
}

// ============================================================================
// 3. External IntentLocation fatal EIO resilience (DegradeIntent & FailClosed)
// ============================================================================

#[test]
fn external_intent_eio_degrade_intent_resilience() {
    let seed = 0xD0C1_0030u64;
    let data_lens = [4 * REGION_64K, 4 * REGION_64K];
    let parity_len = 4 * REGION_64K;
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "external-degrade");

    let rig = build_exact_rig(&mut ex, seed, &data_lens, parity_len, 1, 4096);
    rig.core.set_parity_intent_location(
        0,
        IntentLocation::External,
        ExternalIntentErrorPolicy::DegradeIntent,
    );
    assert!(!rig.core.parity_intent_degraded(0));

    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Baseline write in region 0 + settle (still clean, not degraded).
    {
        let buf = make_buf(4096, &mut rng);
        shadow[0][0..4096].copy_from_slice(buf.as_slice());
        let c = rig.core.clone();
        drive(&mut ex, async move {
            c.write(0, 0, &buf).await.unwrap();
            c.settle().await.unwrap();
        });
    }
    assert!(!rig.core.parity_intent_degraded(0));
    assert!(rig.core.dirty_region_union().is_empty());

    // Inject sticky fatal EIO on the external intent SimDev (simulating host OS SSD death).
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    // Guest writes across regions 0, 1, 2 MUST continue succeeding under DegradeIntent!
    for region in 0..3u64 {
        let off = region * REGION_64K;
        let buf = make_buf(4096, &mut rng);
        shadow[0][off as usize..off as usize + 4096].copy_from_slice(buf.as_slice());
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(0, off, &buf).await })
            .expect("DegradeIntent must allow guest writes to continue");
    }

    // Healthy parity HDD MUST remain Healthy with zero recorded IO errors!
    assert!(rig.core.parity_intent_degraded(0));
    assert_eq!(
        rig.core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0)),
        Some((DiskRef::Parity(0), DiskHealth::Healthy)),
        "external intent EIO must NEVER fail a healthy parity HDD"
    );
    let p_metrics = rig
        .core
        .disk_metrics()
        .into_iter()
        .find(|(d, _)| *d == DiskRef::Parity(0))
        .unwrap()
        .1;
    assert_eq!(p_metrics.write_errors, 0);
    assert_eq!(p_metrics.failed, 0);

    // Conservatively ALL 4 regions must appear dirty in dirty_region_union.
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    // Even if the OS disk fault clears momentarily, latched `intent_degraded`
    // MUST suppress both `clear_idle` and `settle` from clearing dirty bits or
    // writing `clean_shutdown = true`!
    rig.intents[0].clear_faults();
    let cleared = {
        let c = rig.core.clone();
        drive(
            &mut ex,
            async move { c.clear_idle(10_000, 100).await.unwrap() },
        )
    };
    assert_eq!(
        cleared, 0,
        "clear_idle must skip intent_degraded parity disk"
    );
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await.unwrap() });
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0, 1, 2, 3],
        "settle must keep degraded parity disk conservatively all-dirty"
    );

    // Now simulate an unclean crash with a torn write hole in region 3 (data
    // lands, parity write dropped) while intent_degraded == true.
    {
        let off = 3 * REGION_64K;
        let buf = make_buf(4096, &mut rng);
        shadow[1][off as usize..off as usize + 4096].copy_from_slice(buf.as_slice());
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(1, off, &buf).await.unwrap() });
    }
    rig.data[0].power_cut_deterministic(|_| true);
    rig.data[1].power_cut_deterministic(|_| true);
    rig.parity[0].power_cut_deterministic(|_| false); // drop parity write in region 3
    rig.intents[0].power_cut_deterministic(|_| false);
    assert!(
        check_parity_exact(
            &rig.data,
            &rig.parity,
            &data_lens,
            GRANULE_64K,
            parity_len,
            None
        )
        .is_err(),
        "torn parity write must be inconsistent prior to full resync"
    );

    // Boot recovery after degraded external intent: recreate external intent
    // ALL-DIRTY and run recover() -> 100% consistent parity restored!
    let fresh_intent_dev = SimDev::new(device_len_required(4), substream(seed, "fresh-intent"));
    let core2 = reopen_exact_rig(
        &mut ex,
        rig.data.clone(),
        rig.parity.clone(),
        vec![fresh_intent_dev],
        true,
        1,
    );
    let rec = {
        let c = core2.clone();
        drive(&mut ex, async move { c.recover().await.unwrap() })
    };
    assert!(!rec.was_clean);
    assert_eq!(
        rec.progress.total, 4,
        "all-dirty resync covers all 4 regions"
    );
    assert_eq!(rec.granules_rewritten, 4);
    check_parity_exact(
        &rig.data,
        &rig.parity,
        &data_lens,
        GRANULE_64K,
        parity_len,
        None,
    )
    .unwrap();
    {
        let c = core2.clone();
        let sh = shadow.clone();
        drive(&mut ex, async move {
            verify_all_exact(&c, &data_lens, &sh, GRANULE_64K).await
        })
        .unwrap();
    }

    // Verify `replace_disk` (calling `replace_log`) clears `intent_degraded`.
    rig.core.fail_disk(DiskRef::Parity(0));
    let sp_p = SimDev::with_atomic_unit(parity_len, 4096, substream(seed, "sp-p-reset"));
    let sp_i = SimDev::new(device_len_required(4), substream(seed, "sp-i-reset"));
    let sp_log = drive(&mut ex, async move {
        let l = IntentLog::create(sp_i, IntentParams::new(UUID, REGION_64K, 4))
            .await
            .unwrap();
        l.mark_dirty(0..4).await.unwrap();
        l
    });
    rig.core
        .replace_disk(DiskRef::Parity(0), sp_p, Some(sp_log))
        .unwrap();
    assert!(
        !rig.core.parity_intent_degraded(0),
        "replace_log must clear latched intent_degraded"
    );
}

#[test]
fn external_intent_eio_fail_closed_and_on_parity_contrast() {
    let seed = 0xD0C1_0040u64;
    let data_lens = [4 * REGION_64K, 4 * REGION_64K];
    let parity_len = 4 * REGION_64K;
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "external-failclosed");

    // --- Part A: External + FailClosed ---
    let rig = build_exact_rig(&mut ex, seed, &data_lens, parity_len, 1, 4096);
    rig.core.set_parity_intent_location(
        0,
        IntentLocation::External,
        ExternalIntentErrorPolicy::FailClosed,
    );

    // Mark region 0 durable-dirty BEFORE the external intent EIO hits.
    {
        let buf = make_buf(4096, &mut rng);
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(0, 0, &buf).await.unwrap() });
    }
    assert!(!rig.core.parity_intent_degraded(0));

    // Inject sticky fatal EIO on external intent SimDev.
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    // Write to CLEAN region 1 MUST fail closed with IntentError::Dev(fatal EIO)!
    let r1_before =
        rig.data[0].durable_snapshot()[REGION_64K as usize..REGION_64K as usize + 4096].to_vec();
    {
        let buf = make_buf(4096, &mut rng);
        let c = rig.core.clone();
        let err = drive(&mut ex, async move { c.write(0, REGION_64K, &buf).await })
            .expect_err("FailClosed must reject write to clean region on external intent EIO");
        assert!(
            matches!(
                err,
                ArrayError::Intent(IntentError::Dev(DevError::Io {
                    transient: false,
                    ..
                }))
            ),
            "expected fatal IntentError::Dev, got {err:?}"
        );
    }

    // Parity disk MUST stay Healthy (NOT failed!), and intent_degraded MUST be latched.
    assert!(rig.core.parity_intent_degraded(0));
    assert_eq!(
        rig.core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0)),
        Some((DiskRef::Parity(0), DiskHealth::Healthy)),
        "FailClosed external intent EIO must keep parity HDD Healthy"
    );
    let p_metrics = rig
        .core
        .disk_metrics()
        .into_iter()
        .find(|(d, _)| *d == DiskRef::Parity(0))
        .unwrap()
        .1;
    assert_eq!(p_metrics.write_errors, 0);
    assert_eq!(p_metrics.failed, 0);

    // Data in region 1 was never written (aborted before data/parity writes).
    let r1_after =
        rig.data[0].durable_snapshot()[REGION_64K as usize..REGION_64K as usize + 4096].to_vec();
    assert_eq!(r1_before, r1_after);

    // Write to region 0 (ALREADY durable-dirty before the EIO) still succeeds via fast path!
    {
        let buf = make_buf(4096, &mut rng);
        let c = rig.core.clone();
        drive(&mut ex, async move { c.write(0, 0, &buf).await })
            .expect("already durable-dirty region must remain writable under FailClosed");
    }

    // clear_idle / settle must refuse to clear or mark clean while intent_degraded == true.
    rig.intents[0].clear_faults();
    let cleared = {
        let c = rig.core.clone();
        drive(
            &mut ex,
            async move { c.clear_idle(10_000, 100).await.unwrap() },
        )
    };
    assert_eq!(cleared, 0);
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await.unwrap() });
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    // --- Part B: Contrast — default OnParityDisk still fails parity disk on fatal intent EIO ---
    let rig_on_disk = build_exact_rig(&mut ex, seed ^ 0xFF, &data_lens, parity_len, 1, 4096);
    rig_on_disk.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let buf = make_buf(4096, &mut rng);
        let c = rig_on_disk.core.clone();
        // Guest write still succeeds by degrading the parity disk (existing behavior).
        drive(&mut ex, async move { c.write(0, 0, &buf).await }).unwrap();
    }
    assert!(!rig_on_disk.core.parity_intent_degraded(0));
    assert_eq!(
        rig_on_disk
            .core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0)),
        Some((DiskRef::Parity(0), DiskHealth::Failed)),
        "OnParityDisk fatal intent EIO must continue failing the parity disk"
    );
}
