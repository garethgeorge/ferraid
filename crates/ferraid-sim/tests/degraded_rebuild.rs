//! M7 integration: degraded reads and rebuild.
//!
//! - kill ≤P disks: reads on dead vdevs reconstruct correctly (verified
//!   against a shadow model), writes to dead vdevs fail cleanly, healthy
//!   vdevs keep working
//! - kill >P disks: degraded reads fail cleanly — never wrong data
//! - replace + rebuild restores a disk (data or parity) while live IO runs;
//!   afterwards the parity codeword audit and a full read-back pass
//!
//! (The old hash-verification assertions are gone with the blocksum store:
//! reconstruction is exact whenever the survivors are intact, and silent
//! survivor corruption is undetectable by design.)

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::{ArrayCore, DiskHealth};
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta_region::{MetaGeometry, MetaParams};
use ferraid_common::parity::ParityCode;
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
const UUID: [u8; 16] = [3u8; 16];

/// All members are windowed views over `SimDev`s (mirroring production):
/// each parity disk's tail metadata window carries its own intent log.
type Wdev = WindowedDev<SimDev>;

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

fn pcover(data_lens: &[u64]) -> u64 {
    granules(data_lens.iter().copied().max().unwrap()) * GRANULE
}

/// Sim-scale tail-metadata params (production uses `MetaParams::default()`).
fn small_meta() -> MetaParams {
    MetaParams {
        config_slot_bytes: 4096,
        headroom: 0,
        align: 4096,
    }
}

/// Smallest parity SimDev length whose tail geometry leaves >= `pcover`
/// usable parity bytes (converges immediately at sim scale).
fn parity_dev_len(pcover: u64) -> u64 {
    let mut len = pcover + 8 * 4096;
    loop {
        if let Ok(g) = MetaGeometry::parity(len, REGION, small_meta())
            && g.usable() >= pcover
        {
            return len;
        }
        len += 4096;
    }
}

/// The parity-data member view of one parity SimDev.
fn parity_member(dev: &SimDev) -> Wdev {
    let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
    geom.parity_data(dev.clone()).unwrap()
}

/// Format a fresh intent log on `dev`'s tail window, optionally all-dirty
/// (the parity-spare path).
async fn create_intent(dev: &SimDev, pc: u64, all_dirty: bool) -> IntentLog<Wdev> {
    let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
    let window = geom.intent_window(dev.clone()).unwrap();
    let rc = pc.div_ceil(REGION);
    let log = IntentLog::create(window, IntentParams::new(UUID, REGION, rc))
        .await
        .unwrap();
    if all_dirty {
        log.mark_dirty(0..rc).await.unwrap();
    }
    log
}

struct Rig {
    core: Rc<ArrayCore<Wdev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> Rig {
    let n_data = data_lens.len() as u32;
    let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();

    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::new(l, substream(master, &format!("data{i}"))))
        .collect();
    let pc = pcover(data_lens);
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(parity_dev_len(pc), substream(master, &format!("parity{j}"))))
        .collect();

    let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
    for dev in &parity {
        intents.push(create_intent(dev, pc, false).await);
    }

    let data_members: Vec<Wdev> = data
        .iter()
        .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
        .collect();
    let parity_members: Vec<Wdev> = parity.iter().map(parity_member).collect();

    let core = ArrayCore::new(layout, data_members, parity_members, intents).unwrap();

    Rig { core, data, parity }
}

fn payload(master: u64, tag: u64, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("pay-{tag}"));
    (0..len).map(|_| rng.random()).collect()
}

/// Drive one future to completion on a fresh executor.
fn drive<T: 'static>(
    exe: &mut SimExecutor,
    fut: impl std::future::Future<Output = T> + 'static,
) -> T {
    let slot: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
    {
        let slot = slot.clone();
        exe.spawn(async move {
            *slot.borrow_mut() = Some(fut.await);
        });
    }
    let s = slot.clone();
    let out = exe.run_until(move || s.borrow().is_some(), 5_000_000);
    assert!(matches!(out, RunOutcome::PredicateMet), "stalled: {out:?}");

    slot.borrow_mut().take().unwrap()
}

/// Write `lanes` deterministic lanes across the vdevs, updating `shadow`.
async fn seed_writes(
    core: &ArrayCore<Wdev>,
    master: u64,
    data_lens: &[u64],
    shadow: &mut [Vec<u8>],
    lanes: u64,
) {
    let mut rng = substream(master, "seed-writes");
    for k in 0..lanes {
        let v = rng.random_range(0..data_lens.len());
        let gc = granules(data_lens[v]);
        let g = rng.random_range(0..gc);
        let off = g * GRANULE;
        let max = (data_lens[v] - off).min(LANE);
        let mut buf = AlignedBuf::new(max as usize);
        let pay = payload(master, k, max as usize);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(v, off, &buf).await.expect("seed write");
        shadow[v][off as usize..(off + max) as usize].copy_from_slice(&pay);
    }
}

/// Read every vdev fully through the core and compare with the shadow.
async fn verify_all(core: &ArrayCore<Wdev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = GRANULE.min(vlen - off) as usize;
            let mut buf = AlignedBuf::new(chunk);
            core.read(v, off, &mut buf).await.expect("read");
            assert_eq!(
                buf.as_slice(),
                &shadow[v][off as usize..off as usize + chunk],
                "mismatch vdev {v} off {off}"
            );
            off += chunk as u64;
        }
    }
}

/// Parity codeword audit against durable snapshots (post-settle), over
/// [0, pcover) only — above the usable prefix is the tail metadata window.
fn audit(rig: &Rig, data_lens: &[u64], n_parity: u32) {
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let gsize = GRANULE as usize;
    let pc = pcover(data_lens) as usize;
    let mut code = ParityCode::new(data_lens.len(), n_parity as usize).unwrap();
    for gpos in 0..pc / gsize {
        let gs = gpos * gsize;
        let shards: Vec<Vec<u8>> = dsnaps
            .iter()
            .map(|s| {
                let mut v = vec![0u8; gsize];
                if gs < s.len() {
                    let n = (s.len() - gs).min(gsize);
                    v[..n].copy_from_slice(&s[gs..gs + n]);
                }
                v
            })
            .collect();
        let refs: Vec<&[u8]> = shards.iter().map(|v| v.as_slice()).collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; gsize]).collect();
        let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
        code.encode(&refs, &mut prefs).unwrap();
        for (j, expect) in pout.iter().enumerate() {
            assert_eq!(
                expect.as_slice(),
                &psnaps[j][gs..gs + gsize],
                "parity inconsistent at granule {gpos}, parity {j}"
            );
        }
    }
}

fn lens_3() -> Vec<u64> {
    vec![256 * 1024, 256 * 1024, 248 * 1024]
}

#[test]
fn degraded_reads_survive_p_failures() {
    let master = 0xdead1;
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 40).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Kill two data disks (= P). Failure is detected lazily on first IO.
    rig.data[0].kill();
    rig.data[2].kill();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            // All reads still correct: vdevs 0 and 2 via reconstruction.
            verify_all(&core, &l, &sh).await;

            // Writes to dead vdevs fail cleanly.
            let buf = AlignedBuf::new(4096);
            assert!(core.write(0, 0, &buf).await.is_err());
            assert!(core.write(2, 0, &buf).await.is_err());
        });
    }
    let health = rig.core.health();
    assert_eq!(
        health
            .iter()
            .filter(|(_, h)| *h == DiskHealth::Failed)
            .count(),
        2
    );

    // Healthy vdev still accepts writes and reads them back.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(4096);
            buf.as_mut_slice().fill(0xEE);
            core.write(1, 8192, &buf).await.expect("healthy write");
            let mut back = AlignedBuf::new(4096);
            core.read(1, 8192, &mut back).await.expect("healthy read");
            assert!(back.as_slice().iter().all(|&b| b == 0xEE));
        });
    }
    let stats = rig.core.stats();
    assert!(stats.degraded_reads > 0);
    assert!(stats.reconstructed_granules > 0);
}

#[test]
fn beyond_tolerance_fails_cleanly() {
    let master = 0xdead2;
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };

    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let mut shadow: Vec<Vec<u8>> = l.iter().map(|&x| vec![0u8; x as usize]).collect();
            seed_writes(&core, master, &l, &mut shadow, 20).await;
            core.settle().await.unwrap();
        });
    }

    // 3 failures > P=2.
    rig.data[0].kill();
    rig.data[1].kill();
    rig.parity[0].kill();
    rig.core.fail_disk(DiskRef::Data(0));
    rig.core.fail_disk(DiskRef::Data(1));
    rig.core.fail_disk(DiskRef::Parity(0));

    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(4096);
            // Dead vdev reads must error, never fabricate.
            assert!(core.read(0, 0, &mut buf).await.is_err());
            assert!(core.read(1, 0, &mut buf).await.is_err());
            // vdev 2 is still healthy and direct-readable.
            core.read(2, 0, &mut buf).await.expect("healthy read");
        });
    }
}

fn rebuild_case(master: u64, target: DiskRef) {
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 40).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Kill + administratively fail the target, then swap in a fresh spare.
    // A parity spare is parity-shaped (usable prefix + tail metadata window)
    // and MUST come with a fresh ALL-DIRTY intent log on its own tail (the
    // old log died with the old disk).
    let pc = pcover(&lens);
    let (old_dev, spare_len) = match target {
        DiskRef::Data(i) => (&rig.data[i as usize], lens[i as usize]),
        DiskRef::Parity(j) => (&rig.parity[j as usize], parity_dev_len(pc)),
    };
    old_dev.kill();
    rig.core.fail_disk(target);
    let spare = SimDev::new(spare_len, substream(master, "spare"));
    match target {
        DiskRef::Data(_) => {
            let member = WindowedDev::new(spare.clone(), 0, spare.len_bytes()).unwrap();
            rig.core
                .replace_disk(target, member, None)
                .expect("replace");
        }
        DiskRef::Parity(_) => {
            let log = {
                let sp = spare.clone();
                drive(&mut exe, async move { create_intent(&sp, pc, true).await })
            };
            rig.core
                .replace_disk(target, parity_member(&spare), Some(log))
                .expect("replace");
        }
    }

    // Drive the rebuild interleaved with live writes to a healthy vdev.
    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        let healthy_vdev = match target {
            DiskRef::Data(1) => 0,
            _ => 1,
        };
        drive(&mut exe, async move {
            let mut k = 0u64;
            loop {
                let progress = core.rebuild_step(4).await.expect("rebuild step");
                // Interleave a live write on a healthy vdev.
                let off = (k % 8) * GRANULE;
                let mut buf = AlignedBuf::new(LANE as usize);
                let pay = payload(0x11f3 ^ k, k, LANE as usize);
                buf.as_mut_slice().copy_from_slice(&pay);
                core.write(healthy_vdev, off, &buf)
                    .await
                    .expect("live write");
                sh2.borrow_mut()[healthy_vdev][off as usize..(off + LANE) as usize]
                    .copy_from_slice(&pay);
                k += 1;
                if progress.done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Everything healthy again; contents verified via the core and audit.
    assert!(
        rig.core
            .health()
            .iter()
            .all(|(_, h)| *h == DiskHealth::Healthy)
    );
    // Swap our snapshot handle for the spare where applicable.
    let rig = Rig {
        core: rig.core.clone(),
        data: match target {
            DiskRef::Data(i) => {
                let mut d = rig.data.clone();
                d[i as usize] = spare.clone();
                d
            }
            _ => rig.data.clone(),
        },
        parity: match target {
            DiskRef::Parity(j) => {
                let mut p = rig.parity.clone();
                p[j as usize] = spare.clone();
                p
            }
            _ => rig.parity.clone(),
        },
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
    audit(&rig, &lens, 2);

    // Rebuild completion does NOT clear the spare's all-dirty intent bits —
    // they clear via settle (or dwell-based clearing). The settle above ran,
    // so a crashless reopen of every parity disk's own log must now report a
    // clean array (no dirty regions, clean shutdown recorded).
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
            for dev in &parity {
                let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
                let window = geom.intent_window(dev.clone()).unwrap();
                intents.push(IntentLog::open(window).await.expect("crashless reopen"));
            }
            let data_members: Vec<Wdev> = data
                .iter()
                .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
                .collect();
            let parity_members: Vec<Wdev> = parity.iter().map(parity_member).collect();
            let layout = ArrayLayout::new(GRANULE, REGION, l.len() as u32, 2).unwrap();
            let core = ArrayCore::new(layout, data_members, parity_members, intents).unwrap();
            let report = core.recover().await.expect("recover");
            assert!(
                report.was_clean,
                "post-rebuild settle + crashless reopen must be clean: {report:?}"
            );
        });
    }
}

#[test]
fn rebuild_restores_data_disk() {
    rebuild_case(0x4eb1, DiskRef::Data(1));
}

#[test]
fn rebuild_restores_parity_disk() {
    rebuild_case(0x4eb2, DiskRef::Parity(0));
}
