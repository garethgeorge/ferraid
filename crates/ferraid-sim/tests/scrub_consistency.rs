//! M8 integration: UNRAID-style scrub consistency.
//!
//! Post-blocksum-removal policy: scrub checks codeword consistency per
//! granule position and, on mismatch, trusts the DATA disks and rewrites
//! parity to match them. There is no attribution and data is never
//! repaired, so:
//!
//! - parity corruption is detected and repaired back to the true codeword
//! - data corruption is *adopted*: parity is rewritten to match the corrupt
//!   data (this file pins that accepted design trade)
//! - scrub is resumable: many small steps produce the same result as one
//!   big pass
//! - scrub refuses to run on a non-healthy array
//!
//! The old adoption/attribution/unrecoverable tests are gone with the
//! blocksum store: without content hashes those verdicts no longer exist.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::ArrayCore;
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
        let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
        let window = geom.intent_window(dev.clone()).unwrap();
        let log = IntentLog::create(
            window,
            IntentParams::new([8u8; 16], REGION, pc.div_ceil(REGION)),
        )
        .await
        .unwrap();
        intents.push(log);
    }

    let data_members: Vec<Wdev> = data
        .iter()
        .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
        .collect();
    let parity_members: Vec<Wdev> = parity
        .iter()
        .map(|p| {
            let geom = MetaGeometry::parity(p.len_bytes(), REGION, small_meta()).unwrap();
            geom.parity_data(p.clone()).unwrap()
        })
        .collect();

    let core = ArrayCore::new(layout, data_members, parity_members, intents).unwrap();

    Rig { core, data, parity }
}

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
    let taken = slot.borrow_mut().take();
    taken.unwrap()
}

/// Write a deterministic pattern into every granule of every vdev, settle.
async fn fill_and_settle(core: &ArrayCore<Wdev>, master: u64, data_lens: &[u64]) -> Vec<Vec<u8>> {
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    for (v, &vlen) in data_lens.iter().enumerate() {
        for gidx in 0..granules(vlen) {
            let off = gidx * GRANULE;
            let len = (vlen - off).min(GRANULE) as usize;
            let mut rng = substream(master, &format!("fill-{v}-{gidx}"));
            let pay: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            let mut buf = AlignedBuf::new(len);
            buf.as_mut_slice().copy_from_slice(&pay);
            core.write(v, off, &buf).await.expect("fill write");
            shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
        }
    }
    core.settle().await.expect("settle");
    shadow
}

async fn scrub_to_completion(
    core: &ArrayCore<Wdev>,
    step: u64,
) -> ferraid_common::array::ScrubReport {
    loop {
        let rep = core.scrub_step(step).await.expect("scrub step");
        if rep.done {
            return rep;
        }
    }
}

/// Codeword consistency on the durable images: recomputed parity from the
/// (possibly corrupt) durable data must equal the stored durable parity.
fn audit_parity(rig: &Rig, data_lens: &[u64], n_parity: u32) {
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

fn lens_2() -> Vec<u64> {
    vec![128 * 1024, 120 * 1024]
}

/// Parity corruption: scrub detects the mismatch, rewrites parity from the
/// (true) data, and leaves the data disks byte-identical.
#[test]
fn scrub_repairs_parity_corruption() {
    let master = 0x5c4b2;
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    let mut crng = substream(master, "corrupt-parity");
    rig.parity[1].corrupt_durable(GRANULE + 100, 2048, &mut crng);
    let data_before: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let r = scrub_to_completion(&core, 8).await;
            core.settle().await.unwrap();
            r
        })
    };
    // The array was settled-consistent before the bit flips, so the
    // corrupted position must have been detected and rewritten.
    assert!(report.repaired_parity >= 1, "{report:?}");

    // Parity is a valid codeword again and the data disks were not touched
    // (scrub only ever writes parity).
    audit_parity(&rig, &lens, 2);
    let data_after: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    assert_eq!(data_before, data_after, "scrub must not write data disks");

    // Reads through the core still match the shadow.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            for (v, &vlen) in l.iter().enumerate() {
                let mut off = 0u64;
                while off < vlen {
                    let chunk = GRANULE.min(vlen - off) as usize;
                    let mut buf = AlignedBuf::new(chunk);
                    core.read(v, off, &mut buf).await.expect("read");
                    assert_eq!(
                        buf.as_slice(),
                        &shadow[v][off as usize..off as usize + chunk],
                        "content mismatch vdev {v} off {off}"
                    );
                    off += chunk as u64;
                }
            }
        });
    }
}

/// Data corruption pins the accepted UNRAID-style policy: scrub trusts the
/// data disks, rewrites parity to MATCH the corrupted data, and never
/// restores the data bytes.
#[test]
fn scrub_adopts_data_corruption_into_parity() {
    let master = 0x5c4b1;
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    // Flip bits inside granule 2 of data disk 0 (durable, silent).
    let mut crng = substream(master, "corrupt");
    rig.data[0].corrupt_durable(2 * GRANULE + 512, 1024, &mut crng);
    let corrupted = rig.data[0].durable_snapshot();
    let gs = 2 * GRANULE as usize;
    let ge = 3 * GRANULE as usize;
    assert_ne!(&corrupted[gs..ge], &shadow[0][gs..ge], "corruption landed");

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let r = scrub_to_completion(&core, 8).await;
            core.settle().await.unwrap();
            r
        })
    };
    // The mismatch is detected as a parity rewrite (no attribution exists).
    assert!(report.repaired_parity >= 1, "{report:?}");

    // The data bytes were NOT restored — the corrupt data was adopted...
    let after = rig.data[0].durable_snapshot();
    assert_eq!(
        &after[gs..ge],
        &corrupted[gs..ge],
        "scrub must not rewrite data"
    );
    assert_ne!(
        &after[gs..ge],
        &shadow[0][gs..ge],
        "data corruption must persist (accepted design trade)"
    );
    // ...and parity now forms a valid codeword over the CORRUPT data.
    audit_parity(&rig, &lens, 2);
}

/// Resumability: driving scrub in 1-granule increments produces the same
/// durable state and the same report totals as one big pass.
#[test]
fn scrub_small_steps_equal_one_big_pass() {
    let master = 0x5c4b5;
    let lens = lens_2();

    let run = |step: u64| -> (ferraid_common::array::ScrubReport, Vec<Vec<u8>>) {
        let mut exe = SimExecutor::from_seed(master);
        let rig = {
            let l = lens.clone();
            drive(&mut exe, async move { build_rig(master, &l, 2).await })
        };
        {
            let core = rig.core.clone();
            let l = lens.clone();
            drive(
                &mut exe,
                async move { fill_and_settle(&core, master, &l).await },
            );
        }
        // Identical corruption in both runs (same substream label).
        let mut crng = substream(master, "corrupt-resume");
        rig.parity[0].corrupt_durable(3 * GRANULE + 64, 512, &mut crng);

        let report = {
            let core = rig.core.clone();
            drive(
                &mut exe,
                async move { scrub_to_completion(&core, step).await },
            )
        };
        let snaps = rig
            .data
            .iter()
            .chain(rig.parity.iter())
            .map(|d| d.durable_snapshot())
            .collect();
        (report, snaps)
    };

    let (big, big_snaps) = run(1_000_000);
    let (small, small_snaps) = run(1);
    assert!(big.done && small.done);
    assert_eq!(big.total_granules, small.total_granules);
    assert_eq!(big.clean, small.clean, "clean counts diverge");
    assert_eq!(
        big.repaired_parity, small.repaired_parity,
        "repair counts diverge"
    );
    assert!(big.repaired_parity >= 1, "{big:?}");
    assert_eq!(
        big_snaps, small_snaps,
        "incremental scrub must converge to the same durable state"
    );
}

/// Scrub refuses non-healthy arrays (unchanged behavior).
#[test]
fn scrub_refuses_degraded_array() {
    let master = 0x5c4b6;
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        );
    }

    rig.data[0].kill();
    rig.core.fail_disk(DiskRef::Data(0));

    let res = {
        let core = rig.core.clone();
        drive(&mut exe, async move { core.scrub_step(8).await })
    };
    assert!(res.is_err(), "scrub must refuse a degraded array: {res:?}");
}
