//! M8 integration: scrub detection, attribution, and repair.
//!
//! - silent corruption within parity tolerance is detected, attributed to
//!   the right disk, and repaired to the original bytes
//! - corruption beyond tolerance is reported unrecoverable and never
//!   "repaired" into fabricated data
//! - UNKNOWN hashes (e.g. after blocksum-metadata loss) are adopted from
//!   verified-consistent stripes

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::{ArrayCore, VerifyMode};
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::blocksum::{BlocksumParams, BlocksumStore, DiskRef, hash_granule};
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::parity::ParityCode;
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

struct Rig {
    core: Rc<ArrayCore<SimDev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    ssd_sums: SimDev,
    ssd_intent: SimDev,
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> Rig {
    let n_data = data_lens.len() as u32;
    let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();

    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::new(l, substream(master, &format!("data{i}"))))
        .collect();
    let max_len = data_lens.iter().copied().max().unwrap();
    let pcover = granules(max_len) * GRANULE;
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(pcover, substream(master, &format!("parity{j}"))))
        .collect();

    let total_granules: u64 =
        data_lens.iter().map(|&l| granules(l)).sum::<u64>() + n_parity as u64 * granules(pcover);
    let ssd_sums = SimDev::new((16 + total_granules) * 4096, substream(master, "ssd-sums"));
    let ssd_intent = SimDev::new(64 * 4096, substream(master, "ssd-intent"));

    let mut disks = Vec::new();
    for (i, &l) in data_lens.iter().enumerate() {
        disks.push((DiskRef::Data(i as u32), granules(l)));
    }
    for j in 0..n_parity {
        disks.push((DiskRef::Parity(j), granules(pcover)));
    }
    let sums = BlocksumStore::create(
        ssd_sums.clone(),
        BlocksumParams::new([8u8; 16], master ^ 0x5c4b, GRANULE, disks),
    )
    .await
    .unwrap();
    let intent = IntentLog::create(
        ssd_intent.clone(),
        IntentParams::new([8u8; 16], REGION, pcover.div_ceil(REGION)),
    )
    .await
    .unwrap();
    ssd_sums.flush().await.unwrap();
    ssd_intent.flush().await.unwrap();

    let core = ArrayCore::new(
        layout,
        data.clone(),
        parity.clone(),
        sums,
        intent,
        VerifyMode::Aligned,
    )
    .unwrap();

    Rig {
        core,
        data,
        parity,
        ssd_sums,
        ssd_intent,
    }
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
async fn fill_and_settle(core: &ArrayCore<SimDev>, master: u64, data_lens: &[u64]) -> Vec<Vec<u8>> {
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

async fn scrub_to_completion(core: &ArrayCore<SimDev>) -> ferraid_common::array::ScrubReport {
    loop {
        let rep = core.scrub_step(8).await.expect("scrub step");
        if rep.done {
            return rep;
        }
    }
}

/// Parity codeword + shadow read-back audit.
async fn verify_against_shadow(core: &ArrayCore<SimDev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    for (v, &vlen) in data_lens.iter().enumerate() {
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
}

fn audit_parity(rig: &Rig, data_lens: &[u64], n_parity: u32) {
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let gsize = GRANULE as usize;
    let mut code = ParityCode::new(data_lens.len(), n_parity as usize).unwrap();
    for gpos in 0..psnaps[0].len() / gsize {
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

#[test]
fn scrub_repairs_data_corruption() {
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

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move { scrub_to_completion(&core).await })
    };
    assert_eq!(report.unrecoverable, 0, "{report:?}");
    assert!(report.repaired_data >= 1, "{report:?}");

    // The corruption is healed: contents match the shadow again and the
    // stripe algebra holds.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            verify_against_shadow(&core, &l, &shadow).await;
            core.settle().await.unwrap();
        });
    }
    audit_parity(&rig, &lens, 2);
}

#[test]
fn scrub_repairs_parity_corruption() {
    let master = 0x5c4b2;
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let _shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    let mut crng = substream(master, "corrupt-parity");
    rig.parity[1].corrupt_durable(GRANULE + 100, 2048, &mut crng);

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let r = scrub_to_completion(&core).await;
            core.settle().await.unwrap();
            r
        })
    };
    assert_eq!(report.unrecoverable, 0, "{report:?}");
    assert!(report.repaired_parity >= 1, "{report:?}");
    audit_parity(&rig, &lens, 2);
}

#[test]
fn scrub_reports_beyond_tolerance() {
    let master = 0x5c4b3;
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    // XOR array: tolerance is a single located corruption per stripe.
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 1).await })
    };
    let _shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    // Corrupt the SAME granule position on both data disks: two mismatches,
    // one parity — beyond tolerance.
    let mut crng = substream(master, "corrupt-both");
    let before0 = rig.data[0].durable_snapshot();
    let before1 = rig.data[1].durable_snapshot();
    rig.data[0].corrupt_durable(GRANULE, 512, &mut crng);
    rig.data[1].corrupt_durable(GRANULE, 512, &mut crng);

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move { scrub_to_completion(&core).await })
    };
    assert!(report.unrecoverable >= 1, "{report:?}");
    assert_eq!(report.repaired_data, 0, "{report:?}");

    // Nothing was fabricated: the damaged stripes are untouched except for
    // the corruption itself.
    let after0 = rig.data[0].durable_snapshot();
    let after1 = rig.data[1].durable_snapshot();
    let gs = GRANULE as usize;
    assert_eq!(&before0[..gs], &after0[..gs]);
    assert_eq!(&before1[..gs], &after1[..gs]);
    assert_ne!(&before0[gs..2 * gs], &after0[gs..2 * gs]); // still corrupt
    assert_ne!(&before1[gs..2 * gs], &after1[gs..2 * gs]);
}

#[test]
fn scrub_adopts_unknown_hashes() {
    let master = 0x5c4b4;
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
    drop(rig.core);

    // Simulate blocksum-metadata damage: shred two table pages, then
    // reassemble the array from the same devices.
    let mut crng = substream(master, "shred-sums");
    rig.ssd_sums.corrupt_durable(2 * 4096, 2 * 4096, &mut crng);

    let (core, report) = {
        let ssd_sums = rig.ssd_sums.clone();
        let ssd_intent = rig.ssd_intent.clone();
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let n_data = lens.len() as u32;
        drive(&mut exe, async move {
            let sums = BlocksumStore::open(ssd_sums).await.expect("reopen sums");
            let intent = IntentLog::open(ssd_intent).await.expect("reopen intent");
            let layout = ArrayLayout::new(GRANULE, REGION, n_data, 2).unwrap();
            let core =
                ArrayCore::new(layout, data, parity, sums, intent, VerifyMode::Aligned).unwrap();
            core.recover().await.expect("recover");
            let report = scrub_to_completion(&core).await;
            core.settle().await.unwrap();
            (core, report)
        })
    };
    assert!(report.adopted >= 1, "{report:?}");
    assert_eq!(report.unrecoverable, 0, "{report:?}");

    // Adopted hashes are correct: verified reads now succeed everywhere.
    {
        let l = lens.clone();
        drive(&mut exe, async move {
            verify_against_shadow(&core, &l, &shadow).await;
        });
    }

    // And the store itself has no UNKNOWN entries left for written granules.
    let (sums_ok,) = {
        let ssd_sums = rig.ssd_sums.clone();
        let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
        drive(&mut exe, async move {
            let sums = BlocksumStore::open(ssd_sums).await.unwrap();
            let seed = sums.params().array_seed();
            for (i, snap) in dsnaps.iter().enumerate() {
                for g in 0..granules(snap.len() as u64) {
                    let stored = sums.get(DiskRef::Data(i as u32), g).await.unwrap();
                    assert_ne!(
                        stored,
                        ferraid_common::blocksum::HASH_UNKNOWN,
                        "data {i} granule {g} still UNKNOWN"
                    );
                    let gs = (g * GRANULE) as usize;
                    let mut content = vec![0u8; GRANULE as usize];
                    let n = (snap.len() - gs).min(GRANULE as usize);
                    content[..n].copy_from_slice(&snap[gs..gs + n]);
                    assert_eq!(hash_granule(seed, &content), stored);
                }
            }
            (true,)
        })
    };
    assert!(sums_ok);
}
