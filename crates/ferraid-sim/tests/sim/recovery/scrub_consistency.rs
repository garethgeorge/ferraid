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

use ferraid_core::array::{ArrayCore, ArrayError};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive};
use ferraid_sim::{SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [8u8; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn granules(len: u64) -> u64 {
    testkit::granules(len, GRANULE)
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

async fn scrub_to_completion(
    core: &ArrayCore<SimDev>,
    step: u64,
) -> ferraid_core::array::ScrubReport {
    loop {
        let rep = core.scrub_step(step).await.expect("scrub step");
        if rep.progress.done {
            assert!(core.scrub_report().is_none(), "state cleared when done");
            return rep;
        }
        // The in-flight getter is a snapshot of the same report the step
        // returned.
        assert_eq!(core.scrub_report().as_ref(), Some(&rep));
    }
}

/// Codeword consistency on the durable images: recomputed parity from the
/// (possibly corrupt) durable data must equal the stored durable parity.
fn audit_parity(rig: &SimRig, data_lens: &[u64], n_parity: u32) {
    testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, GRANULE, None)
        .expect("parity codeword consistency");
}

fn lens_2() -> Vec<u64> {
    vec![128 * 1024, 120 * 1024]
}

/// Parity corruption: scrub detects the mismatch, rewrites parity from the
/// (true) data, and leaves the data disks byte-identical.
#[test]
fn scrub_repairs_parity_corruption() {
    let _seed = sim_test_seed("scrub_repairs_parity_corruption");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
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
    // The report says WHERE: the repair sample records every repaired
    // granule (well under the cap here) and covers the corrupted range.
    assert_eq!(report.repairs.total(), report.repaired_parity, "{report:?}");
    assert!(
        report.repairs.items.contains(&1),
        "corruption at granule 1 must appear in the repair sample: {report:?}"
    );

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
    let _seed = sim_test_seed("scrub_adopts_data_corruption_into_parity");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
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
    let _seed = sim_test_seed("scrub_small_steps_equal_one_big_pass");
    let master = _seed.get();
    let lens = lens_2();

    let run = |step: u64| -> (ferraid_core::array::ScrubReport, Vec<Vec<u8>>) {
        let mut exe = SimExecutor::from_seed(master);
        let rig = {
            let l = lens.clone();
            drive(&mut exe, async move {
                SimRig::build(master, &l, 2, params())
                    .await
                    .expect("rig built")
            })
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
    assert!(big.progress.done && small.progress.done);
    assert_eq!(big.progress.total, small.progress.total);
    assert_eq!(big.clean, small.clean, "clean counts diverge");
    assert_eq!(
        big.repaired_parity, small.repaired_parity,
        "repair counts diverge"
    );
    assert!(big.repaired_parity >= 1, "{big:?}");
    assert_eq!(
        big.repairs, small.repairs,
        "repair samples diverge between step sizes"
    );
    assert_eq!(
        big_snaps, small_snaps,
        "incremental scrub must converge to the same durable state"
    );
}

/// Scrub refuses non-healthy arrays (unchanged behavior).
#[test]
fn scrub_refuses_degraded_array() {
    let _seed = sim_test_seed("scrub_refuses_degraded_array");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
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
    assert!(
        matches!(
            res,
            Err(ArrayError::Geometry("scrub requires a healthy array"))
        ),
        "scrub must refuse a degraded array: {res:?}"
    );
}
