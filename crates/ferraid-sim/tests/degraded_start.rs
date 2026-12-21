//! Degraded start: bringing an array online with a data disk ABSENT (its
//! device gone, backed by an inert placeholder). The two behaviours proved
//! here are the ones the daemon's `--allow-degraded` path relies on:
//!
//! - recovery of a dirty region RECONSTRUCTS an absent disk's shard from the
//!   survivors + parity instead of reading the placeholder — verified by
//!   corrupting the absent device's bytes and asserting the reconstructed read
//!   still returns the ORIGINAL data (a read-and-fold would return garbage);
//! - past the redundancy (more absent than parity can absorb) recovery does
//!   NOT wedge: it skips the unrecoverable granules and still completes, so the
//!   array comes online and the survivors serve their own data.
//!
//! A merely Failed-but-present disk is exercised by `degraded_rebuild.rs` and
//! the fuzz harness (which never marks a disk Absent), where recovery reads the
//! disk's frozen bytes — the opposite of the Absent policy pinned here.

use ferraid_core::array::ArrayCore;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{RigParams, SimRig, drive};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [9u8; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn payload(master: u64, tag: u64, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("pay-{tag}"));
    (0..len).map(|_| rng.random()).collect()
}

/// Write one granule of known content to `vdev` at offset 0.
async fn write_granule(core: &ArrayCore<SimDev>, vdev: usize, data: &[u8]) {
    let mut buf = AlignedBuf::new(data.len());
    buf.as_mut_slice().copy_from_slice(data);
    core.write(vdev, 0, &buf).await.expect("write");
}

#[test]
fn absent_data_recover_reconstructs_from_survivors() {
    // 2 data + 1 parity (XOR): a single absent data disk is within tolerance.
    let _seed = sim_test_seed("absent_data_recover_reconstructs_from_survivors");
    let master = _seed.get();
    let lens = vec![128 * 1024, 128 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p0 = payload(master, 0, GRANULE as usize);
    let p1 = payload(master, 1, GRANULE as usize);

    {
        let core = rig.core.clone();
        let (p0, p1) = (p0.clone(), p1.clone());
        drive(&mut exe, async move {
            // Clear the create-time all-dirty baseline so recovery below works
            // a small, known dirty set.
            core.settle().await.unwrap();
            // Known content; parity is kept RMW-consistent and the regions go
            // dirty. Flush makes it durable but leaves the intent dirty (no
            // settle), so recovery has real work to do.
            write_granule(&core, 0, &p0).await;
            write_granule(&core, 1, &p1).await;
            core.flush(0).await.unwrap();
            core.flush(1).await.unwrap();
        });
    }

    // Model the vanished disk's placeholder: garbage where the real bytes were.
    // If recovery READ this device it would fold the garbage into parity and
    // the reconstructed read below would return it.
    {
        let mut rng = substream(master, "corrupt");
        rig.data[0].corrupt_durable(0, GRANULE, &mut rng);
    }

    rig.core.mark_absent(DiskRef::Data(0));
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let report = core.recover().await.expect("degraded recover completes");
            assert_eq!(
                report.unrecoverable_granules, 0,
                "one absent disk with P=1 is fully recoverable: {report:?}"
            );
        });
    }

    {
        let core = rig.core.clone();
        let (p0, p1) = (p0.clone(), p1.clone());
        drive(&mut exe, async move {
            // The absent vdev reconstructs the ORIGINAL data — proof that
            // recovery reconstructed rather than folding the corrupt placeholder.
            let mut back = AlignedBuf::new(GRANULE as usize);
            core.read(0, 0, &mut back).await.expect("degraded read");
            assert_eq!(
                back.as_slice(),
                &p0[..],
                "absent vdev must reconstruct original data, not the corrupt placeholder"
            );
            // Survivor is read directly.
            let mut b1 = AlignedBuf::new(GRANULE as usize);
            core.read(1, 0, &mut b1).await.expect("survivor read");
            assert_eq!(b1.as_slice(), &p1[..]);
        });
    }

    let stats = rig.core.stats();
    assert!(stats.reconstructed_granules > 0, "reconstruction happened");
}

#[test]
fn absent_beyond_parity_is_unrecoverable_but_starts() {
    // 3 data + 1 parity: marking TWO data disks absent exceeds P=1. Recovery
    // must skip the unrecoverable granules and still complete so the array can
    // come online for the reachable data.
    let _seed = sim_test_seed("absent_beyond_parity_is_unrecoverable_but_starts");
    let master = _seed.get();
    let lens = vec![96 * 1024, 96 * 1024, 96 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p2 = payload(master, 2, GRANULE as usize);
    {
        let core = rig.core.clone();
        let p2 = p2.clone();
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_granule(&core, 0, &payload(master, 0, GRANULE as usize)).await;
            write_granule(&core, 1, &payload(master, 1, GRANULE as usize)).await;
            write_granule(&core, 2, &p2).await;
            for v in 0..3 {
                core.flush(v).await.unwrap();
            }
        });
    }

    rig.core.mark_absent(DiskRef::Data(0));
    rig.core.mark_absent(DiskRef::Data(1));
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let report = core.recover().await.expect("recovery still completes");
            assert!(
                report.unrecoverable_granules > 0,
                "two absent disks past P=1 leave unrecoverable granules: {report:?}"
            );
        });
    }

    // The surviving data disk serves its own reads directly.
    {
        let core = rig.core.clone();
        let p2 = p2.clone();
        drive(&mut exe, async move {
            let mut back = AlignedBuf::new(GRANULE as usize);
            core.read(2, 0, &mut back).await.expect("survivor read");
            assert_eq!(back.as_slice(), &p2[..]);
        });
    }
}

/// Regression (#8.6): a degraded start where a data disk is present-but-`Failed`
/// (not `Absent`) AND returns fatal `ErrIo` on a bad sector MUST fall back to
/// reconstructing that granule from survivors + parity during `recover()`,
/// instead of aborting boot.
#[test]
fn degraded_start_present_failed_data_with_bad_sector_reconstructs() {
    let _seed = sim_test_seed("degraded_start_present_failed_data_with_bad_sector_reconstructs");
    let master = _seed.get();
    let lens = vec![128 * 1024, 128 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p0 = payload(master, 0, GRANULE as usize);
    let p1 = payload(master, 1, GRANULE as usize);

    {
        let core = rig.core.clone();
        let (p0, p1) = (p0.clone(), p1.clone());
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_granule(&core, 0, &p0).await;
            write_granule(&core, 1, &p1).await;
            core.flush(0).await.unwrap();
            core.flush(1).await.unwrap();
        });
    }

    // Data(0) is present-but-Failed (e.g. failed earlier, still attached at
    // degraded start) and its sector at offset 0 returns a fatal read EIO.
    rig.core.fail_disk_for_recovery(DiskRef::Data(0));
    rig.data[0].set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });

    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let report = core
                .recover()
                .await
                .expect("recover must reconstruct present-Failed data disk on fatal read EIO");
            assert_eq!(
                report.unrecoverable_granules, 0,
                "single failed data disk with P=1 must reconstruct cleanly: {report:?}"
            );
        });
    }

    {
        let core = rig.core.clone();
        let (p0, p1) = (p0.clone(), p1.clone());
        drive(&mut exe, async move {
            let mut back = AlignedBuf::new(GRANULE as usize);
            core.read(0, 0, &mut back).await.expect("degraded read");
            assert_eq!(
                back.as_slice(),
                &p0[..],
                "reconstructed read of present-Failed data[0] must match original payload"
            );
            let mut b1 = AlignedBuf::new(GRANULE as usize);
            core.read(1, 0, &mut b1).await.expect("survivor read");
            assert_eq!(b1.as_slice(), &p1[..]);
        });
    }
}
