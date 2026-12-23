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

mod degraded_param_fuzz {
    use std::cell::RefCell;
    use std::rc::Rc;

    use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
    use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::intent::IntentLog;
    use ferraid_core::layout::{align_down, align_up};
    use ferraid_sim::testkit::{
        self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
        check_parity, check_parity_against_images, drive, health_for, intent_dev_len,
        parity_dev_len, pcover, power_cut_all,
    };
    use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    #[derive(Clone)]
    pub(super) struct CaseGeom {
        pub(super) p_i: usize,
        pub(super) r_i: usize,
        pub(super) a_i: usize,
        pub(super) n_parity: u32,
        pub(super) granule: u64,
        pub(super) region: u64,
        pub(super) io_align: u32,
        pub(super) data_lens: Vec<u64>,
        pub(super) tall_idx: usize,
        pub(super) uuid: [u8; 16],
    }

    impl CaseGeom {
        pub(super) fn align_bit(&self) -> u8 {
            1u8 << self.a_i
        }

        pub(super) fn ratio_bit(&self) -> u8 {
            1u8 << self.r_i
        }

        pub(super) fn arm2(&self) -> usize {
            (self.p_i + self.r_i) % 2
        }

        pub(super) fn arm3(&self) -> usize {
            (self.p_i + self.r_i + self.a_i) % 3
        }

        pub(super) fn params(&self) -> RigParams {
            RigParams::new(self.granule, self.region, self.uuid)
        }

        pub(super) fn parity_cover(&self) -> u64 {
            let max_len = self.data_lens.iter().copied().max().unwrap_or(0);
            align_up(max_len, self.io_align as u64)
        }

        pub(super) fn total_granules(&self) -> u64 {
            self.parity_cover().div_ceil(self.granule)
        }

        pub(super) fn last_region(&self) -> u64 {
            (self.parity_cover() - 1) / self.region
        }

        pub(super) fn last_region_granules(&self) -> u64 {
            let rstart = self.last_region() * self.region;
            (self.parity_cover() - rstart).div_ceil(self.granule)
        }
    }

    #[derive(Default, Debug)]
    pub(super) struct Coverage {
        pub(super) cases: usize,
        pub(super) p1: usize,
        pub(super) p2: usize,
        pub(super) p3: usize,
        pub(super) ratio1: usize,
        pub(super) ratio4: usize,
        pub(super) ratio16: usize,
        pub(super) align512_non4k_tail: usize,
        pub(super) align4096_partial_tail: usize,
        pub(super) absent_corrupt_placeholder_reconstructed: usize,
        pub(super) absent_zero_handle_and_mixed_parity: usize,
        pub(super) absent_mid_recover_parity_fault: usize,
        pub(super) failed_for_recovery_final_fatal_fallback: usize,
        pub(super) failed_for_recovery_final_transient_frozen_truth: usize,
        pub(super) beyond_tolerance_ragged_partial_tail_reconstructed: usize,
        pub(super) degraded_post_recovery_clear_idle_race: usize,
        // 2-bit io_align (0b11) and 3-bit ratio (0b111) masks per arm.
        pub(super) absent_corrupt_align_mask: u8,
        pub(super) absent_corrupt_ratio_mask: u8,
        pub(super) absent_zero_handle_align_mask: u8,
        pub(super) absent_zero_handle_ratio_mask: u8,
        pub(super) absent_mid_recover_align_mask: u8,
        pub(super) absent_mid_recover_ratio_mask: u8,
        pub(super) ffr_fatal_align_mask: u8,
        pub(super) ffr_transient_align_mask: u8,
        pub(super) beyond_tol_ragged_align_mask: u8,
        pub(super) beyond_tol_ragged_ratio_mask: u8,
    }

    fn make_dev(len: u64, io_align: u32, rng: ChaCha8Rng) -> SimDev {
        if io_align == 512 {
            SimDev::new(len, rng)
        } else {
            SimDev::with_atomic_unit(len, io_align, rng)
        }
    }

    fn pick_partial_tail(granule: u64, io_align: u32, rng: &mut ChaCha8Rng) -> u64 {
        if io_align == 512 {
            const ODD_512: &[u64] = &[512, 1536, 2560, 3584];
            ODD_512[rng.random_range(0..ODD_512.len())]
        } else {
            let max_blocks = (granule / 4096) - 1;
            rng.random_range(1..=max_blocks) * 4096
        }
    }

    pub(super) const PARITIES: [u32; 3] = [1, 2, 3];
    pub(super) const RATIOS: [u64; 3] = [1, 4, 16];
    pub(super) const ALIGNS: [u32; 2] = [512, 4096];

    pub(super) fn make_geom(
        case_idx: usize,
        p_i: usize,
        r_i: usize,
        a_i: usize,
        rng: &mut ChaCha8Rng,
    ) -> CaseGeom {
        let n_parity = PARITIES[p_i];
        let ratio = RATIOS[r_i];
        let io_align = ALIGNS[a_i];
        let granule: u64 = if io_align == 512 { 4096 } else { 8192 };
        let region = granule * ratio;
        let n_data = (n_parity as usize) + 2;
        let tall_idx = rng.random_range(0..n_data);
        let tall_tail = pick_partial_tail(granule, io_align, rng);
        let tall_len = region + tall_tail;
        assert_ne!(tall_len % granule, 0);
        if io_align == 512 {
            assert_eq!(tall_len % 512, 0);
            assert_ne!(tall_len % 4096, 0);
        } else {
            assert_eq!(tall_len % 4096, 0);
        }

        let mut data_lens = Vec::with_capacity(n_data);
        for i in 0..n_data {
            if i == tall_idx {
                data_lens.push(tall_len);
            } else if i == (tall_idx + 1) % n_data {
                // Second tall disk with a distinct partial final granule (or
                // exact match if tail happens to collide) so ragged tails vary.
                let other_tail = pick_partial_tail(granule, io_align, rng).min(tall_tail);
                data_lens.push(region + other_tail);
            } else {
                // Shorter ragged disks staying within region 0 (`<= region`).
                let short_len = if ratio >= 4 {
                    granule + pick_partial_tail(granule, io_align, rng)
                } else if io_align == 512 {
                    region - 512
                } else {
                    region
                };
                data_lens.push(align_down(short_len.max(io_align as u64), io_align as u64));
            }
        }

        let mut uuid = [0xD5u8; 16];
        uuid[0] = (case_idx as u8).wrapping_add(1);
        uuid[1] = n_parity as u8;
        uuid[2] = ratio as u8;
        uuid[3] = (io_align / 512) as u8;

        CaseGeom {
            p_i,
            r_i,
            a_i,
            n_parity,
            granule,
            region,
            io_align,
            data_lens,
            tall_idx,
            uuid,
        }
    }

    async fn build_rig(case_seed: u64, tag: &str, g: &CaseGeom) -> Result<SimRig, String> {
        let pc = pcover(&g.data_lens, g.granule);
        let plen = parity_dev_len(pc, g.region);
        let ilen = intent_dev_len(pc, g.region);

        let data: Vec<SimDev> = g
            .data_lens
            .iter()
            .enumerate()
            .map(|(i, &l)| make_dev(l, g.io_align, substream(case_seed, &format!("{tag}-d{i}"))))
            .collect();
        let parity: Vec<SimDev> = (0..g.n_parity as usize)
            .map(|j| {
                make_dev(
                    plen,
                    g.io_align,
                    substream(case_seed, &format!("{tag}-p{j}")),
                )
            })
            .collect();
        let intents: Vec<SimDev> = (0..g.n_parity as usize)
            .map(|j| SimDev::new(ilen, substream(case_seed, &format!("{tag}-i{j}"))))
            .collect();

        let data_specs: Vec<DataSlotSpec> =
            data.iter().cloned().map(DataSlotSpec::healthy).collect();
        let parity_specs: Vec<ParitySlotSpec> = parity
            .iter()
            .cloned()
            .zip(intents.iter().cloned())
            .map(|(p, i)| ParitySlotSpec::healthy(p, i, IntentInitMode::CreateClean))
            .collect();

        let core = assemble_sim_core(g.params(), data_specs, parity_specs).await?;
        assert_eq!(core.io_align(), g.io_align);
        assert_eq!(core.parity_cover(), g.parity_cover());
        Ok(SimRig {
            core,
            data,
            parity,
            intents,
        })
    }

    fn fill_bytes(rng: &mut ChaCha8Rng, len: usize) -> Vec<u8> {
        (0..len).map(|_| rng.random()).collect()
    }

    async fn write_clamped(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        vdev: usize,
        off: u64,
        shadow: &mut [Vec<u8>],
        rng: &mut ChaCha8Rng,
    ) -> Result<(), ArrayError> {
        let vlen = g.data_lens[vdev];
        let len = align_down((vlen - off).min(g.granule), g.io_align as u64) as usize;
        assert!(len > 0);
        let pay = fill_bytes(rng, len);
        let mut buf = AlignedBuf::new(len);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(vdev, off, &buf).await?;
        shadow[vdev][off as usize..off as usize + len].copy_from_slice(&pay);
        Ok(())
    }

    async fn populate_all(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        seed: u64,
        tag: &str,
        settle: bool,
    ) -> Vec<Vec<u8>> {
        let mut rng = substream(seed, tag);
        let mut shadow: Vec<Vec<u8>> = g.data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for (v, &vlen) in g.data_lens.iter().enumerate() {
            let gc = vlen.div_ceil(g.granule);
            let indices: Vec<u64> = if gc <= 6 {
                (0..gc).collect()
            } else {
                vec![0, 1, gc / 2, gc - 2, gc - 1]
            };
            for gidx in indices {
                let off = gidx * g.granule;
                let len = align_down((vlen - off).min(g.granule), g.io_align as u64);
                if len == 0 {
                    continue;
                }
                write_clamped(core, g, v, off, &mut shadow, &mut rng)
                    .await
                    .expect("populate write");
            }
        }
        if settle {
            core.settle().await.expect("populate settle");
        } else {
            core.flush_all().await.expect("populate flush_all");
        }
        shadow
    }

    fn push_n_noop_then_fault(dev: &SimDev, kind: OpKind, skip: u64, fault: FaultAction) {
        for _ in 0..skip {
            dev.push_fault(kind, FaultAction::DelaySteps(0));
        }
        dev.push_fault(kind, fault);
    }

    fn substream_seed(master: u64, label: &str) -> u64 {
        substream(master, label).random()
    }

    /// Phase 1: Within-tolerance degraded start (`<= P` absent data/parity)
    /// across corrupted-placeholder `mark_absent`, zero-handle `Absent` specs,
    /// mid-recovery transient/fatal faults on the final partial granule, and
    /// post-recovery live degraded write + `clear_idle` race.
    pub(super) fn run_within_tolerance_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-wt"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_rig(case_seed, "wt", &g).await.expect("wt rig")
            })
        };
        let mut shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                populate_all(&core, &g, case_seed, "wt-fill", false).await
            })
        };

        let n_data = g.data_lens.len();
        let survivor_idx = (g.tall_idx + 1) % n_data;
        let last_r = g.last_region();
        let last_r_granules = g.last_region_granules();

        match g.arm3() {
            0 => {
                // `mark_absent` on `P` data disks (including `tall_idx`) AFTER
                // corrupting their entire durable image (including partial final
                // granule) + transient read fault on `parity[0]` at final granule!
                let mut absent_data = vec![g.tall_idx];
                for i in 0..n_data {
                    if absent_data.len() == g.n_parity as usize {
                        break;
                    }
                    if i != g.tall_idx && i != survivor_idx {
                        absent_data.push(i);
                    }
                }
                assert_eq!(absent_data.len(), g.n_parity as usize);

                let mut crng = substream(case_seed, "wt0-corrupt");
                for &v in &absent_data {
                    rig.data[v].corrupt_durable(0, g.data_lens[v], &mut crng);
                    rig.core.mark_absent(DiskRef::Data(v as u32));
                }

                // Step region 0, then inject a transient read fault on
                // `parity[0]` at the final partial granule.
                if last_r > 0 {
                    let core = rig.core.clone();
                    drive(&mut exe, async move {
                        let r0 = core.recover_step(1).await.expect("recover r0");
                        assert!(!r0.progress.done);
                    });
                }
                push_n_noop_then_fault(
                    &rig.parity[0],
                    OpKind::Read,
                    last_r_granules - 1,
                    FaultAction::ErrIo { transient: true },
                );
                {
                    let core = rig.core.clone();
                    drive(&mut exe, async move {
                        let err = core
                            .recover_step(1)
                            .await
                            .expect_err("transient parity read on final granule must error");
                        assert!(matches!(
                            err,
                            ArrayError::Dev(DevError::Io {
                                transient: true,
                                ..
                            })
                        ));
                        let rep = core.recover().await.expect("retry degraded recover");
                        assert!(rep.progress.done);
                        assert!(!rep.was_clean);
                        assert_eq!(rep.unrecoverable_granules, 0);
                    });
                }
                assert_eq!(rig.parity[0].fault_fires().transient_eio, 1);
                assert!(rig.core.stats().reconstructed_granules > 0);
                {
                    let core = rig.core.clone();
                    let dl = g.data_lens.clone();
                    let gran = g.granule;
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        testkit::verify_all(&core, &dl, &sh, gran).await.expect(
                            "absent disks must reconstruct original shadow, not corrupt bytes",
                        );
                    });
                }
                let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                check_parity_against_images(
                    &slices,
                    &rig.parity,
                    g.io_align,
                    g.n_parity,
                    g.granule,
                    None,
                )
                .expect("parity consistent with shadow after corrupt-placeholder absent recovery");
                cov.absent_corrupt_placeholder_reconstructed += 1;
                cov.absent_corrupt_align_mask |= g.align_bit();
                cov.absent_corrupt_ratio_mask |= g.ratio_bit();
            }
            1 => {
                // Zero-handle `DataSlotSpec::absent` (+ `ParitySlotSpec::absent`
                // for P >= 2, hitting exact tolerance `d_abs + p_abs == P`),
                // followed by a live degraded write + `clear_idle` race!
                power_cut_all(&rig);
                let absent_parity: Vec<usize> = if g.n_parity >= 2 {
                    vec![(g.p_i + g.r_i) % g.n_parity as usize]
                } else {
                    Vec::new()
                };
                let target_d_abs = (g.n_parity as usize) - absent_parity.len();
                let mut absent_data = vec![g.tall_idx];
                for i in 0..n_data {
                    if absent_data.len() == target_d_abs {
                        break;
                    }
                    if i != g.tall_idx && i != survivor_idx {
                        absent_data.push(i);
                    }
                }
                assert_eq!(absent_data.len() + absent_parity.len(), g.n_parity as usize);

                let data_specs: Vec<DataSlotSpec> = rig
                    .data
                    .iter()
                    .enumerate()
                    .map(|(i, d)| {
                        if absent_data.contains(&i) {
                            DataSlotSpec::absent(g.data_lens[i], d.io_align())
                        } else {
                            DataSlotSpec::healthy(d.clone())
                        }
                    })
                    .collect();
                let parity_specs: Vec<ParitySlotSpec> = rig
                    .parity
                    .iter()
                    .zip(rig.intents.iter())
                    .enumerate()
                    .map(|(j, (p, i))| {
                        if absent_parity.contains(&j) {
                            ParitySlotSpec::Absent {
                                len_bytes: p.len_bytes(),
                                io_align: p.io_align(),
                            }
                        } else {
                            ParitySlotSpec::healthy(
                                p.clone(),
                                i.clone(),
                                IntentInitMode::OpenOrRecreate,
                            )
                        }
                    })
                    .collect();
                let live_parity: Vec<usize> = (0..g.n_parity as usize)
                    .filter(|j| !absent_parity.contains(j))
                    .collect();
                assert!(!live_parity.is_empty());

                let core1 = {
                    let params = g.params();
                    drive(&mut exe, async move {
                        assemble_sim_core(params, data_specs, parity_specs)
                            .await
                            .expect("zero-handle degraded assemble")
                    })
                };
                assert_eq!(core1.io_align(), g.io_align);
                assert_eq!(core1.parity_cover(), g.parity_cover());

                {
                    let c = core1.clone();
                    let dl = g.data_lens.clone();
                    let gran = g.granule;
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        let rep = c.recover().await.expect("zero-handle recover");
                        assert!(rep.progress.done);
                        assert!(!rep.was_clean);
                        assert_eq!(rep.unrecoverable_granules, 0);
                        testkit::verify_all(&c, &dl, &sh, gran)
                            .await
                            .expect("zero-handle absent shadow equality");
                    });
                }
                for &j in &live_parity {
                    let idev = rig.intents[j].clone();
                    drive(&mut exe, async move {
                        let log = IntentLog::open(idev).await.unwrap();
                        assert!(log.dirty_regions().is_empty());
                        assert!(log.was_clean_shutdown());
                    });
                }
                let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                check_parity_against_images(
                    &slices,
                    &rig.parity,
                    g.io_align,
                    g.n_parity,
                    g.granule,
                    Some(&live_parity),
                )
                .expect("live parity matches shadow after zero-handle degraded recovery");
                cov.absent_zero_handle_and_mixed_parity += 1;
                cov.absent_zero_handle_align_mask |= g.align_bit();
                cov.absent_zero_handle_ratio_mask |= g.ratio_bit();

                // Live degraded write on healthy survivor's final partial
                // granule + deterministic mid-flush `clear_idle(5000, 0)` race!
                let surv_last_off = (g.data_lens[survivor_idx].div_ceil(g.granule) - 1) * g.granule;
                let surv_last_r = surv_last_off / g.region;
                shadow = {
                    let c = core1.clone();
                    let g = g.clone();
                    drive(&mut exe, async move {
                        let mut wrng = substream(case_seed, "wt1-live-pre");
                        write_clamped(&c, &g, survivor_idx, surv_last_off, &mut shadow, &mut wrng)
                            .await
                            .expect("degraded live pre-write");
                        shadow
                    })
                };
                let first_live_p = live_parity[0];
                rig.parity[first_live_p].push_fault(OpKind::Flush, FaultAction::DelaySteps(16));
                let ci_done = Rc::new(RefCell::new(None::<u64>));
                {
                    let c = core1.clone();
                    let ci_done = ci_done.clone();
                    exe.spawn(async move {
                        let n = c.clear_idle(5000, 0).await.unwrap();
                        *ci_done.borrow_mut() = Some(n);
                    });
                }
                {
                    let d_surv = rig.data[survivor_idx].clone();
                    let mid = exe.run_until(move || d_surv.volatile_sector_count() == 0, 100_000);
                    assert!(matches!(mid, ferraid_sim::RunOutcome::PredicateMet));
                }
                assert!(ci_done.borrow().is_none());

                let wr_done = Rc::new(RefCell::new(false));
                let sh_cell = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
                {
                    let c = core1.clone();
                    let g = g.clone();
                    let wr_done = wr_done.clone();
                    let sh2 = sh_cell.clone();
                    exe.spawn(async move {
                        let mut s = sh2.take();
                        let mut wrng = substream(case_seed, "wt1-live-overlap");
                        write_clamped(&c, &g, survivor_idx, surv_last_off, &mut s, &mut wrng)
                            .await
                            .expect("degraded overlapping write");
                        *sh2.borrow_mut() = s;
                        *wr_done.borrow_mut() = true;
                    });
                }
                let ci_probe = ci_done.clone();
                let wr_probe = wr_done.clone();
                let out = exe.run_until(
                    move || ci_probe.borrow().is_some() && *wr_probe.borrow(),
                    1_000_000,
                );
                assert!(matches!(out, ferraid_sim::RunOutcome::PredicateMet));
                shadow = Rc::try_unwrap(sh_cell).unwrap().into_inner();
                assert_eq!(
                    ci_done.borrow().unwrap(),
                    0,
                    "degraded clear_idle race must not clear overlapping region"
                );
                assert!(
                    rig.data[survivor_idx].volatile_sector_count() > 0,
                    "overlapping degraded write must still be volatile after clear_idle"
                );

                for &j in &live_parity {
                    let idev = rig.intents[j].clone();
                    drive(&mut exe, async move {
                        let log = IntentLog::open(idev).await.unwrap();
                        assert!(
                            log.is_dirty(surv_last_r),
                            "degraded clear_idle race must not false-clear region {surv_last_r} on parity {j}"
                        );
                    });
                }
                {
                    let c = core1.clone();
                    let dl = g.data_lens.clone();
                    let gran = g.granule;
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        c.settle().await.unwrap();
                        testkit::verify_all(&c, &dl, &sh, gran)
                            .await
                            .expect("degraded reads match updated shadow after settle");
                    });
                }
                let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                check_parity_against_images(
                    &slices,
                    &rig.parity,
                    g.io_align,
                    g.n_parity,
                    g.granule,
                    Some(&live_parity),
                )
                .expect("live parity matches updated shadow after degraded write + settle");
                cov.degraded_post_recovery_clear_idle_race += 1;
            }
            _ => {
                // Degraded start with 1 absent tall data disk + mid-recovery
                // final-granule parity fault (fatal degrade-and-continue for
                // P >= 2; transient retry for P == 1).
                power_cut_all(&rig);
                let data_specs: Vec<DataSlotSpec> = rig
                    .data
                    .iter()
                    .enumerate()
                    .map(|(i, d)| {
                        if i == g.tall_idx {
                            DataSlotSpec::absent(g.data_lens[i], d.io_align())
                        } else {
                            DataSlotSpec::healthy(d.clone())
                        }
                    })
                    .collect();
                let parity_specs: Vec<ParitySlotSpec> = rig
                    .parity
                    .iter()
                    .zip(rig.intents.iter())
                    .map(|(p, i)| {
                        ParitySlotSpec::healthy(
                            p.clone(),
                            i.clone(),
                            IntentInitMode::OpenOrRecreate,
                        )
                    })
                    .collect();
                let core1 = {
                    let params = g.params();
                    drive(&mut exe, async move {
                        assemble_sim_core(params, data_specs, parity_specs)
                            .await
                            .expect("wt2 assemble")
                    })
                };

                if last_r > 0 {
                    let c = core1.clone();
                    drive(&mut exe, async move {
                        let r0 = c.recover_step(1).await.expect("wt2 r0");
                        assert!(!r0.progress.done);
                    });
                }

                let mut failed_p: Option<usize> = None;
                if g.n_parity >= 2 {
                    let vp = (g.p_i + g.r_i) % g.n_parity as usize;
                    push_n_noop_then_fault(
                        &rig.parity[vp],
                        OpKind::Write,
                        last_r_granules - 1,
                        FaultAction::ErrIo { transient: false },
                    );
                    failed_p = Some(vp);
                    let c = core1.clone();
                    drive(&mut exe, async move {
                        let rep = c
                            .recover()
                            .await
                            .expect("degraded recover survives parity loss");
                        assert!(rep.progress.done);
                        assert!(!rep.was_clean);
                        assert_eq!(rep.unrecoverable_granules, 0);
                    });
                    assert_eq!(
                        health_for(&core1, DiskRef::Parity(vp as u32)),
                        DiskHealth::Failed
                    );
                    assert_eq!(rig.parity[vp].fault_fires().fatal_eio, 1);
                } else {
                    push_n_noop_then_fault(
                        &rig.parity[0],
                        OpKind::Write,
                        last_r_granules - 1,
                        FaultAction::ErrIo { transient: true },
                    );
                    let c = core1.clone();
                    drive(&mut exe, async move {
                        let err = c
                            .recover_step(1)
                            .await
                            .expect_err("transient parity write must error");
                        assert!(matches!(
                            err,
                            ArrayError::Dev(DevError::Io {
                                transient: true,
                                ..
                            })
                        ));
                        let rep = c.recover().await.expect("retry recover succeeds");
                        assert!(rep.progress.done);
                        assert_eq!(rep.unrecoverable_granules, 0);
                    });
                    assert_eq!(rig.parity[0].fault_fires().transient_eio, 1);
                }

                {
                    let c = core1.clone();
                    let dl = g.data_lens.clone();
                    let gran = g.granule;
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        testkit::verify_all(&c, &dl, &sh, gran)
                            .await
                            .expect("wt2 shadow equality");
                    });
                }
                let live_parity: Vec<usize> = (0..g.n_parity as usize)
                    .filter(|&j| Some(j) != failed_p)
                    .collect();
                let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                check_parity_against_images(
                    &slices,
                    &rig.parity,
                    g.io_align,
                    g.n_parity,
                    g.granule,
                    Some(&live_parity),
                )
                .expect("live parity matches shadow after mid-recovery parity fault");
                cov.absent_mid_recover_parity_fault += 1;
                cov.absent_mid_recover_align_mask |= g.align_bit();
                cov.absent_mid_recover_ratio_mask |= g.ratio_bit();
            }
        }
    }

    /// Phase 2: Present-but-`FailedForRecovery` data disk with targeted
    /// final-granule fatal EIO fallback (`arm2 == 0`) OR transient EIO retry
    /// preserving torn frozen-byte ground truth (`arm2 == 1`).
    pub(super) fn run_failed_for_recovery_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-ffr"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_rig(case_seed, "ffr", &g).await.expect("ffr rig")
            })
        };

        if g.arm2() == 0 {
            // Fatal EIO specifically on the final partial granule of a
            // `FailedForRecovery` tall disk (optionally paired with 1 Absent
            // disk when P >= 2): earlier granules read frozen bytes; final
            // partial granule falls back to reconstruction!
            let shadow = {
                let core = rig.core.clone();
                let g = g.clone();
                drive(&mut exe, async move {
                    populate_all(&core, &g, case_seed, "ffr0-fill", false).await
                })
            };
            power_cut_all(&rig);

            let extra_absent: Option<usize> = if g.n_parity >= 2 {
                Some((g.tall_idx + 2) % g.data_lens.len())
            } else {
                None
            };
            let data_specs: Vec<DataSlotSpec> = rig
                .data
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    if i == g.tall_idx {
                        DataSlotSpec::failed_for_recovery(d.clone())
                    } else if Some(i) == extra_absent {
                        DataSlotSpec::absent(g.data_lens[i], d.io_align())
                    } else {
                        DataSlotSpec::healthy(d.clone())
                    }
                })
                .collect();
            let parity_specs: Vec<ParitySlotSpec> = rig
                .parity
                .iter()
                .zip(rig.intents.iter())
                .map(|(p, i)| {
                    ParitySlotSpec::healthy(p.clone(), i.clone(), IntentInitMode::OpenOrRecreate)
                })
                .collect();

            let core1 = {
                let params = g.params();
                drive(&mut exe, async move {
                    assemble_sim_core(params, data_specs, parity_specs)
                        .await
                        .expect("ffr0 assemble")
                })
            };
            let failed_before = core1.stats().disks_failed;

            // Every dirty granule 0..(total-1) reads `data[tall_idx]`; arm
            // fatal read EIO on the EXACT final partial granule.
            let total = g.total_granules();
            push_n_noop_then_fault(
                &rig.data[g.tall_idx],
                OpKind::Read,
                total - 1,
                FaultAction::ErrIo { transient: false },
            );
            {
                let c = core1.clone();
                let dl = g.data_lens.clone();
                let gran = g.granule;
                let sh = shadow.clone();
                drive(&mut exe, async move {
                    let rep = c.recover().await.expect(
                        "FailedForRecovery must fall back to reconstruction on final fatal EIO",
                    );
                    assert!(rep.progress.done);
                    assert!(!rep.was_clean);
                    assert_eq!(rep.unrecoverable_granules, 0);
                    testkit::verify_all(&c, &dl, &sh, gran)
                        .await
                        .expect("ffr0 shadow equality");
                });
            }
            assert_eq!(rig.data[g.tall_idx].fault_fires().fatal_eio, 1);
            assert_eq!(
                core1.stats().disks_failed,
                failed_before,
                "FailedForRecovery -> Failed must not double-count disks_failed"
            );
            assert!(core1.stats().reconstructed_granules > 0);
            let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
            check_parity_against_images(
                &slices,
                &rig.parity,
                g.io_align,
                g.n_parity,
                g.granule,
                None,
            )
            .expect("ffr0 parity consistent with shadow");
            cov.failed_for_recovery_final_fatal_fallback += 1;
            cov.ffr_fatal_align_mask |= g.align_bit();
        } else {
            // Transient EIO on the final partial granule of a
            // `FailedForRecovery` disk that holds a REAL torn write (newer
            // frozen data, stale parity): transient error must propagate & keep
            // dirty bits; retry reads frozen bytes and heals parity to match!
            let last_off = (g.data_lens[g.tall_idx].div_ceil(g.granule) - 1) * g.granule;
            let shadow = {
                let core = rig.core.clone();
                let g = g.clone();
                let d_tall = rig.data[g.tall_idx].clone();
                drive(&mut exe, async move {
                    let mut s = populate_all(&core, &g, case_seed, "ffr1-fill", true).await;
                    let mut wrng = substream(case_seed, "ffr1-tear");
                    write_clamped(&core, &g, g.tall_idx, last_off, &mut s, &mut wrng)
                        .await
                        .expect("ffr1 tear final granule");
                    d_tall.flush().await.unwrap();
                    s
                })
            };
            for p in &rig.parity {
                p.power_cut_deterministic(|_| false);
            }
            power_cut_all(&rig);
            assert!(
                check_parity(
                    &rig.data,
                    &rig.parity,
                    &g.data_lens,
                    g.n_parity,
                    g.granule,
                    None
                )
                .is_err(),
                "precondition: torn frozen bytes must diverge from stale parity"
            );

            let data_specs: Vec<DataSlotSpec> = rig
                .data
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    if i == g.tall_idx {
                        DataSlotSpec::failed_for_recovery(d.clone())
                    } else {
                        DataSlotSpec::healthy(d.clone())
                    }
                })
                .collect();
            let parity_specs: Vec<ParitySlotSpec> = rig
                .parity
                .iter()
                .zip(rig.intents.iter())
                .map(|(p, i)| {
                    ParitySlotSpec::healthy(p.clone(), i.clone(), IntentInitMode::OpenOrRecreate)
                })
                .collect();

            let core1 = {
                let params = g.params();
                drive(&mut exe, async move {
                    assemble_sim_core(params, data_specs, parity_specs)
                        .await
                        .expect("ffr1 assemble")
                })
            };

            let last_r = g.last_region();
            let last_r_granules = g.last_region_granules();
            push_n_noop_then_fault(
                &rig.data[g.tall_idx],
                OpKind::Read,
                last_r_granules - 1,
                FaultAction::ErrIo { transient: true },
            );
            {
                let c = core1.clone();
                let intents = rig.intents.clone();
                let dl = g.data_lens.clone();
                let gran = g.granule;
                let sh = shadow.clone();
                drive(&mut exe, async move {
                    let err = c
                        .recover_step(1)
                        .await
                        .expect_err("transient FailedForRecovery read must error");
                    assert!(matches!(
                        err,
                        ArrayError::Dev(DevError::Io {
                            transient: true,
                            ..
                        })
                    ));
                    for idev in &intents {
                        let log = IntentLog::open(idev.clone()).await.unwrap();
                        assert!(log.is_dirty(last_r));
                        assert!(!log.was_clean_shutdown());
                    }
                    let rep = c.recover().await.expect("ffr1 retry recover");
                    assert!(rep.progress.done);
                    assert!(!rep.was_clean);
                    assert_eq!(rep.unrecoverable_granules, 0);
                    for idev in &intents {
                        let log = IntentLog::open(idev.clone()).await.unwrap();
                        assert!(log.dirty_regions().is_empty());
                        assert!(log.was_clean_shutdown());
                    }
                    // Recovery released the FailedForRecovery handle; reading
                    // `tall_idx` now reconstructs from freshly healed parity
                    // and MUST return the post-tear frozen bytes!
                    testkit::verify_all(&c, &dl, &sh, gran)
                        .await
                        .expect("reconstructed read must match torn frozen bytes");
                });
            }
            assert_eq!(rig.data[g.tall_idx].fault_fires().transient_eio, 1);
            check_parity(
                &rig.data,
                &rig.parity,
                &g.data_lens,
                g.n_parity,
                g.granule,
                None,
            )
            .expect("ffr1 durable parity must match frozen data");
            cov.failed_for_recovery_final_transient_frozen_truth += 1;
            cov.ffr_transient_align_mask |= g.align_bit();
        }
    }

    /// Phase 3: Beyond-tolerance ragged `P + 1` absent start — `P` short absent
    /// disks stay inside region 0 while `1` tall absent disk (`tall_idx`) and
    /// `1` healthy survivor extend into `last_r` (partial final granule).
    /// Proves:
    /// - region 0 is unrecoverable, stays dirty across `clear_idle` & `settle`,
    ///   and degraded read at offset 0 fails cleanly with `DevError::Dead`;
    /// - `last_r` (where short absent disks zero-extend so only `1 <= P` disk
    ///   is missing!) IS recovered & cleared, and degraded read of `tall_idx`'s
    ///   final partial granule reconstructs exact shadow bytes!
    pub(super) fn run_beyond_tolerance_ragged_phase(
        case_seed: u64,
        g: &CaseGeom,
        cov: &mut Coverage,
    ) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-btr"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_rig(case_seed, "btr", &g).await.expect("btr rig")
            })
        };
        let shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                populate_all(&core, &g, case_seed, "btr-fill", false).await
            })
        };
        power_cut_all(&rig);

        let n_data = g.data_lens.len();
        let survivor_idx = (g.tall_idx + 1) % n_data;
        let absent_data: Vec<usize> = (0..n_data).filter(|&i| i != survivor_idx).collect();
        assert_eq!(absent_data.len(), (g.n_parity as usize) + 1);
        assert!(absent_data.contains(&g.tall_idx));

        let data_specs: Vec<DataSlotSpec> = rig
            .data
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if absent_data.contains(&i) {
                    DataSlotSpec::absent(g.data_lens[i], d.io_align())
                } else {
                    DataSlotSpec::healthy(d.clone())
                }
            })
            .collect();
        let parity_specs: Vec<ParitySlotSpec> = rig
            .parity
            .iter()
            .zip(rig.intents.iter())
            .map(|(p, i)| {
                ParitySlotSpec::healthy(p.clone(), i.clone(), IntentInitMode::OpenOrRecreate)
            })
            .collect();

        let core1 = {
            let params = g.params();
            drive(&mut exe, async move {
                assemble_sim_core(params, data_specs, parity_specs)
                    .await
                    .expect("btr assemble")
            })
        };

        let last_r = g.last_region();
        assert_eq!(last_r, 1);
        let tall_last_off = (g.data_lens[g.tall_idx].div_ceil(g.granule) - 1) * g.granule;
        let tall_last_len = align_down(
            (g.data_lens[g.tall_idx] - tall_last_off).min(g.granule),
            g.io_align as u64,
        ) as usize;

        {
            let c = core1.clone();
            let g = g.clone();
            let intents = rig.intents.clone();
            let sh_tall_tail = shadow[g.tall_idx]
                [tall_last_off as usize..tall_last_off as usize + tall_last_len]
                .to_vec();
            let sh_surv = shadow[survivor_idx].clone();
            drive(&mut exe, async move {
                let rep = c
                    .recover()
                    .await
                    .expect("beyond-tolerance recover must not wedge");
                assert!(rep.progress.done);
                assert!(!rep.was_clean);
                assert!(rep.unrecoverable_granules > 0);
                assert!(rep.granules_rewritten >= g.last_region_granules());

                for (j, idev) in intents.iter().enumerate() {
                    let log = IntentLog::open(idev.clone()).await.unwrap();
                    assert!(log.is_dirty(0), "parity {j}: region 0 must stay dirty");
                    assert!(
                        !log.is_dirty(last_r),
                        "parity {j}: final region {last_r} (only 1 tall absent) must clear"
                    );
                    assert!(!log.was_clean_shutdown());
                }

                // Zero false clears under clear_idle + settle.
                assert_eq!(c.clear_idle(100_000, 0).await.unwrap(), 0);
                c.settle().await.unwrap();
                for (j, idev) in intents.iter().enumerate() {
                    let log = IntentLog::open(idev.clone()).await.unwrap();
                    assert!(
                        log.is_dirty(0),
                        "parity {j}: settle must preserve pinned region 0"
                    );
                    assert!(!log.was_clean_shutdown());
                }

                // Unrecoverable granule on absent disk fails cleanly with Dead.
                let mut dead_buf = AlignedBuf::new(g.io_align as usize);
                let err = c
                    .read(g.tall_idx, 0, &mut dead_buf)
                    .await
                    .expect_err("unrecoverable region 0 read must fail cleanly");
                assert!(matches!(err, ArrayError::Dev(DevError::Dead)));

                // Tall absent disk's final partial granule (where P short absent
                // disks zero-extend!) reconstructs exact shadow bytes!
                let mut tail_buf = AlignedBuf::new(tall_last_len);
                c.read(g.tall_idx, tall_last_off, &mut tail_buf)
                    .await
                    .expect("tall absent disk final partial granule must reconstruct");
                assert_eq!(tail_buf.as_slice(), &sh_tall_tail[..]);

                // Healthy survivor serves every byte (including partial tail).
                let vlen = g.data_lens[survivor_idx];
                let mut off = 0u64;
                while off < vlen {
                    let len = align_down((vlen - off).min(g.granule), g.io_align as u64) as usize;
                    let mut buf = AlignedBuf::new(len);
                    c.read(survivor_idx, off, &mut buf)
                        .await
                        .expect("healthy survivor read");
                    assert_eq!(buf.as_slice(), &sh_surv[off as usize..off as usize + len]);
                    off += len as u64;
                }
            });
        }
        cov.beyond_tolerance_ragged_partial_tail_reconstructed += 1;
        cov.beyond_tol_ragged_align_mask |= g.align_bit();
        cov.beyond_tol_ragged_ratio_mask |= g.ratio_bit();
    }
}

/// Parameterized degraded-start matrix covering all combinations of
/// `P ∈ {1, 2, 3}`, `region/granule ∈ {1, 4, 16}`, and
/// `io_align ∈ {512 (non-4K partial final granules), 4096 (4Kn partial final granules)}`,
/// across within-tolerance `Absent` data/parity, `FailedForRecovery` targeted
/// final-granule fatal/transient faults, beyond-tolerance ragged zero-extended
/// partial tails, and post-recovery degraded `clear_idle` races.
#[test]
fn degraded_start_parameterized_fuzz() {
    let seed = sim_test_seed("degraded_start_parameterized_fuzz");
    let mut cov = degraded_param_fuzz::Coverage::default();

    let mut case_idx = 0usize;
    for (p_i, &n_parity) in [1u32, 2, 3].iter().enumerate() {
        for (r_i, &ratio) in [1u64, 4, 16].iter().enumerate() {
            for (a_i, &io_align) in [512u32, 4096].iter().enumerate() {
                let case_seed = seed.derived(case_idx as u64);
                let mut grng = substream(case_seed, "geom");
                let g = degraded_param_fuzz::make_geom(case_idx, p_i, r_i, a_i, &mut grng);

                cov.cases += 1;
                match n_parity {
                    1 => cov.p1 += 1,
                    2 => cov.p2 += 1,
                    _ => cov.p3 += 1,
                }
                match ratio {
                    1 => cov.ratio1 += 1,
                    4 => cov.ratio4 += 1,
                    _ => cov.ratio16 += 1,
                }
                if io_align == 512 {
                    cov.align512_non4k_tail += 1;
                } else {
                    cov.align4096_partial_tail += 1;
                }

                degraded_param_fuzz::run_within_tolerance_phase(case_seed, &g, &mut cov);
                if ratio < 16 {
                    degraded_param_fuzz::run_failed_for_recovery_phase(case_seed, &g, &mut cov);
                    degraded_param_fuzz::run_beyond_tolerance_ragged_phase(case_seed, &g, &mut cov);
                } else if matches!((n_parity, io_align), (1, 512) | (2, 4096) | (3, 512)) {
                    degraded_param_fuzz::run_failed_for_recovery_phase(case_seed, &g, &mut cov);
                } else {
                    degraded_param_fuzz::run_beyond_tolerance_ragged_phase(case_seed, &g, &mut cov);
                }

                case_idx += 1;
            }
        }
    }

    assert_eq!(cov.cases, 18);
    assert_eq!(cov.p1, 6);
    assert_eq!(cov.p2, 6);
    assert_eq!(cov.p3, 6);
    assert_eq!(cov.ratio1, 6);
    assert_eq!(cov.ratio4, 6);
    assert_eq!(cov.ratio16, 6);
    assert_eq!(cov.align512_non4k_tail, 9);
    assert_eq!(cov.align4096_partial_tail, 9);
    assert_eq!(cov.absent_corrupt_placeholder_reconstructed, 6);
    assert_eq!(cov.absent_zero_handle_and_mixed_parity, 6);
    assert_eq!(cov.absent_mid_recover_parity_fault, 6);
    assert!(cov.failed_for_recovery_final_fatal_fallback > 0);
    assert!(cov.failed_for_recovery_final_transient_frozen_truth > 0);
    assert_eq!(cov.beyond_tolerance_ragged_partial_tail_reconstructed, 15);
    assert_eq!(cov.degraded_post_recovery_clear_idle_race, 6);
    assert_eq!(cov.absent_corrupt_align_mask, 0b11);
    assert_eq!(cov.absent_corrupt_ratio_mask, 0b111);
    assert_eq!(cov.absent_zero_handle_align_mask, 0b11);
    assert_eq!(cov.absent_zero_handle_ratio_mask, 0b111);
    assert_eq!(cov.absent_mid_recover_align_mask, 0b11);
    assert_eq!(cov.absent_mid_recover_ratio_mask, 0b111);
    assert_eq!(cov.ffr_fatal_align_mask, 0b11);
    assert_eq!(cov.ffr_transient_align_mask, 0b11);
    assert_eq!(cov.beyond_tol_ragged_align_mask, 0b11);
    assert_eq!(cov.beyond_tol_ragged_ratio_mask, 0b111);
    eprintln!("[degraded_start_parameterized_fuzz] coverage: {cov:?}");
}
