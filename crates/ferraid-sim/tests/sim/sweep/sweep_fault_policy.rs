//! Fault policy of the three background sweeps (rebuild, recovery, scrub):
//! a fatal device error must mark the offending disk Failed at the
//! `ManagedDisk` level (not just at guest-path call sites), and each sweep
//! applies its documented policy on top:
//!
//! - rebuild: a fatal write on the SPARE fails the spare, the step errors,
//!   the dead rebuild state is dropped, and a fresh `replace_data_disk` with a
//!   new spare succeeds and completes.
//! - recovery: a fatal error on one PARITY disk degrades and continues —
//!   the disk ends Failed, recovery COMPLETES on the survivors, and the
//!   surviving parity remains codeword-consistent (one flaky parity disk
//!   must never wedge array start).
//! - scrub: a fatal error fails the disk and aborts the scrub with an
//!   error; the healthy-array gate then refuses further steps.
//!
//! Faults are injected with `SimDev`'s `push_fault`/`set_fault_all`
//! (`ErrIo { transient: false }` == a fatal media error).

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, DevError};
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const STEP: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
const UUID: [u8; 16] = [7u8; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

fn chunk_count(len: u64) -> u64 {
    len.div_ceil(STEP)
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> SimRig {
    SimRig::build(master, data_lens, n_parity, params())
        .await
        .expect("rig built")
}

fn payload(master: u64, tag: u64, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("pay-{tag}"));
    (0..len).map(|_| rng.random()).collect()
}

/// Write `lanes` deterministic lanes across the vdevs, updating `shadow`.
async fn seed_writes(
    core: &ArrayCore<SimDev>,
    master: u64,
    data_lens: &[u64],
    shadow: &mut [Vec<u8>],
    lanes: u64,
) {
    let mut rng = substream(master, "seed-writes");
    for k in 0..lanes {
        let v = rng.random_range(0..data_lens.len());
        let gc = chunk_count(data_lens[v]);
        let g = rng.random_range(0..gc);
        let off = g * STEP;
        let max = (data_lens[v] - off).min(LANE);
        let mut buf = AlignedBuf::new(max as usize);
        let pay = payload(master, k, max as usize);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(v, off, &buf).await.expect("seed write");
        shadow[v][off as usize..(off + max) as usize].copy_from_slice(&pay);
    }
}

/// Read every vdev fully through the core and compare with the shadow.
async fn verify_all(core: &ArrayCore<SimDev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    testkit::verify_all(core, data_lens, shadow)
        .await
        .expect("read-back matches shadow");
}

/// Parity codeword audit against durable snapshots, restricted to the parity
/// members in `check_parity` (survivor-only audits pass their live indices).
fn audit_survivors(rig: &SimRig, data_lens: &[u64], n_parity: u32, check_parity: &[usize]) {
    testkit::check_parity(
        &rig.data,
        &rig.parity,
        data_lens,
        n_parity,
        Some(check_parity),
    )
    .expect("parity codeword consistency");
}

fn lens_3() -> Vec<u64> {
    vec![256 * 1024, 256 * 1024, 248 * 1024]
}

/// A fatal write error on the spare mid-rebuild fails the SPARE (not just
/// the request), the step surfaces the error, the dead rebuild state is
/// dropped, and a second `replace_data_disk` with a fresh spare succeeds and the
/// rebuild then completes with correct contents.
#[test]
fn rebuild_spare_fatal_fails_spare_and_fresh_replace_succeeds() {
    let _seed = sim_test_seed("rebuild_spare_fatal_fails_spare_and_fresh_replace_succeeds");
    let master = _seed.get();
    let lens = lens_3();
    let target = DiskRef::Data(1);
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

    // Kill + administratively fail the target, swap in spare 1.
    rig.data[1].kill();
    rig.core.fail_disk(target);
    let spare1 = SimDev::new(lens[1], substream(master, "spare1"));
    rig.core
        .replace_data_disk(1, spare1.clone())
        .expect("first replace");

    // The spare's very first rebuild write dies with a fatal media error.
    spare1.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.data_rebuild_step(4 * STEP).await;
            assert!(
                matches!(
                    err,
                    Err(ArrayError::Dev(DevError::Io {
                        transient: false,
                        ..
                    }))
                ),
                "rebuild step must surface the fatal error: {err:?}"
            );
        });
    }
    // The spare marked itself Failed (re-enabling replace)...
    let health = rig.core.health();
    let (_, h) = health.iter().find(|(d, _)| *d == target).unwrap();
    assert_eq!(*h, DiskHealth::Failed, "spare must end Failed");
    // ...and the dead rebuild state is gone.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.data_rebuild_step(STEP).await;
            assert!(
                matches!(err, Err(ArrayError::Geometry("no rebuild in progress"))),
                "stale rebuild state must be dropped: {err:?}"
            );
        });
    }

    // A second replace with a fresh spare starts cleanly and completes.
    let spare2 = SimDev::new(lens[1], substream(master, "spare2"));
    rig.core
        .replace_data_disk(1, spare2.clone())
        .expect("second replace with a fresh spare must succeed");
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let p = core
                    .data_rebuild_step(4 * STEP)
                    .await
                    .expect("rebuild step");
                if p.progress.done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
    }
    assert!(
        rig.core
            .health()
            .iter()
            .all(|(_, h)| *h == DiskHealth::Healthy)
    );
    // Two genuine failure events: the original disk and spare 1.
    assert_eq!(rig.core.stats().disks_failed, 2, "no double-counting");

    // Contents and parity are fully restored on spare 2.
    let rig = SimRig {
        core: rig.core.clone(),
        data: {
            let mut d = rig.data.clone();
            d[1] = spare2.clone();
            d
        },
        parity: rig.parity.clone(),
        intents: rig.intents.clone(),
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
    audit_survivors(&rig, &lens, 2, &[0, 1]);
}

/// A fatal error on ONE parity disk mid-recovery degrades and continues:
/// the disk ends Failed, recovery completes on the remaining members, the
/// dirty bits clear, and the surviving parity disk stays codeword-consistent.
#[test]
fn recovery_survives_parity_disk_failure() {
    let _seed = sim_test_seed("recovery_survives_parity_disk_failure");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Seed writes and flush them durable WITHOUT settling: the touched
    // regions stay dirty, exactly the post-crash recovery work list.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 30).await;
            for v in 0..l.len() {
                core.flush(v).await.unwrap();
            }
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    assert!(
        !rig.core.dirty_region_union().is_empty(),
        "test needs dirty regions for recovery to chew on"
    );

    // Every write to parity 0 now dies fatally. If recovery failed to skip
    // the disk after the first fatal error, the sticky fault would error
    // every later chunk too — completing at all proves the skip.
    rig.parity[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let report = core.recover().await.expect(
                "recovery must degrade-and-continue past a fatal parity-disk error, not abort",
            );
            assert!(!report.was_clean);
            assert!(report.progress.cursor > 0);
        });
    }

    // The flaky disk ended Failed; everything else stayed healthy.
    for (d, h) in rig.core.health() {
        let expect = if d == DiskRef::Parity(0) {
            DiskHealth::Failed
        } else {
            DiskHealth::Healthy
        };
        assert_eq!(h, expect, "unexpected health for {d:?}");
    }
    assert_eq!(
        rig.core.stats().disks_failed,
        1,
        "exactly one failure event"
    );
    // The IO error itself is counted, distinct from the health edge.
    assert!(
        rig.core.stats().write_errors >= 1,
        "fatal parity write must bump the write-error counter: {:?}",
        rig.core.stats()
    );
    // Recovery completed: the surviving log's bits are clear.
    assert!(
        rig.core.dirty_region_union().is_empty(),
        "survivor logs must be settled after recovery"
    );

    // Survivor parity audit: parity 1 must be codeword-consistent with the
    // (durable) data everywhere; parity 0 is dead and exempt.
    audit_survivors(&rig, &lens, 2, &[1]);

    // And the array still serves correct reads afterwards.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
}

/// A fatal read error mid-scrub fails the disk (self-marked) and aborts the
/// scrub with an error; the healthy-array gate then refuses further steps.
#[test]
fn scrub_fatal_error_fails_disk_and_aborts() {
    let _seed = sim_test_seed("scrub_fatal_error_fails_disk_and_aborts");
    let master = _seed.get();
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

    // The first scrub read on data disk 0 dies with a fatal media error.
    rig.data[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.scrub_step(8 * STEP).await;
            assert!(
                matches!(
                    err,
                    Err(ArrayError::Dev(DevError::Io {
                        transient: false,
                        ..
                    }))
                ),
                "scrub must abort on a fatal error: {err:?}"
            );
        });
    }
    let health = rig.core.health();
    let (_, h) = health.iter().find(|(d, _)| *d == DiskRef::Data(0)).unwrap();
    assert_eq!(*h, DiskHealth::Failed, "disk must end Failed");
    assert_eq!(rig.core.stats().disks_failed, 1);
    // The IO error itself is counted, distinct from the health edge.
    assert!(
        rig.core.stats().read_errors >= 1,
        "fatal read must bump the read-error counter: {:?}",
        rig.core.stats()
    );

    // Degraded now: the healthy-array gate refuses further scrub steps.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.scrub_step(STEP).await;
            assert!(
                matches!(err, Err(ArrayError::Geometry(_))),
                "degraded array must refuse scrub: {err:?}"
            );
        });
    }
}

mod sweep_param_fuzz {
    use std::cell::RefCell;
    use std::rc::Rc;

    use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
    use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::intent::IntentLog;
    use ferraid_core::layout::{align_down, align_up};
    use ferraid_sim::testkit::{
        self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
        drive, health_for, intent_dev_len, parity_dev_len, pcover, power_cut_all,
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
        pub(super) step_unit: u64,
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

        pub(super) fn arm2(&self) -> usize {
            (self.p_i + self.r_i) % 2
        }

        pub(super) fn arm2_alt(&self) -> usize {
            (self.r_i + self.a_i) % 2
        }

        pub(super) fn arm3(&self) -> usize {
            (self.p_i + self.r_i + self.a_i) % 3
        }

        pub(super) fn params(&self) -> RigParams {
            RigParams::new(self.region, self.uuid)
        }

        pub(super) fn parity_cover(&self) -> u64 {
            let max_len = self.data_lens.iter().copied().max().unwrap_or(0);
            align_up(max_len, self.io_align as u64)
        }

        pub(super) fn last_chunk_offset(&self) -> u64 {
            ((self.parity_cover() - 1) / self.step_unit) * self.step_unit
        }

        pub(super) fn last_region(&self) -> u64 {
            (self.parity_cover() - 1) / self.region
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
        pub(super) rebuild_data_final_transient: usize,
        pub(super) rebuild_data_final_fatal_write: usize,
        pub(super) rebuild_data_final_fatal_flush: usize,
        pub(super) rebuild_parity_final_transient: usize,
        pub(super) rebuild_parity_final_fatal: usize,
        pub(super) rebuild_parity_clear_idle_blocked: usize,
        pub(super) rebuild_survivor_fatal_degrades: usize,
        pub(super) recover_final_transient: usize,
        pub(super) recover_final_fatal_parity_degrades: usize,
        pub(super) recover_final_fatal_data_aborts: usize,
        pub(super) verify_final_transient: usize,
        pub(super) verify_final_fatal: usize,
        pub(super) verify_readonly_preserved: usize,
        pub(super) scrub_final_transient: usize,
        pub(super) scrub_final_fatal: usize,
        pub(super) clear_idle_concurrent_race: usize,
        pub(super) write_transient_rollback_unsettled: usize,
        // Per-alignment round-robin cursors for 3-way fault sub-arms.
        rebuild_data_sub_rr: [usize; 2],
        rebuild_parity_sub_rr: [usize; 2],
        scrub_fatal_sub_rr: [usize; 2],
        // 2-bit io_align coverage masks (0b01 = 512B, 0b10 = 4096B, 0b11 = both).
        pub(super) rebuild_data_align_mask: u8,
        pub(super) rebuild_data_fatal_write_align_mask: u8,
        pub(super) rebuild_data_fatal_flush_align_mask: u8,
        pub(super) rebuild_parity_align_mask: u8,
        pub(super) rebuild_survivor_fatal_align_mask: u8,
        pub(super) recover_fatal_parity_align_mask: u8,
        pub(super) recover_fatal_data_align_mask: u8,
        pub(super) verify_fatal_align_mask: u8,
        pub(super) scrub_fatal_align_mask: u8,
        pub(super) clear_idle_race_align_mask: u8,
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
        let step_unit: u64 = if io_align == 512 { 4096 } else { 8192 };
        let region = step_unit * ratio;
        let n_data = (n_parity as usize) + 1;
        let tall_idx = rng.random_range(0..n_data);

        // Tallest disk always spans 2 regions (region 0 + partial final tail
        // in region 1): non-4K 512B when io_align == 512; 4K-aligned < step_unit
        // when io_align == 4096.
        let tall_tail: u64 = if io_align == 512 {
            // Non-4K 512B partial tail in {512, 1536, 2560, 3584}.
            const ODD_512: &[u64] = &[512, 1536, 2560, 3584];
            ODD_512[rng.random_range(0..ODD_512.len())]
        } else {
            4096
        };
        let extra_g: u64 = if ratio == 4 { 1 } else { 0 };
        let tall_len = region + extra_g * step_unit + tall_tail;
        assert_ne!(tall_len % step_unit, 0);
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
            } else {
                // Ragged shorter disks (multiple of io_align, strictly < tall_len).
                let full_g = if ratio == 1 {
                    1
                } else {
                    rng.random_range(1..=ratio.min(3))
                };
                let short_tail = if rng.random_bool(0.5) {
                    if io_align == 512 {
                        const SHORT_512: &[u64] = &[512, 1536, 2560];
                        SHORT_512[rng.random_range(0..SHORT_512.len())]
                    } else {
                        4096
                    }
                } else {
                    0
                };
                let len = (full_g * step_unit + short_tail).min(tall_len - io_align as u64);
                let aligned = align_down(len.max(io_align as u64), io_align as u64);
                data_lens.push(aligned);
            }
        }

        let mut uuid = [0x51u8; 16];
        uuid[0] = (case_idx as u8).wrapping_add(1);
        uuid[1] = n_parity as u8;
        uuid[2] = ratio as u8;
        uuid[3] = (io_align / 512) as u8;

        CaseGeom {
            p_i,
            r_i,
            a_i,
            n_parity,
            step_unit,
            region,
            io_align,
            data_lens,
            tall_idx,
            uuid,
        }
    }

    pub(super) fn make_dev(len: u64, io_align: u32, rng: ChaCha8Rng) -> SimDev {
        if io_align == 512 {
            SimDev::new(len, rng)
        } else {
            SimDev::with_atomic_unit(len, io_align, rng)
        }
    }

    pub(super) async fn build_aligned_rig(
        case_seed: u64,
        tag: &str,
        g: &CaseGeom,
    ) -> Result<SimRig, String> {
        let pc = pcover(&g.data_lens, u64::from(g.io_align));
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

    pub(super) async fn reopen_aligned_rig(
        g: &CaseGeom,
        data: Vec<SimDev>,
        parity: Vec<SimDev>,
        intents: Vec<SimDev>,
    ) -> Result<SimRig, String> {
        let data_specs: Vec<DataSlotSpec> =
            data.iter().cloned().map(DataSlotSpec::healthy).collect();
        let parity_specs: Vec<ParitySlotSpec> = parity
            .iter()
            .cloned()
            .zip(intents.iter().cloned())
            .map(|(p, i)| ParitySlotSpec::healthy(p, i, IntentInitMode::OpenOrRecreate))
            .collect();
        let core = assemble_sim_core(g.params(), data_specs, parity_specs).await?;
        Ok(SimRig {
            core,
            data,
            parity,
            intents,
        })
    }

    pub(super) fn fill_bytes(rng: &mut ChaCha8Rng, len: usize) -> Vec<u8> {
        (0..len).map(|_| rng.random()).collect()
    }

    /// Populate chunks (all chunks when `gc <= 6`, or start/middle/boundary/
    /// final partial tail when `gc > 6`, clamping every write to
    /// `align_down((disk_len - off).min(step_unit), io_align)`) and settle.
    pub(super) async fn populate_and_settle(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        seed: u64,
        tag: &str,
    ) -> Vec<Vec<u8>> {
        let mut rng = substream(seed, tag);
        let mut shadow: Vec<Vec<u8>> = g.data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for (v, &vlen) in g.data_lens.iter().enumerate() {
            let gc = vlen.div_ceil(g.step_unit);
            let indices: Vec<u64> = if gc <= 6 {
                (0..gc).collect()
            } else {
                vec![0, 1, gc / 2, gc - 2, gc - 1]
            };
            for gidx in indices {
                let off = gidx * g.step_unit;
                let len = align_down((vlen - off).min(g.step_unit), g.io_align as u64) as usize;
                if len == 0 {
                    continue;
                }
                let pay = fill_bytes(&mut rng, len);
                let mut buf = AlignedBuf::new(len);
                buf.as_mut_slice().copy_from_slice(&pay);
                core.write(v, off, &buf).await.expect("populate write");
                shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
            }
        }
        core.settle().await.expect("populate settle");
        shadow
    }

    /// Write to the exact final partial tail of `vdev`, updating `shadow`.
    pub(super) async fn write_final_tail(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        vdev: usize,
        shadow: &mut [Vec<u8>],
        rng: &mut ChaCha8Rng,
    ) -> Result<(), ArrayError> {
        let vlen = g.data_lens[vdev];
        let last_g = vlen.div_ceil(g.step_unit) - 1;
        let off = last_g * g.step_unit;
        let len = align_down((vlen - off).min(g.step_unit), g.io_align as u64) as usize;
        assert!(len > 0);
        let pay = fill_bytes(rng, len);
        let mut buf = AlignedBuf::new(len);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(vdev, off, &buf).await?;
        shadow[vdev][off as usize..off as usize + len].copy_from_slice(&pay);
        Ok(())
    }

    fn push_n_noop_then_fault(dev: &SimDev, kind: OpKind, skip: u64, fault: FaultAction) {
        for _ in 0..skip {
            dev.push_fault(kind, FaultAction::DelaySteps(0));
        }
        dev.push_fault(kind, fault);
    }

    fn is_transient_err(err: &ArrayError) -> bool {
        matches!(
            err,
            ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            })
        )
    }

    /// Sub-phase A: Rebuild final-tail transient + fatal write/flush policy
    /// (both data and parity targets), parity `clear_idle` protection while
    /// rebuilding, and multi-parity survivor fatal degrade during rebuild.
    pub(super) fn run_rebuild_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-reb"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_aligned_rig(case_seed, "reb", &g)
                    .await
                    .expect("reb rig")
            })
        };
        let shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                populate_and_settle(&core, &g, case_seed, "reb-fill").await
            })
        };
        testkit::check_parity(&rig.data, &rig.parity, &g.data_lens, g.n_parity, None)
            .expect("reb baseline parity");

        let is_parity_target = g.arm2() == 1;
        let pc = pcover(&g.data_lens, u64::from(g.io_align));
        let plen = parity_dev_len(pc, g.region);
        let ilen = intent_dev_len(pc, g.region);

        let target = if is_parity_target {
            let p_idx = g.arm3() % g.n_parity as usize;
            rig.parity[p_idx].kill();
            rig.core.fail_disk(DiskRef::Parity(p_idx as u32));
            DiskRef::Parity(p_idx as u32)
        } else {
            rig.data[g.tall_idx].kill();
            rig.core.fail_disk(DiskRef::Data(g.tall_idx as u32));
            DiskRef::Data(g.tall_idx as u32)
        };

        let spare1_len = match target {
            DiskRef::Data(i) => g.data_lens[i as usize],
            DiskRef::Parity(_) => plen,
        };
        let spare1 = make_dev(spare1_len, g.io_align, substream(case_seed, "reb-spare1"));
        let spare1_intent_dev = if is_parity_target {
            let idev = SimDev::new(ilen, substream(case_seed, "reb-spare1-i"));
            let g_c = g.clone();
            let idev_c = idev.clone();
            let log = drive(&mut exe, async move {
                testkit::create_intent(&idev_c, g_c.region, pc, g_c.uuid, true)
                    .await
                    .expect("spare1 all-dirty intent")
            });
            rig.core
                .replace_parity_disk(
                    match target {
                        DiskRef::Parity(j) => j as usize,
                        _ => unreachable!(),
                    },
                    spare1.clone(),
                    log,
                )
                .expect("replace1 parity");
            Some(idev)
        } else {
            rig.core
                .replace_data_disk(
                    match target {
                        DiskRef::Data(i) => i as usize,
                        _ => unreachable!(),
                    },
                    spare1.clone(),
                )
                .expect("replace1 data");
            None
        };

        let prefix = g.last_chunk_offset();
        assert!(prefix > 0);
        // Advance right up to the final partial tail.
        {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let (done, cursor) = if is_parity_target {
                    let rep = core
                        .parity_sync_step(prefix)
                        .await
                        .expect("prefix parity sync");
                    (rep.progress.done, rep.progress.cursor)
                } else {
                    let rep = core
                        .data_rebuild_step(prefix)
                        .await
                        .expect("prefix rebuild");
                    (rep.progress.done, rep.progress.cursor)
                };
                assert!(!done);
                assert_eq!(cursor, prefix);
            });
        }

        // For parity rebuilds, verify `clear_idle` + `settle` NEVER clear the
        // rebuilding parity member's all-dirty intent log.
        if let Some(idev) = &spare1_intent_dev {
            let core = rig.core.clone();
            let idev_c = idev.clone();
            let rc = g.parity_cover().div_ceil(g.region);
            drive(&mut exe, async move {
                let _ = core.clear_idle(100_000, 0).await.expect("clear_idle");
                core.settle().await.expect("settle while parity rebuilding");
                let log = IntentLog::open(idev_c).await.expect("open spare1 intent");
                for r in 0..rc {
                    assert!(
                        log.is_dirty(r),
                        "rebuilding parity region {r} must stay dirty across clear_idle/settle"
                    );
                }
                assert!(!log.was_clean_shutdown());
            });
            cov.rebuild_parity_clear_idle_blocked += 1;
        }

        // 1) Transient error on the final partial tail (Write or Flush):
        //    data stays Rebuilding / parity stays Syncing and report() stays active.
        let failed_before = rig.core.stats().disks_failed;
        let transient_before = rig.core.stats().transient_errors;
        let sub_arm = if is_parity_target {
            let k = cov.rebuild_parity_sub_rr[g.a_i] % 3;
            cov.rebuild_parity_sub_rr[g.a_i] += 1;
            k
        } else {
            let k = cov.rebuild_data_sub_rr[g.a_i] % 3;
            cov.rebuild_data_sub_rr[g.a_i] += 1;
            k
        };
        let transient_on_flush = sub_arm == 2;
        if transient_on_flush {
            spare1.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
        } else {
            spare1.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        }
        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let err = if is_parity_target {
                    core.parity_sync_step(step)
                        .await
                        .expect_err("transient fault on final tail must error")
                } else {
                    core.data_rebuild_step(step)
                        .await
                        .expect_err("transient fault on final tail must error")
                };
                assert!(is_transient_err(&err), "expected transient error: {err:?}");
            });
        }
        if is_parity_target {
            assert_eq!(health_for(&rig.core, target), DiskHealth::Syncing);
            assert!(rig.core.parity_sync_report().is_some());
        } else {
            assert_eq!(health_for(&rig.core, target), DiskHealth::Rebuilding);
            assert!(rig.core.data_rebuild_report().is_some());
        }
        assert_eq!(rig.core.stats().disks_failed, failed_before);
        assert!(rig.core.stats().transient_errors > transient_before);
        assert_eq!(spare1.fault_fires().transient_eio, 1);
        if is_parity_target {
            cov.rebuild_parity_final_transient += 1;
        } else {
            cov.rebuild_data_final_transient += 1;
        }

        // 2) Fatal error on the final partial tail (Write or Flush):
        //    spare self-marks Failed, dead rebuild/sync state is dropped.
        let fatal_on_flush = sub_arm != 0;
        if fatal_on_flush {
            spare1.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        } else {
            spare1.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
        }
        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let err = if is_parity_target {
                    core.parity_sync_step(step)
                        .await
                        .expect_err("fatal fault on final tail must error")
                } else {
                    core.data_rebuild_step(step)
                        .await
                        .expect_err("fatal fault on final tail must error")
                };
                assert!(!is_transient_err(&err), "expected fatal error: {err:?}");
            });
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Failed);
        if is_parity_target {
            assert!(rig.core.parity_sync_report().is_none());
        } else {
            assert!(rig.core.data_rebuild_report().is_none());
        }
        assert_eq!(rig.core.stats().disks_failed, failed_before + 1);
        assert_eq!(spare1.fault_fires().fatal_eio, 1);
        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let is_geom = if is_parity_target {
                    matches!(
                        core.parity_sync_step(step).await,
                        Err(ArrayError::Geometry(_))
                    )
                } else {
                    matches!(
                        core.data_rebuild_step(step).await,
                        Err(ArrayError::Geometry(_))
                    )
                };
                assert!(is_geom, "dead rebuild/sync state must be dropped");
            });
        }
        if is_parity_target {
            cov.rebuild_parity_final_fatal += 1;
            cov.rebuild_parity_align_mask |= g.align_bit();
        } else {
            cov.rebuild_data_align_mask |= g.align_bit();
            if fatal_on_flush {
                cov.rebuild_data_final_fatal_flush += 1;
                cov.rebuild_data_fatal_flush_align_mask |= g.align_bit();
            } else {
                cov.rebuild_data_final_fatal_write += 1;
                cov.rebuild_data_fatal_write_align_mask |= g.align_bit();
            }
        }

        // 3) Fresh replace with spare2 completes cleanly. When P >= 2 and
        //    `(p_i + r_i + a_i)` is even, inject a fatal Read on surviving data
        //    disk `(tall_idx + 1) % n_data` at its own last chunk to verify
        //    reconstruct_span_into degrades that survivor and finishes!
        let spare2 = make_dev(spare1_len, g.io_align, substream(case_seed, "reb-spare2"));
        let spare2_intent_dev = if is_parity_target {
            let idev = SimDev::new(ilen, substream(case_seed, "reb-spare2-i"));
            let g_c = g.clone();
            let idev_c = idev.clone();
            let log = drive(&mut exe, async move {
                testkit::create_intent(&idev_c, g_c.region, pc, g_c.uuid, true)
                    .await
                    .expect("spare2 all-dirty intent")
            });
            rig.core
                .replace_parity_disk(
                    match target {
                        DiskRef::Parity(j) => j as usize,
                        _ => unreachable!(),
                    },
                    spare2.clone(),
                    log,
                )
                .expect("replace2 parity");
            Some(idev)
        } else {
            rig.core
                .replace_data_disk(
                    match target {
                        DiskRef::Data(i) => i as usize,
                        _ => unreachable!(),
                    },
                    spare2.clone(),
                )
                .expect("replace2 data");
            None
        };

        let mut extra_failed_data: Option<usize> = None;
        if g.n_parity >= 2 && (g.p_i + g.r_i + g.a_i).is_multiple_of(2) {
            let victim_d = (g.tall_idx + 1) % g.data_lens.len();
            let victim_chunks = g.data_lens[victim_d].div_ceil(g.step_unit);
            push_n_noop_then_fault(
                &rig.data[victim_d],
                OpKind::Read,
                victim_chunks - 1,
                FaultAction::ErrIo { transient: false },
            );
            extra_failed_data = Some(victim_d);
        }

        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                loop {
                    let done = if is_parity_target {
                        core.parity_sync_step(step)
                            .await
                            .expect("spare2 parity sync step")
                            .progress
                            .done
                    } else {
                        core.data_rebuild_step(step)
                            .await
                            .expect("spare2 rebuild step")
                            .progress
                            .done
                    };
                    if done {
                        break;
                    }
                }
                core.settle().await.expect("post-rebuild settle");
            });
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
        if let Some(vd) = extra_failed_data {
            assert_eq!(
                health_for(&rig.core, DiskRef::Data(vd as u32)),
                DiskHealth::Failed
            );
            assert_eq!(rig.data[vd].fault_fires().fatal_eio, 1);
            cov.rebuild_survivor_fatal_degrades += 1;
            cov.rebuild_survivor_fatal_align_mask |= g.align_bit();
        } else {
            assert!(
                rig.core
                    .health()
                    .iter()
                    .all(|(_, h)| *h == DiskHealth::Healthy)
            );
        }

        let mut final_data = rig.data.clone();
        let mut final_parity = rig.parity.clone();
        match target {
            DiskRef::Data(i) => final_data[i as usize] = spare2,
            DiskRef::Parity(j) => {
                final_parity[j as usize] = spare2;
                let idev = spare2_intent_dev.unwrap();
                drive(&mut exe, async move {
                    let log = IntentLog::open(idev).await.expect("open spare2 intent");
                    assert!(
                        log.dirty_regions().is_empty(),
                        "promoted parity spare {j} intent log must clear after settle"
                    );
                    assert!(log.was_clean_shutdown());
                });
            }
        }
        testkit::check_parity(&final_data, &final_parity, &g.data_lens, g.n_parity, None)
            .expect("post-rebuild parity oracle");
        {
            let core = rig.core.clone();
            let dl = g.data_lens.clone();
            let sh = shadow.clone();
            drive(&mut exe, async move {
                testkit::verify_all(&core, &dl, &sh)
                    .await
                    .expect("post-rebuild shadow equality");
            });
        }
    }

    /// Sub-phase B: Recovery targeted final-tail transient parity error,
    /// fatal parity degrade-and-continue, and fatal healthy-data abort.
    pub(super) fn run_recovery_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-rec"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_aligned_rig(case_seed, "rec", &g)
                    .await
                    .expect("rec rig")
            })
        };
        let shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            let d_tall = rig.data[g.tall_idx].clone();
            drive(&mut exe, async move {
                let mut s = populate_and_settle(&core, &g, case_seed, "rec-fill").await;
                let mut wrng = substream(case_seed, "rec-tear");
                // Touch region 0 AND the final partial tail (last_region),
                // flushing ONLY data to create a genuine torn write hole.
                let pay0 = fill_bytes(&mut wrng, g.io_align as usize);
                let mut b0 = AlignedBuf::new(g.io_align as usize);
                b0.as_mut_slice().copy_from_slice(&pay0);
                core.write(g.tall_idx, 0, &b0).await.expect("r0 tear write");
                s[g.tall_idx][..g.io_align as usize].copy_from_slice(&pay0);

                write_final_tail(&core, &g, g.tall_idx, &mut s, &mut wrng)
                    .await
                    .expect("final tear write");
                d_tall.flush().await.expect("flush tall data only");
                s
            })
        };
        // Drop unflushed parity sectors deterministically so even a 1-sector
        // (512B or 4Kn) partial final tail produces a real torn write hole.
        for p in &rig.parity {
            p.power_cut_deterministic(|_| false);
        }
        power_cut_all(&rig);

        let rig = {
            let g = g.clone();
            let d = rig.data.clone();
            let p = rig.parity.clone();
            let i = rig.intents.clone();
            drive(&mut exe, async move {
                reopen_aligned_rig(&g, d, p, i)
                    .await
                    .expect("reopen for rec")
            })
        };

        let last_r = g.last_region();
        assert!(rig.core.dirty_region_union().get(last_r));

        // Step past region 0 (if distinct from last_r) so the next region is
        // strictly `last_r` (containing the partial final tail, processed in
        // one chunk since its length <= SWEEP_CHUNK_BYTES).
        if last_r > 0 {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let rep = core.recover_step(1).await.expect("recover r0");
                assert!(!rep.progress.done);
                assert_eq!(rep.progress.cursor, 1);
            });
        }

        // 1) Transient parity write error on the final partial region.
        rig.parity[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let err = core
                    .recover_step(1)
                    .await
                    .expect_err("transient parity write in final region must error");
                assert!(is_transient_err(&err), "expected transient error: {err:?}");
            });
        }
        assert_eq!(
            health_for(&rig.core, DiskRef::Parity(0)),
            DiskHealth::Healthy
        );
        assert!(rig.core.recovery_report().is_some());
        assert_eq!(rig.parity[0].fault_fires().transient_eio, 1);
        cov.recover_final_transient += 1;

        if g.arm2() == 0 {
            // 2a) Fatal parity fault on final partial region (Write or Flush):
            //     degrade-and-continue, recovery completes on survivors.
            let victim_p = g.arm3() % g.n_parity as usize;
            let fatal_on_flush = g.arm2_alt() == 1;
            if fatal_on_flush {
                rig.parity[victim_p]
                    .push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
            } else {
                rig.parity[victim_p]
                    .push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
            }
            {
                let core = rig.core.clone();
                drive(&mut exe, async move {
                    let rep = core
                        .recover()
                        .await
                        .expect("recovery must degrade-and-continue past fatal parity error");
                    assert!(rep.progress.done);
                    assert!(!rep.was_clean);
                    assert_eq!(rep.unrecoverable_bytes, 0);
                });
            }
            assert_eq!(
                health_for(&rig.core, DiskRef::Parity(victim_p as u32)),
                DiskHealth::Failed
            );
            assert_eq!(rig.parity[victim_p].fault_fires().fatal_eio, 1);
            assert_eq!(rig.core.stats().disks_failed, 1);
            assert!(rig.core.stats().write_errors >= 1);
            assert!(rig.core.dirty_region_union().is_empty());

            let live_parity: Vec<usize> = (0..g.n_parity as usize)
                .filter(|&j| j != victim_p)
                .collect();
            if !live_parity.is_empty() {
                testkit::check_parity(
                    &rig.data,
                    &rig.parity,
                    &g.data_lens,
                    g.n_parity,
                    Some(&live_parity),
                )
                .expect("surviving parity consistent after degraded recovery");
            }
            {
                let core = rig.core.clone();
                let dl = g.data_lens.clone();
                let sh = shadow.clone();
                drive(&mut exe, async move {
                    testkit::verify_all(&core, &dl, &sh)
                        .await
                        .expect("shadow matches after degraded recovery");
                });
            }
            cov.recover_final_fatal_parity_degrades += 1;
            cov.recover_fatal_parity_align_mask |= g.align_bit();
        } else {
            // 2b) Fatal read error on a HEALTHY data disk at the final partial
            //     region: must self-mark Failed, abort recovery, and preserve
            //     dirty bits on disk (zero false clears!).
            rig.data[g.tall_idx].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
            {
                let core = rig.core.clone();
                drive(&mut exe, async move {
                    let err = core
                        .recover_step(1)
                        .await
                        .expect_err("fatal healthy data read must abort recovery");
                    assert!(!is_transient_err(&err), "expected fatal error: {err:?}");
                });
            }
            assert_eq!(
                health_for(&rig.core, DiskRef::Data(g.tall_idx as u32)),
                DiskHealth::Failed
            );
            assert_eq!(rig.data[g.tall_idx].fault_fires().fatal_eio, 1);
            assert!(rig.core.stats().read_errors >= 1);
            for (j, idev) in rig.intents.iter().enumerate() {
                let idev_c = idev.clone();
                drive(&mut exe, async move {
                    let log = IntentLog::open(idev_c).await.expect("open intent");
                    assert!(
                        log.is_dirty(last_r),
                        "aborted recovery must preserve dirty bit on parity {j} region {last_r}"
                    );
                    assert!(!log.was_clean_shutdown());
                });
            }
            cov.recover_final_fatal_data_aborts += 1;
            cov.recover_fatal_data_align_mask |= g.align_bit();
        }
    }

    /// Sub-phase C: Verify + Scrub targeted final-tail transient & fatal
    /// fault policy, plus strict read-only invariant for verify.
    pub(super) fn run_verify_and_scrub_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-vs"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_aligned_rig(case_seed, "vs", &g)
                    .await
                    .expect("vs rig")
            })
        };
        let shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                populate_and_settle(&core, &g, case_seed, "vs-fill").await
            })
        };

        let last_off = g.last_chunk_offset();
        let final_span = g.parity_cover() - last_off;
        assert!(final_span > 0 && final_span < g.step_unit);

        // Corrupt one parity disk strictly inside the final partial tail.
        let corrupt_p = g.arm3() % g.n_parity as usize;
        {
            let mut crng = substream(case_seed, "vs-corrupt");
            rig.parity[corrupt_p].corrupt_durable(last_off, final_span, &mut crng);
        }
        let data_snaps_before: Vec<Vec<u8>> =
            rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let parity_snaps_before: Vec<Vec<u8>> =
            rig.parity.iter().map(|p| p.durable_snapshot()).collect();

        // 1) Verify: advance to last_off, inject transient read fault on final
        //    partial tail, retry, confirm mismatch detected with ZERO writes.
        if last_off > 0 {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let rep = core.verify_step(last_off).await.expect("verify prefix");
                assert!(!rep.progress.done);
                assert_eq!(rep.mismatched_bytes, 0);
            });
        }
        let v_fault_dev = if g.arm2_alt() == 0 {
            &rig.data[g.tall_idx]
        } else {
            &rig.parity[corrupt_p]
        };
        v_fault_dev.push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let err = core
                    .verify_step(step)
                    .await
                    .expect_err("transient verify read must error");
                assert!(is_transient_err(&err));
            });
        }
        assert!(
            rig.core
                .health()
                .iter()
                .all(|(_, h)| *h == DiskHealth::Healthy)
        );
        assert!(rig.core.verify_report().is_some());
        assert_eq!(v_fault_dev.fault_fires().transient_eio, 1);
        cov.verify_final_transient += 1;

        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let rep = core.verify_step(step).await.expect("verify retry");
                assert!(rep.progress.done);
                assert_eq!(rep.mismatched_bytes, final_span);
                assert_eq!(rep.mismatches.items, vec![last_off]);
            });
        }
        for (i, d) in rig.data.iter().enumerate() {
            assert_eq!(
                d.durable_snapshot(),
                data_snaps_before[i],
                "verify must never modify data[{i}]"
            );
        }
        for (j, p) in rig.parity.iter().enumerate() {
            assert_eq!(
                p.durable_snapshot(),
                parity_snaps_before[j],
                "verify must never modify parity[{j}]"
            );
        }
        cov.verify_readonly_preserved += 1;

        // 2) Scrub: advance to last_off, inject transient fault on final partial
        //    tail (rotating across Read / Write / Flush), retry, confirm
        //    repair heals parity across the exact final partial tail.
        if last_off > 0 {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let rep = core.scrub_step(last_off).await.expect("scrub prefix");
                assert!(!rep.progress.done);
                assert_eq!(rep.repaired_parity, 0);
            });
        }
        let (s_fault_dev, s_fires_before) = match g.arm3() {
            0 => {
                let d = &rig.data[g.tall_idx];
                let before = d.fault_fires().transient_eio;
                d.push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
                (d, before)
            }
            1 => {
                let p = &rig.parity[corrupt_p];
                let before = p.fault_fires().transient_eio;
                p.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                (p, before)
            }
            _ => {
                let p = &rig.parity[corrupt_p];
                let before = p.fault_fires().transient_eio;
                p.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
                (p, before)
            }
        };
        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let err = core
                    .scrub_step(step)
                    .await
                    .expect_err("transient scrub fault on final tail must error");
                assert!(is_transient_err(&err));
            });
        }
        assert!(
            rig.core
                .health()
                .iter()
                .all(|(_, h)| *h == DiskHealth::Healthy)
        );
        assert!(rig.core.scrub_report().is_some());
        assert_eq!(s_fault_dev.fault_fires().transient_eio, s_fires_before + 1);
        cov.scrub_final_transient += 1;

        {
            let core = rig.core.clone();
            let step = g.step_unit;
            drive(&mut exe, async move {
                let rep = core.scrub_step(step).await.expect("scrub retry");
                assert!(rep.progress.done);
                assert_eq!(rep.repaired_parity, 1);
                assert_eq!(rep.repairs.items, vec![last_off]);
            });
        }
        testkit::check_parity(&rig.data, &rig.parity, &g.data_lens, g.n_parity, None)
            .expect("scrub must repair final partial tail parity");
        {
            let core = rig.core.clone();
            let dl = g.data_lens.clone();
            let sh = shadow.clone();
            drive(&mut exe, async move {
                testkit::verify_all(&core, &dl, &sh)
                    .await
                    .expect("data shadow preserved after scrub");
            });
        }

        // 3) Fatal fault on final partial tail during verify (`arm2 == 0`) or
        //    scrub (`arm2 == 1`, covering Read/Write/Flush across both 512B & 4Kn).
        if g.arm2() == 0 {
            if last_off > 0 {
                let core = rig.core.clone();
                drive(&mut exe, async move {
                    let rep = core.verify_step(last_off).await.expect("verify2 prefix");
                    assert!(!rep.progress.done);
                });
            }
            let target_ref = if g.arm2_alt() == 0 {
                rig.data[g.tall_idx]
                    .push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
                DiskRef::Data(g.tall_idx as u32)
            } else {
                rig.parity[corrupt_p]
                    .push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
                DiskRef::Parity(corrupt_p as u32)
            };
            {
                let core = rig.core.clone();
                let step = g.step_unit;
                drive(&mut exe, async move {
                    let err = core
                        .verify_step(step)
                        .await
                        .expect_err("fatal verify fault must abort");
                    assert!(!is_transient_err(&err));
                    if core.can_verify() {
                        // On P >= 2 with 1 failed disk, degraded verify can
                        // still check the remaining parity syndrome(s), while
                        // scrub remains strictly refused.
                        let scrub_gate = core.scrub_step(step).await;
                        assert!(
                            matches!(scrub_gate, Err(ArrayError::Geometry(_))),
                            "degraded array must still refuse scrub: {scrub_gate:?}"
                        );
                        let rep = core
                            .verify_step(u64::MAX)
                            .await
                            .expect("degraded verify on P >= 2 succeeds");
                        assert!(rep.progress.done);
                    } else {
                        let gate = core.verify_step(step).await;
                        assert!(
                            matches!(gate, Err(ArrayError::Geometry(_))),
                            "insufficient parity must refuse verify: {gate:?}"
                        );
                    }
                });
            }
            assert_eq!(health_for(&rig.core, target_ref), DiskHealth::Failed);
            assert_eq!(rig.core.stats().disks_failed, 1);
            assert!(rig.core.stats().read_errors >= 1);
            cov.verify_final_fatal += 1;
            cov.verify_fatal_align_mask |= g.align_bit();
        } else {
            {
                let mut crng = substream(case_seed, "vs-corrupt2");
                rig.parity[corrupt_p].corrupt_durable(last_off, final_span, &mut crng);
            }
            if last_off > 0 {
                let core = rig.core.clone();
                drive(&mut exe, async move {
                    let rep = core.scrub_step(last_off).await.expect("scrub2 prefix");
                    assert!(!rep.progress.done);
                });
            }
            let scrub_op = cov.scrub_fatal_sub_rr[g.a_i] % 3;
            cov.scrub_fatal_sub_rr[g.a_i] += 1;
            let target_ref = match scrub_op {
                0 => {
                    rig.data[g.tall_idx]
                        .push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
                    DiskRef::Data(g.tall_idx as u32)
                }
                1 => {
                    rig.parity[corrupt_p]
                        .push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
                    DiskRef::Parity(corrupt_p as u32)
                }
                _ => {
                    rig.parity[corrupt_p]
                        .push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
                    DiskRef::Parity(corrupt_p as u32)
                }
            };
            {
                let core = rig.core.clone();
                let step = g.step_unit;
                drive(&mut exe, async move {
                    let err = core
                        .scrub_step(step)
                        .await
                        .expect_err("fatal scrub fault must abort");
                    assert!(!is_transient_err(&err));
                    let gate = core.scrub_step(step).await;
                    assert!(
                        matches!(gate, Err(ArrayError::Geometry(_))),
                        "degraded array must refuse scrub: {gate:?}"
                    );
                });
            }
            assert_eq!(health_for(&rig.core, target_ref), DiskHealth::Failed);
            assert_eq!(rig.core.stats().disks_failed, 1);
            cov.scrub_final_fatal += 1;
            cov.scrub_fatal_align_mask |= g.align_bit();
        }
    }

    /// Sub-phase D: Concurrent `clear_idle(now, 0)` vs overlapping writer on
    /// the final partial tail (zero false clears + zero write holes on power
    /// cut), plus transient parity write rollback pinning the final region.
    pub(super) fn run_clear_idle_race_phase(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-ci"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_aligned_rig(case_seed, "ci", &g)
                    .await
                    .expect("ci rig")
            })
        };
        let shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                let mut s = populate_and_settle(&core, &g, case_seed, "ci-fill").await;
                let mut wrng = substream(case_seed, "ci-pre");
                // Dirty both region 0 and `last_r` (so `last_r` IS a candidate
                // for `clear_idle`).
                let pay0 = fill_bytes(&mut wrng, g.io_align as usize);
                let mut b0 = AlignedBuf::new(g.io_align as usize);
                b0.as_mut_slice().copy_from_slice(&pay0);
                core.write(g.tall_idx, 0, &b0).await.expect("r0 write");
                s[g.tall_idx][..g.io_align as usize].copy_from_slice(&pay0);
                write_final_tail(&core, &g, g.tall_idx, &mut s, &mut wrng)
                    .await
                    .expect("final pre-write");
                s
            })
        };
        let last_r = g.last_region();

        // Delay `parity[0]`'s flush so `clear_idle(1000, 0)` completes all data
        // flushes first and then pauses inside `flush_all_writable()`. Wait
        // deterministically until `d_tall` has flushed, then spawn the
        // overlapping writer into `last_r` while `clear_idle` is STILL mid-flush!
        assert!(rig.data[g.tall_idx].volatile_sector_count() > 0);
        rig.parity[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(16));
        let ci_done = Rc::new(RefCell::new(None::<u64>));
        {
            let core = rig.core.clone();
            let ci_done = ci_done.clone();
            exe.spawn(async move {
                let cleared = core.clear_idle(1000, 0).await.expect("clear_idle race");
                *ci_done.borrow_mut() = Some(cleared);
            });
        }
        {
            let d_tall = rig.data[g.tall_idx].clone();
            let mid = exe.run_until(move || d_tall.volatile_sector_count() == 0, 100_000);
            assert!(matches!(mid, ferraid_sim::RunOutcome::PredicateMet));
        }
        assert!(
            ci_done.borrow().is_none(),
            "clear_idle must still be paused inside flush_all_writable"
        );

        let wr_done = Rc::new(RefCell::new(false));
        {
            let core = rig.core.clone();
            let g = g.clone();
            let wr_done = wr_done.clone();
            let mut s = shadow;
            exe.spawn(async move {
                let mut wrng = substream(case_seed, "ci-overlap");
                write_final_tail(&core, &g, g.tall_idx, &mut s, &mut wrng)
                    .await
                    .expect("overlapping final write");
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

        // The overlapping write MUST NOT be falsely cleared on any parity log.
        assert!(
            rig.data[g.tall_idx].volatile_sector_count() > 0,
            "overlapping write must still be volatile after clear_idle"
        );
        for (j, idev) in rig.intents.iter().enumerate() {
            let idev_c = idev.clone();
            drive(&mut exe, async move {
                let log = IntentLog::open(idev_c).await.expect("open intent");
                assert!(
                    log.is_dirty(last_r),
                    "clear_idle race must NEVER clear overlapping final region {last_r} on parity {j}"
                );
                if last_r > 0 {
                    assert!(
                        !log.is_dirty(0),
                        "untouched idle region 0 should be cleared on parity {j}"
                    );
                }
            });
        }
        cov.clear_idle_concurrent_race += 1;
        cov.clear_idle_race_align_mask |= g.align_bit();

        // Power-cut immediately while the overlapping write is volatile, reopen,
        // recover, and assert zero write holes!
        power_cut_all(&rig);
        let rig2 = {
            let g = g.clone();
            let d = rig.data.clone();
            let p = rig.parity.clone();
            let i = rig.intents.clone();
            drive(&mut exe, async move {
                let r = reopen_aligned_rig(&g, d, p, i).await.expect("reopen ci");
                let rep = r.core.recover().await.expect("recover after ci race");
                assert!(rep.progress.done);
                assert!(!rep.was_clean);
                assert_eq!(rep.unrecoverable_bytes, 0);
                r
            })
        };
        testkit::check_parity(&rig2.data, &rig2.parity, &g.data_lens, g.n_parity, None)
            .expect("parity consistent after clear_idle race + power cut + recover");

        // Transient parity write fault on final partial tail -> rollback +
        // unsettled pin prevents both clear_idle and settle from false-clearing.
        let p_victim = g.arm3() % g.n_parity as usize;
        rig2.parity[p_victim].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        {
            let core = rig2.core.clone();
            let g = g.clone();
            let mut dummy_shadow: Vec<Vec<u8>> =
                g.data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
            drive(&mut exe, async move {
                let mut wrng = substream(case_seed, "ci-transient");
                let err = write_final_tail(&core, &g, g.tall_idx, &mut dummy_shadow, &mut wrng)
                    .await
                    .expect_err("transient parity write must fail guest write");
                assert!(is_transient_err(&err));
                assert_eq!(core.clear_idle(200_000, 0).await.unwrap(), 0);
                core.settle().await.unwrap();
            });
        }
        for (j, idev) in rig2.intents.iter().enumerate() {
            let idev_c = idev.clone();
            drive(&mut exe, async move {
                let log = IntentLog::open(idev_c).await.expect("open intent");
                assert!(
                    log.is_dirty(last_r),
                    "transient rollback must keep final region {last_r} dirty on parity {j}"
                );
                assert!(!log.was_clean_shutdown());
            });
        }
        cov.write_transient_rollback_unsettled += 1;
    }

    fn substream_seed(master: u64, label: &str) -> u64 {
        substream(master, label).random()
    }
}

/// Parameterized sweep fault-policy & `clear_idle`-race matrix covering all
/// combinations of `P ∈ {1, 2, 3}`, `region/step ∈ {1, 4, 16}`, and
/// `io_align ∈ {512 (non-4K partial final tails), 4096 (4Kn partial final tails)}`,
/// with targeted final-tail transient & fatal faults across rebuild,
/// recovery, verify, scrub, and concurrent `clear_idle` races.
#[test]
fn sim_fault_policy_sweep() {
    let seed = sim_test_seed("sim_fault_policy_sweep");
    let mut cov = sweep_param_fuzz::Coverage::default();

    let mut case_idx = 0usize;
    for (p_i, &n_parity) in [1u32, 2, 3].iter().enumerate() {
        for (r_i, &ratio) in [1u64, 4, 16].iter().enumerate() {
            for (a_i, &io_align) in [512u32, 4096].iter().enumerate() {
                let case_seed = seed.derived(case_idx as u64);
                let mut grng = substream(case_seed, "geom");
                let g = sweep_param_fuzz::make_geom(case_idx, p_i, r_i, a_i, &mut grng);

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

                if ratio < 16 {
                    sweep_param_fuzz::run_rebuild_phase(case_seed, &g, &mut cov);
                    sweep_param_fuzz::run_recovery_phase(case_seed, &g, &mut cov);
                    sweep_param_fuzz::run_verify_and_scrub_phase(case_seed, &g, &mut cov);
                    sweep_param_fuzz::run_clear_idle_race_phase(case_seed, &g, &mut cov);
                } else {
                    // Balanced split across the 6 `ratio == 16` cells so all 4
                    // phases cover P ∈ {1, 2, 3} and both 512B & 4Kn while
                    // keeping debug runtime crisp.
                    let run_rr = matches!((n_parity, io_align), (1, 512) | (2, 4096) | (3, 512));
                    if run_rr {
                        sweep_param_fuzz::run_rebuild_phase(case_seed, &g, &mut cov);
                        sweep_param_fuzz::run_recovery_phase(case_seed, &g, &mut cov);
                    } else {
                        sweep_param_fuzz::run_verify_and_scrub_phase(case_seed, &g, &mut cov);
                        sweep_param_fuzz::run_clear_idle_race_phase(case_seed, &g, &mut cov);
                    }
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
    assert!(cov.rebuild_data_final_transient > 0);
    assert!(cov.rebuild_data_final_fatal_write > 0);
    assert!(cov.rebuild_data_final_fatal_flush > 0);
    assert!(cov.rebuild_parity_final_transient > 0);
    assert!(cov.rebuild_parity_final_fatal > 0);
    assert!(cov.rebuild_parity_clear_idle_blocked > 0);
    assert!(cov.rebuild_survivor_fatal_degrades > 0);
    assert!(cov.recover_final_transient > 0);
    assert!(cov.recover_final_fatal_parity_degrades > 0);
    assert!(cov.recover_final_fatal_data_aborts > 0);
    assert!(cov.verify_final_transient > 0);
    assert!(cov.verify_final_fatal > 0);
    assert!(cov.verify_readonly_preserved > 0);
    assert!(cov.scrub_final_transient > 0);
    assert!(cov.scrub_final_fatal > 0);
    assert!(cov.clear_idle_concurrent_race > 0);
    assert!(cov.write_transient_rollback_unsettled > 0);
    assert_eq!(cov.rebuild_data_align_mask, 0b11);
    assert_eq!(cov.rebuild_data_fatal_write_align_mask, 0b11);
    assert_eq!(cov.rebuild_data_fatal_flush_align_mask, 0b11);
    assert_eq!(cov.rebuild_parity_align_mask, 0b11);
    assert_eq!(cov.rebuild_survivor_fatal_align_mask, 0b11);
    assert_eq!(cov.recover_fatal_parity_align_mask, 0b11);
    assert_eq!(cov.recover_fatal_data_align_mask, 0b11);
    assert_eq!(cov.verify_fatal_align_mask, 0b11);
    assert_eq!(cov.scrub_fatal_align_mask, 0b11);
    assert_eq!(cov.clear_idle_race_align_mask, 0b11);
    eprintln!("[sim_fault_policy_sweep] coverage: {cov:?}");
}
