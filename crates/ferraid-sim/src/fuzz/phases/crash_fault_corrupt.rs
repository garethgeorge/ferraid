use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentError;
use rand::Rng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;
use crate::testkit::{self, SimRig};
use crate::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

use crate::fuzz::geometry::{reopen_rig, reopen_rig_with_degraded};
use crate::fuzz::harness::{Ev, Harness, committed, ensure, plan_lanes};
use crate::fuzz::phases::degraded::replace_and_rebuild_victim;
use crate::fuzz::types::{Failure, FuzzConfig, FuzzSummary};

use super::workload::TaskSlot;

/// A fault armed on one member's underlying `SimDev` for the duration of a
/// faulted crash workload.
struct FaultSpec {
    /// Which underlying SimDev to arm: a data disk or a parity disk.
    disk: DiskRef,
    /// Op class the fault targets.
    op: OpKind,
    action: FaultAction,
    /// When set, the committed-set (exact read-back) half of the crash oracle
    /// is dropped — only per-sector `{baseline, payload}` legality is asserted.
    /// Required for `DropWrite`: a lying write cache legally reverts an
    /// acked-and-"flushed" sector to its baseline, so the flush watermark no
    /// longer implies durability and the committed oracle would false-positive.
    demote_committed: bool,
}

impl FaultSpec {
    fn simdev<'a>(&self, rig: &'a SimRig) -> &'a SimDev {
        match self.disk {
            DiskRef::Data(i) => &rig.data[i as usize],
            DiskRef::Parity(j) => &rig.parity[j as usize],
        }
    }
}

/// Liveness tallies for a concurrent `clear_idle` background task.
#[derive(Clone, Default)]
pub(in crate::fuzz) struct ClearIdleCounters {
    runs: Rc<Cell<u64>>,
    cleared: Rc<Cell<u64>>,
    zero_dwell: Rc<Cell<u64>>,
    /// First error observed by `clear_idle` (`(is_expected_io_err, message)`).
    first_err: Rc<RefCell<Option<(bool, String)>>>,
}

impl ClearIdleCounters {
    fn fold_into(&self, sum: &mut FuzzSummary) {
        sum.clear_idle_runs += self.runs.get();
        sum.clear_idle_cleared += self.cleared.get();
        sum.clear_idle_zero_dwell += self.zero_dwell.get();
    }

    /// Fold counters and fail the phase on ANY `clear_idle` error (`F12`).
    pub(in crate::fuzz) fn fold_into_checked(
        &self,
        h: &mut Harness,
        what: &str,
    ) -> Result<(), Failure> {
        self.fold_into(&mut h.summary);
        if let Some((_, msg)) = self.first_err.borrow_mut().take() {
            return Err(h.fail(format!("{what}: clear_idle failed: {msg}")));
        }
        Ok(())
    }

    /// Fold counters, tolerating only expected transient/faulted IO errors
    /// when a device fault is actively armed; any other error fails (`F12`).
    pub(in crate::fuzz) fn fold_into_allowing_io_err(
        &self,
        h: &mut Harness,
        what: &str,
    ) -> Result<(), Failure> {
        self.fold_into(&mut h.summary);
        if let Some((is_io, msg)) = self.first_err.borrow_mut().take()
            && !is_io
        {
            return Err(h.fail(format!("{what}: clear_idle unexpected error: {msg}")));
        }
        Ok(())
    }
}

/// Spawn a cooperative `clear_idle` task that yields between rounds and
/// advances logical ticks past `dwell` (exercising both `dwell == 0` and
/// `dwell > 0`) so dirty regions actually clear before power cuts.
/// Errors are recorded in `counters.first_err` rather than swallowed (`F12`).
pub(in crate::fuzz) fn spawn_clear_idle_task(
    exe: &mut SimExecutor,
    core: Rc<ArrayCore<SimDev>>,
    mut ci_rng: ChaCha8Rng,
    counters: ClearIdleCounters,
) {
    let use_zero = ci_rng.random_bool(0.35);
    let dwell: u64 = if use_zero { 0 } else { 100 };
    exe.spawn(async move {
        let mut tick = 0u64;
        for _ in 0..8 {
            let pause = ci_rng.random_range(2..=12u32);
            for _ in 0..pause {
                yield_now().await;
            }
            tick += if dwell == 0 { 10 } else { dwell };
            match core.clear_idle(tick, dwell).await {
                Ok(n) => {
                    counters.runs.set(counters.runs.get() + 1);
                    counters.cleared.set(counters.cleared.get() + n);
                    if dwell == 0 {
                        counters.zero_dwell.set(counters.zero_dwell.get() + 1);
                    }
                }
                Err(e) => {
                    let is_io = matches!(
                        e,
                        ArrayError::Dev(_) | ArrayError::Intent(IntentError::Dev(_))
                    );
                    let mut slot = counters.first_err.borrow_mut();
                    if slot.is_none() {
                        *slot = Some((is_io, e.to_string()));
                    }
                    break;
                }
            }
        }
    });
}

/// Concurrent writes cut short by a power cut at a random step, then
/// recovery + the block-contract oracle.
pub(in crate::fuzz) fn crash_phase(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.crashes += 1;
    crash_workload(h, cfg, rng, None)
}

/// The shared crash body: optionally arm a device fault, run two concurrent
/// writer tasks (flush every third write), power-cut every device at a random
/// step, reopen, recover, and judge with the block-contract oracle. Both
/// `crash_phase` (no fault) and `fault_phase` (a fault) route through here so
/// there is a single crash oracle.
///
/// Why a fault is always *resolved by a crash + recovery* rather than a clean
/// settle: after a mid-stripe write error the covered region is still durably
/// marked dirty (the mark precedes every data/parity write), so recovery
/// recomputes it — exactly the machinery a normal power cut relies on. A clean
/// settle, by contrast, would flush the partial write durable and clear the
/// intent bit assuming RMW kept parity consistent, which a failed parity write
/// violates; steering every fault through recovery keeps the phase inside the
/// well-defined `{dirty region ⇒ recomputed}` regime.
///
/// Oracle soundness per fault, given the fault is cleared before recovery so
/// the recovery/read paths are clean:
/// - **Transient `ErrIo`** (disk not failed): an errored op is never `Acked`,
///   so it is excluded from the committed set and only the per-sector
///   `{baseline, payload}` rule applies to it. The one partial that survives a
///   single op is "data acked, parity not" — a parity-data write that fails
///   after the data write on an already-dirty region (the intent mark was
///   skipped because the region was marked by an earlier write this epoch).
///   That region is dirty, so recovery recomputes parity from the data,
///   closing the codeword; the data sector reads back payload-or-baseline.
/// - **Fatal `ErrIo`** (member self-fails via `ManagedDisk`): guarded so at
///   least one writable parity always survives (a parity victim is only chosen
///   when `n_parity >= 2`), so every written region is still marked dirty and
///   recovery — which recomputes *all* parity disks for each dirty region —
///   self-heals the failed member's stale parity on reopen. Reopen rebuilds a
///   fresh `ArrayCore`, so the in-memory Failed state is reset and the array
///   composes into later phases healthy, exactly like `crash_phase`.
/// - **`DropWrite`**: `demote_committed` drops the exact-read-back assertion;
///   the write-hole audit stays full strength. A dropped data sector reverts
///   to baseline on the cut, its region is dirty, recovery recomputes parity
///   from the baseline data — consistent codeword, per-sector-legal read-back.
/// - **`DelaySteps`**: never errors; pure schedule/reorder pressure, so the
///   full committed oracle stays valid.
fn crash_workload(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
    fault: Option<FaultSpec>,
) -> Result<(), Failure> {
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Arm the fault before any writer runs (sticky: it persists across the
    // whole workload; cleared below before reopen). Snapshot the victim disk's
    // fault-fire tallies first so we can measure how many times THIS phase's
    // fault actually fired (the counters are monotonic across phases).
    let fires_before = fault.as_ref().map(|f| f.simdev(&h.rig).fault_fires());
    if let Some(f) = &fault {
        f.simdev(&h.rig).set_fault_all(f.op, f.action);
    }

    // Two writer tasks split the lanes; flush every third write.
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }

    // Interleave concurrent `clear_idle` (both `dwell == 0` and `dwell > 0`)
    // from a dedicated substream (`clear-idle-{epoch}`), leaving existing
    // substreams unperturbed. Skipped ONLY when:
    // - `DropWrite` is armed (a lying write cache breaks the flush durability
    //   contract that `clear_idle` depends on); or
    // - `Fatal ErrIo` is armed on a parity disk (`fault_phase` resurrects that
    //   self-failed parity member on reopen relying on a surviving parity's
    //   dirty bits staying set; proper failed-parity `clear_idle` with re-fail
    //   + replace is exercised by `degraded_crash_phase` and `chaos_phase`).
    let clear_idle_allowed = !matches!(
        &fault,
        Some(FaultSpec {
            action: FaultAction::DropWrite,
            ..
        }) | Some(FaultSpec {
            disk: DiskRef::Parity(_),
            action: FaultAction::ErrIo { transient: false },
            ..
        })
    );
    let ci_counters = ClearIdleCounters::default();
    if clear_idle_allowed {
        let mut ci_rng = substream(h.seed, &format!("clear-idle-{}", h.epoch));
        if ci_rng.random_bool(0.85) {
            spawn_clear_idle_task(&mut h.exe, h.rig.core.clone(), ci_rng, ci_counters.clone());
        }
    }

    // Fatal faults on a data disk can self-fail the disk and seamlessly fail
    // over to degraded writes whose durability lives strictly in parity. Like
    // `degraded_crash_phase`, run to quiescence and flush surviving disks
    // before the power cut (avoiding the standard un-flushed RAID degraded
    // write hole on surviving disks vs parity) and reopen self-failed data
    // disks as `DataMemberInit::Failed` (matching real `ConfigMirror`
    // persistence).
    let is_fatal_data_fault = matches!(
        &fault,
        Some(FaultSpec {
            disk: DiskRef::Data(_),
            action: FaultAction::ErrIo { transient: false },
            ..
        })
    );

    let cut = rng.random_range(1..4000);
    if is_fatal_data_fault {
        let out = h.exe.run_until(|| false, 10_000_000);
        ensure!(
            h,
            matches!(out, RunOutcome::Stalled),
            "fault_phase fatal-data workload stalled/budget ({out:?})"
        );
    } else {
        // `BudgetExceeded` means the executor still had runnable writer work when
        // the budget ran out — i.e. the cut lands mid-flight. `Stalled` means the
        // workload had already quiesced before the cut (every future self-wakes, so
        // a stall can only mean all writers finished).
        let cut_outcome = h.exe.run_until(|| false, cut);
        if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
            h.summary.cut_in_flight += 1;
        }
    }
    if fault.is_some() {
        ci_counters.fold_into_allowing_io_err(h, "fault_phase")?;
    } else {
        ci_counters.fold_into_checked(h, "crash_phase")?;
    }
    let events: Vec<Ev> = events.borrow().clone();

    let failed_data_indices: Vec<usize> = (0..h.geo.data_lens.len())
        .filter(|&i| h.rig.core.data_health(i) == Some(DiskHealth::Failed))
        .collect();
    if !failed_data_indices.is_empty() {
        // Flush surviving data + parity before power cut (leaving dirty bits
        // intact) so degraded writes committed in parity survive recovery
        // cleanly without an unflushed survivor-vs-parity tear.
        let core = h.rig.core.clone();
        h.drive(
            async move { core.flush_all().await.map_err(|e| e.to_string()) },
            "fault_phase self-failed data flush_all",
        )?
        .map_err(|context| h.fail(context))?;
    }

    // Fold in how many times this phase's fault actually fired.
    if let (Some(f), Some(before)) = (&fault, fires_before) {
        let after = f.simdev(&h.rig).fault_fires();
        match f.action {
            FaultAction::ErrIo { transient: true } => {
                h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
            }
            FaultAction::ErrIo { transient: false } => {
                h.summary.fatal_eio_fires += after.fatal_eio - before.fatal_eio;
            }
            FaultAction::DropWrite => {
                h.summary.drop_write_fires += after.drop_write - before.drop_write;
            }
            FaultAction::DelaySteps(_) => {
                h.summary.delay_fires += after.delay - before.delay;
            }
            FaultAction::PhantomWrite => {
                h.summary.phantom_write_fires += after.phantom_write - before.phantom_write;
            }
            FaultAction::MisdirectedWrite { .. } => {
                h.summary.misdirected_write_fires +=
                    after.misdirected_write - before.misdirected_write;
            }
            FaultAction::SilentCorruptRead => {}
        }
    }

    // Clear the fault before reopen: the fault plan lives in the SimDev State
    // (it survives the power cut), so a sticky fault left armed would poison
    // recovery IO and the post-recovery oracle reads.
    let demote_committed = fault.as_ref().is_some_and(|f| f.demote_committed);
    if let Some(f) = &fault {
        f.simdev(&h.rig).clear_faults();
    }

    // The intent log lives ON each parity disk, so this tears parity data
    // and its own log together — the real production failure mode.
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reassemble + recover (reopening any self-failed data disks as
    // `DataMemberInit::Failed`, matching real `ConfigMirror` persistence).
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let failed_d = failed_data_indices.clone();
    let rig = h
        .drive(
            async move {
                if failed_d.is_empty() {
                    reopen_rig(&g, data, parity, intents).await
                } else {
                    reopen_rig_with_degraded(&g, data, parity, intents, &failed_d, &[], &[]).await
                }
            },
            "crash reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    // Oracle: committed lanes exact (unless demoted); all lanes legal
    // per-sector; adopt.
    if demote_committed {
        h.summary.demote_committed += 1;
    }
    let committed_set = if demote_committed {
        Vec::new()
    } else {
        committed(&events, &lanes)
    };
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = MaybeFilled::new_unfilled(l.payload.len());
                    let filled = core
                        .read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("post-recovery read: {e}"))?;
                    out.push(filled.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "post-recovery reads",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "committed lane {k} lost (vdev {}, off {})",
                l.vdev,
                l.off
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "lane {k} sector {s} holds a third value"
                );
            }
        }
        // Adopt the materialized outcome.
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    if !failed_data_indices.is_empty() {
        // Verify full degraded shadow before replacing & rebuilding self-failed
        // data disk(s) back to all-healthy so subsequent phases compose cleanly.
        h.verify_shadow("fault_phase degraded shadow")?;
        for &idx in &failed_data_indices {
            replace_and_rebuild_victim(
                h,
                DiskRef::Data(idx as u32),
                &format!("fault-spare-{}-{idx}", h.epoch),
                None,
            )?;
        }
    }

    // Recovery must have closed every write hole.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-crash settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("post-recovery audit")
}

/// Fault-injection phase: deterministically pick a member and a fault from a
/// weighted set, arm it on that member's underlying `SimDev`, then run the
/// shared crash workload so the existing block-contract oracle judges the
/// result. All choices draw ONLY from the seeded `phases` substream (the same
/// stream `crash_phase`/`fail_rebuild_phase` draw their cut/victim from) — no
/// wall clock, no OS entropy.
///
/// Weighted fault set:
/// | fault | weight | why |
/// |---|---|---|
/// | transient `ErrIo` (read or write) | 3 | request-level EIO that never fails the disk; errored ops are excluded from the committed set |
/// | fatal `ErrIo` (read or write) | 2 | drives `ManagedDisk` self-failing + degraded operation + recovery self-heal |
/// | `DropWrite` (data disk, write) | 2 | the lying write cache: write→flush→crash→recover, resolved by per-sector legality |
/// | `DelaySteps` (read/write/flush) | 3 | pure latency / reordering schedule pressure |
///
/// The full per-fault oracle reasoning lives on [`crash_workload`]. Two victim
/// guards live here:
/// - **fatal `ErrIo`** never targets the *sole* parity: failing it would leave
///   later writes unmarked (zero writable parity), which the reopen path cannot
///   recover. A parity victim is chosen only when `n_parity >= 2`; otherwise it
///   is redirected to a data disk.
/// - **`DropWrite`** only targets a data disk: a parity disk also hosts that
///   disk's intent log, and a lying cache there would drop the *dirty-bit*
///   write itself — defeating recovery's work list. That is a lie on the
///   journal's own medium, which no journaling scheme can defend, so blaming
///   the core would be a false positive.
pub(in crate::fuzz) fn fault_phase(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.faults += 1;
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();

    // Weighted fault-kind pick (total weight 12).
    let kind = rng.random_range(0..12u32);
    // Victim member index over [data.. , ..parity].
    let mut vi = rng.random_range(0..n_data + n_par);
    let rw = |rng: &mut ChaCha8Rng| {
        if rng.random_bool(0.5) {
            OpKind::Read
        } else {
            OpKind::Write
        }
    };

    let (op, action, demote_committed) = match kind {
        0..=2 => (rw(rng), FaultAction::ErrIo { transient: true }, false),
        3..=4 => {
            // Fatal: guard against failing the only parity.
            if vi >= n_data && n_par < 2 {
                vi = rng.random_range(0..n_data);
            }
            (rw(rng), FaultAction::ErrIo { transient: false }, false)
        }
        5..=6 => {
            // Lying write cache: data disk only (see the doc comment).
            vi = rng.random_range(0..n_data);
            (OpKind::Write, FaultAction::DropWrite, true)
        }
        7..=8 => {
            // F10: OpKind::Flush ErrIo (transient or fatal; guard single parity on fatal).
            let transient = rng.random_bool(0.6);
            if !transient && vi >= n_data && n_par < 2 {
                vi = rng.random_range(0..n_data);
            }
            h.summary.flush_eio_faults += 1;
            (OpKind::Flush, FaultAction::ErrIo { transient }, false)
        }
        _ => {
            let op = match rng.random_range(0..3u32) {
                0 => OpKind::Read,
                1 => OpKind::Write,
                _ => OpKind::Flush,
            };
            (
                op,
                FaultAction::DelaySteps(rng.random_range(1..=4u32)),
                false,
            )
        }
    };

    let disk = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };
    let spec = FaultSpec {
        disk,
        op,
        action,
        demote_committed,
    };
    crash_workload(h, cfg, rng, Some(spec))
}

/// Silent PARITY corruption then a scrub that must restore consistency.
///
/// Data-disk corruption is no longer a recoverable event: with no content
/// hashes scrub cannot attribute a mismatch, trusts data, and rewrites
/// parity to match whatever the data disks hold (see the trust model in
/// `ArrayCore`). Only parity corruption is a repairable fault, so that is
/// the only arm this phase exercises.
pub(in crate::fuzz) fn corrupt_phase(h: &mut Harness, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.corruptions += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-corrupt settle",
    )?
    .map_err(|context| h.fail(context))?;

    // Pick a range of PARITY DATA on one parity disk: offsets stay within
    // [0, pcover), which the parity-data window maps at base 0 — never the
    // tail metadata window (intent-log damage is a different fault, and
    // corrupting it here would invalidate the scrub assertions below).
    // After the settle above the codeword is consistent everywhere, so
    // flipping bits is guaranteed to differ from the recomputed parity.
    let j = rng.random_range(0..h.rig.parity.len());
    let dev = &h.rig.parity[j];
    let pc = h.rig.core.parity_cover();
    let step_unit = h.geo.step_unit;
    let corrupt_idx = rng.random_range(0..pc.div_ceil(step_unit));
    let gstart = corrupt_idx * step_unit;
    let span = (pc - gstart).min(step_unit);
    let mut crng = substream(h.seed, &format!("corrupt-{}", h.summary.corruptions));
    // F10: Exercise 1-byte silent parity corruptions alongside multi-byte flips.
    let len = if crng.random_bool(0.35) {
        h.summary.one_byte_corruptions += 1;
        1u64
    } else {
        rng.random_range(64.min(span)..=span.min(2048))
    };
    let off = gstart + rng.random_range(0..=(span - len));
    dev.corrupt_durable(off, len, &mut crng);
    // F10: When P >= 2, periodically corrupt 2..=P parity disks simultaneously.
    if h.rig.parity.len() >= 2 && crng.random_bool(0.4) {
        let extra = crng.random_range(1..h.rig.parity.len());
        for step in 1..=extra {
            let j2 = (j + step) % h.rig.parity.len();
            h.rig.parity[j2].corrupt_durable(off, len, &mut crng);
        }
        h.summary.multi_parity_corruptions += 1;
    }

    // Read-only `verify_step` check right after silent parity corruption (from
    // dedicated substream `corrupt-verify-{n}`): must detect the corrupted
    // chunk while performing ZERO writes or flushes to any data or parity disk.
    {
        let mut vrng = substream(h.seed, &format!("corrupt-verify-{}", h.summary.corruptions));
        let total_steps = pc.div_ceil(step_unit);
        let stats_before = h.rig.core.stats();
        let data_snap_before: Vec<Vec<u8>> =
            h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let parity_snap_before: Vec<Vec<u8>> =
            h.rig.parity.iter().map(|p| p.durable_snapshot()).collect();
        for (i, d) in h.rig.data.iter().enumerate() {
            ensure!(
                h,
                d.volatile_sector_count() == 0,
                "pre-verify data[{i}] had non-empty volatile cache after settle"
            );
        }
        for (p_idx, p) in h.rig.parity.iter().enumerate() {
            ensure!(
                h,
                p.volatile_sector_count() == 0,
                "pre-verify parity[{p_idx}] had non-empty volatile cache after settle"
            );
        }

        // Occasionally cancel a corrupted verify mid-sweep and restart cleanly.
        if total_steps >= 2 && vrng.random_bool(0.35) {
            let b1_bytes = vrng.random_range(1..total_steps) * step_unit;
            let core = h.rig.core.clone();
            let part = h
                .drive(
                    async move { core.verify_step(b1_bytes).await.map_err(|e| e.to_string()) },
                    "corrupt verify partial before cancel",
                )?
                .map_err(|context| h.fail(context))?;
            ensure!(
                h,
                !part.progress.done && !part.aborted && part.progress.cursor == b1_bytes,
                "unexpected partial verify report before cancel: {part:?}"
            );
            let cancelled = h.rig.core.cancel_verify();
            ensure!(
                h,
                cancelled.as_ref().is_some_and(|r| r.aborted
                    && !r.progress.done
                    && r.progress.cursor == b1_bytes),
                "cancel_verify on corrupted array returned unexpected report: {cancelled:?}"
            );
            ensure!(
                h,
                h.rig.core.verify_report().is_none() && h.rig.core.cancel_verify().is_none(),
                "verify state lingered after cancel_verify"
            );
            h.summary.cancelled_jobs += 1;
            h.summary.cancel_verify_runs += 1;
        }

        let chunk_bytes = vrng.random_range(1..=4u64) * step_unit;
        let expected_chunk_off = (off / chunk_bytes) * chunk_bytes;
        let expected_chunk_span = (pc - expected_chunk_off).min(chunk_bytes);
        let core = h.rig.core.clone();
        let vrep = h
            .drive(
                async move {
                    loop {
                        let r = core
                            .verify_step(chunk_bytes)
                            .await
                            .map_err(|e| e.to_string())?;
                        if r.progress.done {
                            return Ok::<_, String>(r);
                        }
                    }
                },
                "corrupt read-only verify",
            )?
            .map_err(|context| h.fail(context))?;
        ensure!(
            h,
            vrep.progress.done
                && !vrep.aborted
                && vrep.mismatched_bytes == expected_chunk_span
                && vrep.mismatches.items == vec![expected_chunk_off]
                && vrep.clean_bytes + vrep.mismatched_bytes == vrep.progress.total,
            "corrupt verify report mismatch (expected off {expected_chunk_off}, span {expected_chunk_span}): {vrep:?}"
        );
        ensure!(
            h,
            h.rig.core.verify_report().is_none(),
            "completed corrupt verify left verify_report() populated"
        );

        let stats_after = h.rig.core.stats();
        ensure!(
            h,
            stats_after.dev_writes == stats_before.dev_writes
                && stats_after.dev_write_bytes == stats_before.dev_write_bytes
                && stats_after.dev_flushes == stats_before.dev_flushes
                && stats_after.intent_writes == stats_before.intent_writes
                && stats_after.intent_flushes == stats_before.intent_flushes,
            "verify_step performed disk/intent write or flush IO! before={stats_before:?} after={stats_after:?}"
        );
        for (i, (d, before)) in h.rig.data.iter().zip(&data_snap_before).enumerate() {
            ensure!(
                h,
                d.volatile_sector_count() == 0 && d.durable_snapshot() == *before,
                "verify_step mutated data[{i}]"
            );
        }
        for (p_idx, (p, before)) in h.rig.parity.iter().zip(&parity_snap_before).enumerate() {
            ensure!(
                h,
                p.volatile_sector_count() == 0 && p.durable_snapshot() == *before,
                "verify_step mutated parity[{p_idx}]"
            );
        }
        h.summary.verify_runs += 1;
        h.summary.verify_corrupt_runs += 1;

        // Half the time when multiple chunks exist, ALSO race `verify_step`
        // against active disjoint-lane writers on non-corrupted stripes,
        // confirming exact mismatch reporting and that the corrupted parity
        // slice stays byte-identical (zero repair writes by `verify_step`).
        if total_steps >= 2 && vrng.random_bool(0.5) {
            let mut candidates: Vec<(usize, u64, usize)> = Vec::new();
            let data_lens = h.geo.data_lens.clone();
            for (v, vlen) in data_lens.into_iter().enumerate() {
                let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
                for g_idx in 0..vlen.div_ceil(step_unit) {
                    if g_idx == corrupt_idx {
                        continue;
                    }
                    let lo = g_idx * step_unit;
                    let len = align.min(vlen - lo) as usize;
                    candidates.push((v, lo, len));
                }
            }
            candidates.shuffle(&mut vrng);
            let race_lanes: Vec<(usize, u64, Vec<u8>)> = candidates
                .into_iter()
                .take(4)
                .map(|(v, lo, len)| {
                    let pay: Vec<u8> = (0..len).map(|_| vrng.random()).collect();
                    (v, lo, pay)
                })
                .collect();
            if !race_lanes.is_empty() {
                let corrupt_slice_before =
                    parity_snap_before[j][gstart as usize..(gstart + span) as usize].to_vec();
                let race_lanes = Rc::new(race_lanes);
                let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
                let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
                for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
                    let core = h.rig.core.clone();
                    let rl = race_lanes.clone();
                    h.exe.spawn(async move {
                        let mut out = Ok(());
                        let mut k = t;
                        while k < rl.len() {
                            let (v, lo, ref pay) = rl[k];
                            let mut buf = AlignedBuf::new(pay.len());
                            buf.as_mut_slice().copy_from_slice(pay);
                            if let Err(e) = core.write(v, lo, &buf).await {
                                out = Err(format!("corrupt-verify race writer {t}: {e}"));
                                break;
                            }
                            k += 2;
                        }
                        *slot.borrow_mut() = Some(out);
                    });
                }
                let race_chunk = vrng.random_range(1..=3u64) * step_unit;
                let expected_race_off = (off / race_chunk) * race_chunk;
                let expected_race_span = (pc - expected_race_off).min(race_chunk);
                let vres: TaskSlot<(u64, Vec<u64>)> = Rc::new(RefCell::new(None));
                {
                    let core = h.rig.core.clone();
                    let vres = vres.clone();
                    h.exe.spawn(async move {
                        let out = loop {
                            match core.verify_step(race_chunk).await {
                                Ok(r) if r.progress.done => {
                                    break Ok((r.mismatched_bytes, r.mismatches.items));
                                }
                                Ok(_) => yield_now().await,
                                Err(e) => break Err(format!("corrupt race verify: {e}")),
                            }
                        };
                        *vres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, v2) = (wres0.clone(), wres1.clone(), vres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && v2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "corrupt+verify+writers race stalled/budget ({out:?})"
                );
                wres0
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                wres1
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                let (mismatched, items) = vres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                ensure!(
                    h,
                    mismatched == expected_race_span && items == vec![expected_race_off],
                    "corrupt+writers racing verify missed off {expected_race_off}: mismatched={mismatched} (want {expected_race_span}) items={items:?}"
                );
                for (v, lo, pay) in race_lanes.iter() {
                    h.shadow[*v][*lo as usize..*lo as usize + pay.len()].copy_from_slice(pay);
                }
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.settle().await.map_err(|e| e.to_string()) },
                    "post-corrupt-verify-race settle",
                )?
                .map_err(|context| h.fail(context))?;
                let corrupt_slice_after = h.rig.parity[j].durable_snapshot()
                    [gstart as usize..(gstart + span) as usize]
                    .to_vec();
                ensure!(
                    h,
                    corrupt_slice_after == corrupt_slice_before,
                    "racing verify_step modified corrupted parity[{j}] at off {gstart}"
                );
                h.summary.verify_runs += 1;
                h.summary.verify_corrupt_runs += 1;
            }
        }
    }

    // Data disks must come through the scrub byte-identical.
    let data_before: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let core = h.rig.core.clone();
    let scrub_bytes = 16 * step_unit;
    let report = h
        .drive(
            async move {
                loop {
                    let r = core
                        .scrub_step(scrub_bytes)
                        .await
                        .map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "scrub",
        )?
        .map_err(|context| h.fail(context))?;
    // Deterministic (not a soft check): the array was settled-consistent
    // before the bit flips, so the corrupted chunk mismatches and scrub
    // must have rewritten it.
    ensure!(
        h,
        report.repaired_parity >= 1,
        "parity corruption not repaired by scrub: {report:?}"
    );

    // Post-scrub the durable codeword must be green again, and the data
    // disks untouched (scrub only ever writes parity).
    h.audit_durable("post-scrub audit")?;
    let data_after: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    ensure!(
        h,
        data_before == data_after,
        "scrub modified a data disk (must only rewrite parity)"
    );
    Ok(())
}
