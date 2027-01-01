use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::DiskHealth;
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentLog;
use rand::Rng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::testkit::{self, SimRig};
use crate::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

use crate::fuzz::geometry::{build_rig, reopen_rig, reopen_rig_with_degraded};
use crate::fuzz::harness::{Ev, Harness, committed, ensure, plan_lanes};
use crate::fuzz::types::{Failure, FuzzConfig};

use super::crash_fault_corrupt::{ClearIdleCounters, spawn_clear_idle_task};

/// DEGRADED-window crash exploration: fail one member, keep the guest IO
/// running degraded, then cut power mid-window — the state every other
/// phase only ever verified quiescently.
///
/// Flow: settle (drains every volatile cache — the untouched-victim oracle
/// below depends on it), administratively fail one seeded member via
/// `fail_disk`. The underlying SimDev deliberately stays ALIVE: a buggy
/// write to a Failed member must LAND so the byte-exact oracle can see it
/// (a dead device would mask the bug with an error), reopen must be able to
/// read a parity victim's intent log (production attaches held-failed
/// parity members at boot), and `recover()` must be able to read a data
/// victim's frozen bytes (see below).
///
/// The crash workload then runs on the SURVIVING vdevs only — a DATA
/// victim's vdev rejects guest writes at the health gate (EIO), so its
/// lanes are excluded from the plan and the committed-set oracle. For a
/// DATA victim a concurrent reader additionally issues degraded reads of
/// the failed vdev at the same stripe offsets the surviving writers hit:
/// reconstruct-under-the-stripe-lock racing live RMW on shared parity
/// stripes. That race is decidable, not merely legal: the victim's content
/// is frozen (its writes are rejected) and both reconstruction and RMW run
/// under the stripe lock, so a reconstructing read can only observe a
/// consistent live codeword — every degraded read must equal the victim's
/// shadow EXACTLY, regardless of concurrent writes to other vdevs.
///
/// Power cut at a seeded step, reopen, then RE-FAIL the same member BEFORE
/// `recover()`: reopen builds a fresh core (RAM health resets to Healthy),
/// but in production the config's `state: failed` persists across restart
/// and boot re-applies it before recovery. For a PARITY victim this mirrors
/// production exactly (`coordinator/boot/assemble.rs`: failed states applied, then
/// recovery completes on the survivors, never trusting or writing the
/// failed member). For a DATA victim the restart leg is AHEAD of what
/// production allows today — boot refuses to start with a failed data
/// member ("replace the failed data disk first"), precisely because
/// `recover()` must read every data disk. At the core level that contract
/// is satisfied here: the victim is failed-but-readable, recovery reads its
/// frozen bytes directly (the data-codeword path is health-agnostic by
/// design) and recomputes consistent parity from ground truth. The sim pins
/// that core-level behavior now, so a future degraded-start daemon inherits
/// it already verified.
///
/// Oracles after recovery:
/// - committed-set exactness + per-sector `{baseline, payload}` legality
///   for the surviving writers (the standard crash oracle — flushes touch
///   only writable members, so the block contract is unchanged);
/// - shadow-exact reads while STILL degraded (`verify_shadow`: a data
///   victim's vdev is served by reconstruction, post-recovery);
/// - survivor-restricted parity audit (`check_parity` with the live filter
///   — a failed parity member's bytes prove nothing);
/// - the victim byte-identical to its at-failure durable snapshot with an
///   empty volatile cache, checked BOTH just before the cut and at the end:
///   nothing — guest writes, intent marks, recovery, settle — may ever
///   write a Failed member. The settle-then-fail ordering makes the pre-cut
///   check complete: any volatile sector on the victim is already a
///   violation, so torn-on-cut writes cannot hide.
///
/// The phase always exits through replace + rebuild-to-completion + a full
/// parity audit: every other phase assumes all-healthy entry (scrub gates
/// on it; `workload_phase` documents it), so leaving the member Failed
/// would break phase composition.
///
/// Determinism: all intra-phase draws come from fresh substreams
/// (`degraded-crash-{n}`, `dg-spare-{n}`), never `phase_rng` — the phase
/// SELECTION stream is perturbed only by the widened `0..6` draw range
/// (the accepted seed re-baseline; see the module NOTE).
/// One member degraded during `degraded_crash_phase` or `chaos_phase`.
#[derive(Clone, Copy)]
struct Victim {
    disk: DiskRef,
    /// `true` => `mark_absent` (vanished disk; stand-in corrupted before recovery).
    absent: bool,
    /// `true` => present-`Failed` data disk armed with fatal read EIO right
    /// before `recover()` (forces fallback reconstruction — #8.6).
    bad_sector_on_recover: bool,
}

pub(in crate::fuzz) fn victim_simdev(rig: &SimRig, disk: DiskRef) -> SimDev {
    match disk {
        DiskRef::Data(i) => rig.data[i as usize].clone(),
        DiskRef::Parity(j) => rig.parity[j as usize].clone(),
    }
}

/// Replace `target` with a fresh spare seeded by `spare_label`, drive rebuild
/// to completion (optionally running a mid-rebuild `clear_idle` on parity
/// spares), and update `h.rig`.
pub(in crate::fuzz) fn replace_and_rebuild_victim(
    h: &mut Harness,
    target: DiskRef,
    spare_label: &str,
    mid_rebuild_clear_idle: Option<u64>,
) -> Result<(), Failure> {
    let (spare_len, spare_au) = match target {
        DiskRef::Data(i) => (h.geo.data_lens[i as usize], h.geo.data_au[i as usize]),
        DiskRef::Parity(j) => (
            h.geo.parity_dev_len(h.pcover()),
            h.geo.parity_au[j as usize],
        ),
    };
    let spare = SimDev::with_atomic_unit(spare_len, spare_au, substream(h.seed, spare_label));
    match target {
        DiskRef::Data(i) => {
            h.rig
                .core
                .replace_data_disk(i as usize, spare.clone())
                .map_err(|e| h.fail(format!("replace ({spare_label}): {e}")))?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(h.seed, &format!("{spare_label}-intent")),
            );
            let sp_int_c = sp_int.clone();
            let log = h
                .drive(
                    async move { g.create_intent(&sp_int_c, pcover, true).await },
                    "spare intent",
                )?
                .map_err(|context| h.fail(context))?;
            h.rig
                .core
                .replace_parity_disk(j as usize, spare.clone(), log)
                .map_err(|e| h.fail(format!("replace ({spare_label}): {e}")))?;
            h.rig.parity[j as usize] = spare;
            h.rig.intents[j as usize] = sp_int;
        }
    }

    let step_unit = h.geo.step_unit;
    if let (DiskRef::Parity(_), Some(dwell)) = (target, mid_rebuild_clear_idle) {
        let core = h.rig.core.clone();
        let first = h
            .drive(
                async move {
                    core.parity_sync_step(4 * step_unit)
                        .await
                        .map_err(|e| e.to_string())
                },
                "parity sync first step",
            )?
            .map_err(|context| h.fail(context))?;
        if !first.progress.done {
            let core = h.rig.core.clone();
            let cleared = h
                .drive(
                    async move {
                        core.clear_idle(2000, dwell)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    "mid-rebuild clear_idle",
                )?
                .map_err(|context| h.fail(context))?;
            h.summary.clear_idle_runs += 1;
            h.summary.clear_idle_cleared += cleared;
            if dwell == 0 {
                h.summary.clear_idle_zero_dwell += 1;
            }
        }
    }

    let seed = h.seed;
    let core = h.rig.core.clone();
    match target {
        DiskRef::Data(_) => {
            if core.data_rebuild_report().is_some() {
                h.drive(
                    async move {
                        loop {
                            let p = core
                                .data_rebuild_step(8 * step_unit)
                                .await
                                .map_err(|e| e.to_string())?;
                            if p.progress.done {
                                return Ok::<_, String>(());
                            }
                        }
                    },
                    "rebuild to completion",
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            }
        }
        DiskRef::Parity(_) => {
            if core.parity_sync_report().is_some() {
                h.drive(
                    async move {
                        loop {
                            let p = core
                                .parity_sync_step(8 * step_unit)
                                .await
                                .map_err(|e| e.to_string())?;
                            if p.progress.done {
                                return Ok::<_, String>(());
                            }
                        }
                    },
                    "parity sync to completion",
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            }
        }
    }
    Ok(())
}

/// Scratch check of `> P` missing members during degraded recovery: verifies
/// `recover()` completes without wedging, reports `unrecoverable_bytes > 0`,
/// refuses reads on absent vdevs, and serves healthy survivors cleanly. Runs
/// on a lightweight scratch `SimRig` matching `h.geo` so `h.rig` stays intact
/// for phase composition.
pub(in crate::fuzz) fn beyond_tolerance_scratch_check(h: &mut Harness) -> Result<(), Failure> {
    let n_data = h.geo.data_lens.len();
    let n_par = h.geo.n_parity as usize;
    if n_data <= n_par {
        return Ok(());
    }
    let idx = h.summary.beyond_tolerance_recoveries + 1;
    let scratch_seed = h.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut exe = SimExecutor::from_seed(scratch_seed);
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move { build_rig(scratch_seed, &g).await })
        .map_err(|out| h.fail(format!("beyond-tolerance build stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;

    // Write & flush one step unit (or full disk if smaller) per vdev into region
    // 0 without settling so region 0 is dirty on every parity disk.
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(n_data);
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        let len = vlen.min(h.geo.step_unit) as usize;
        let mut rng = substream(h.seed, &format!("bt-pay-{idx}-{v}"));
        payloads.push((0..len).map(|_| rng.random()).collect());
    }
    {
        let core = rig.core.clone();
        let pays = payloads.clone();
        testkit::try_drive(&mut exe, async move {
            core.settle().await.map_err(|e| e.to_string())?;
            for (v, pay) in pays.iter().enumerate() {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(pay);
                core.write(v, 0, &buf).await.map_err(|e| e.to_string())?;
                core.flush(v).await.map_err(|e| e.to_string())?;
            }
            Ok::<_, String>(())
        })
        .map_err(|out| h.fail(format!("beyond-tolerance writes stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    }

    // Exceed parity tolerance by 1 while keeping >= 1 writable parity disk so
    // recovery actually processes dirty region 0:
    // - P >= 2: mark `n_par` data disks Absent + Parity(0) Failed (`n_par + 1`
    //   missing, leaving >= 1 healthy data disk AND >= 1 writable parity disk).
    // - P == 1: mark Data(0) and Data(1) Absent (`2 > 1` missing, Parity(0)
    //   writable, and Data(2..) healthy if N >= 3).
    let mut absent_data = Vec::new();
    if n_par >= 2 {
        for v in 0..n_par {
            rig.core.mark_absent(DiskRef::Data(v as u32));
            absent_data.push(v);
        }
        rig.core.fail_disk(DiskRef::Parity(0));
    } else {
        rig.core.mark_absent(DiskRef::Data(0));
        rig.core.mark_absent(DiskRef::Data(1));
        absent_data.push(0);
        absent_data.push(1);
    }

    let report = {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move {
            core.recover().await.map_err(|e| e.to_string())
        })
        .map_err(|out| h.fail(format!("beyond-tolerance recover stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?
    };
    ensure!(
        h,
        report.progress.done && report.unrecoverable_bytes > 0,
        "beyond-tolerance (> P) recovery must complete with unrecoverable_bytes > 0: {report:?}"
    );

    // P0-1 multi-reboot dirty-bit audit: unrecoverable regions MUST remain
    // dirty and `was_clean_shutdown()` MUST be false across power cut + reopen,
    // and returning the missing disk(s) MUST recompute them back to consistent.
    ensure!(
        h,
        !rig.core.dirty_region_union().is_empty(),
        "P0-1 violated: beyond-tolerance recovery cleared unrecoverable dirty region(s)"
    );

    // Absent vdevs must error (never fabricate); healthy survivors must serve
    // their exact bytes.
    {
        let core = rig.core.clone();
        let pays = payloads.clone();
        let abs = absent_data;
        testkit::try_drive(&mut exe, async move {
            for (v, pay) in pays.iter().enumerate() {
                let mut buf = MaybeFilled::new_unfilled(pay.len());
                if abs.contains(&v) {
                    if core.read(v, 0, &mut buf).await.is_ok() {
                        return Err(format!(
                            "beyond-tolerance read of absent vdev {v} succeeded (fabricated data)"
                        ));
                    }
                } else {
                    let filled = core
                        .read(v, 0, &mut buf)
                        .await
                        .map_err(|e| format!("beyond-tolerance survivor read vdev {v}: {e}"))?;
                    if filled.as_slice() != pay.as_slice() {
                        return Err(format!("beyond-tolerance survivor vdev {v} data corrupted"));
                    }
                }
            }
            Ok::<_, String>(())
        })
        .map_err(|out| h.fail(format!("beyond-tolerance reads stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    }

    // Power-cut and reboot: verify every surviving intent log still reports
    // `!was_clean_shutdown()`, then recover with all disks back healthy and
    // verify full codeword consistency.
    testkit::power_cut_all(&rig);
    let (data, parity, intents) = (rig.data.clone(), rig.parity.clone(), rig.intents.clone());
    let live_par_indices: Vec<usize> = if n_par >= 2 {
        (1..n_par).collect()
    } else {
        (0..n_par).collect()
    };
    for &pj in &live_par_indices {
        let idev = intents[pj].clone();
        let log = testkit::try_drive(&mut exe, async move { IntentLog::open(idev).await })
            .map_err(|out| {
                h.fail(format!(
                    "beyond-tolerance intent[{pj}] reopen stalled ({out:?})"
                ))
            })?
            .map_err(|e| h.fail(format!("beyond-tolerance intent[{pj}] reopen failed: {e}")))?;
        ensure!(
            h,
            !log.was_clean_shutdown(),
            "P0-1 violated: beyond-tolerance recovery set clean_shutdown on parity[{pj}]"
        );
    }

    let g = h.geo.clone();
    let reopened = testkit::try_drive(&mut exe, async move {
        reopen_rig(&g, data, parity, intents).await
    })
    .map_err(|out| h.fail(format!("beyond-tolerance reboot reopen stalled ({out:?})")))?
    .map_err(|context| h.fail(context))?;
    {
        let core = reopened.core.clone();
        testkit::try_drive(&mut exe, async move {
            let r = core.recover().await.map_err(|e| e.to_string())?;
            if r.unrecoverable_bytes != 0 {
                return Err(format!("reboot recovery had unrecoverable bytes: {r:?}"));
            }
            core.settle().await.map_err(|e| e.to_string())
        })
        .map_err(|out| h.fail(format!("beyond-tolerance reboot recover stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    }
    testkit::check_parity(
        &reopened.data,
        &reopened.parity,
        &h.geo.data_lens,
        h.geo.n_parity,
        None,
    )
    .map_err(|e| h.fail(format!("P0-1 reboot recovery parity audit failed: {e}")))?;

    h.summary.beyond_tolerance_recoveries += 1;
    h.summary.multi_reboot_dirty_audits += 1;
    Ok(())
}

pub(in crate::fuzz) fn degraded_crash_phase(
    h: &mut Harness,
    cfg: &FuzzConfig,
) -> Result<(), Failure> {
    h.summary.degraded_crashes += 1;
    let phase_no = h.summary.degraded_crashes;
    let mut drng = substream(h.seed, &format!("degraded-crash-{phase_no}"));
    let mut erng = substream(h.seed, &format!("dg-ext-{phase_no}"));

    // Phase-composition invariant: every phase leaves the array all-healthy,
    // so a failure here is a harness bug, not a core bug — but it must be
    // loud (failing an extra member could exceed the parity tolerance and
    // produce unattributable downstream failures).
    ensure!(
        h,
        h.rig
            .core
            .health()
            .iter()
            .all(|(_, hl)| *hl == DiskHealth::Healthy),
        "degraded_crash entered with a non-healthy array (phase composition broken)"
    );

    // Clean starting point: consistent durable codeword, all volatile caches
    // (including the future victims') drained.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-degraded settle",
    )?
    .map_err(|context| h.fail(context))?;

    // Primary victim drawn from the original `degraded-crash-{n}` stream;
    // extended victim options (Absent, present-Failed bad-sector EIO, and
    // P>=2 multi-victim selection) draw exclusively from `dg-ext-{n}`.
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let vi = drng.random_range(0..n_data + n_par);
    let primary_disk = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };

    let make_victim = |disk: DiskRef, rng: &mut ChaCha8Rng| -> Victim {
        if matches!(disk, DiskRef::Data(_)) {
            let absent = rng.random_bool(0.35);
            let bad_sector_on_recover = !absent && rng.random_bool(0.35);
            Victim {
                disk,
                absent,
                bad_sector_on_recover,
            }
        } else {
            Victim {
                disk,
                absent: false,
                bad_sector_on_recover: false,
            }
        }
    };

    let mut victims: Vec<Victim> = vec![make_victim(primary_disk, &mut erng)];
    // On P >= 2, optionally add 1..(P-1) extra victims (always keeping >= 1
    // healthy data disk so surviving writers have work).
    if n_par >= 2 && erng.random_bool(0.65) {
        let extra_target = erng.random_range(1..n_par);
        let mut pool: Vec<DiskRef> = (0..n_data)
            .map(|i| DiskRef::Data(i as u32))
            .chain((0..n_par).map(|j| DiskRef::Parity(j as u32)))
            .filter(|&d| d != primary_disk)
            .collect();
        pool.shuffle(&mut erng);
        for d in pool {
            if victims.len() > extra_target {
                break;
            }
            if matches!(d, DiskRef::Data(_)) {
                let data_victims = victims
                    .iter()
                    .filter(|v| matches!(v.disk, DiskRef::Data(_)))
                    .count();
                if data_victims + 1 >= n_data {
                    continue;
                }
            }
            victims.push(make_victim(d, &mut erng));
        }
    }

    if victims.len() >= 2 {
        h.summary.multi_victim_degraded_crashes += 1;
    }
    if victims.iter().any(|v| v.absent) {
        h.summary.absent_degraded_crashes += 1;
    }

    // Apply degraded state & capture pre-window snapshots for untouched-victim oracle.
    let mut at_failure: Vec<(Victim, SimDev, Vec<u8>)> = Vec::with_capacity(victims.len());
    for &v in &victims {
        let dev = victim_simdev(&h.rig, v.disk);
        if v.absent {
            h.rig.core.mark_absent(v.disk);
        } else {
            h.rig.core.fail_disk(v.disk);
        }
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "victim {:?} volatile cache not drained by the pre-fail settle",
            v.disk
        );
        at_failure.push((v, dev.clone(), dev.durable_snapshot()));
    }

    // Degraded workload: writers on the surviving vdevs only.
    h.epoch += 1;
    let mut lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    lanes.retain(|l| {
        !victims
            .iter()
            .any(|v| v.disk == DiskRef::Data(l.vdev as u32))
    });
    let lanes = Rc::new(lanes);
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Two writer tasks split the lanes; flush every third write (the same
    // shape as `crash_workload`, sharing its `Ev`/`committed` oracle).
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

    // DATA victims: a reader task racing the writers with degraded reads of
    // every failed/absent data vdev at shared stripe offsets.
    let degraded_reads = Rc::new(RefCell::new(0u64));
    let read_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let data_victim_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Data(i) => Some(i as usize),
            DiskRef::Parity(_) => None,
        })
        .collect();
    if !data_victim_indices.is_empty() {
        let step_unit = h.geo.step_unit;
        let mut plan: Vec<(usize, u64, usize)> = Vec::new();
        for &vd in &data_victim_indices {
            let vlen = h.geo.data_lens[vd];
            let vsteps = h.step_count(vlen);
            if lanes.is_empty() {
                // Single-data-disk (N=1) degraded read when Data(0) is the
                // victim: still exercise degraded reconstruction directly.
                for g_idx in 0..vsteps.min(4) {
                    let off = g_idx * step_unit;
                    plan.push((vd, off, step_unit.min(vlen - off) as usize));
                }
            } else {
                for l in lanes.iter() {
                    let off = ((l.off / step_unit) % vsteps) * step_unit;
                    plan.push((vd, off, step_unit.min(vlen - off) as usize));
                }
            }
        }
        let core = h.rig.core.clone();
        let shadows: Vec<Vec<u8>> = h.shadow.clone();
        let (dr, rerr) = (degraded_reads.clone(), read_err.clone());
        h.exe.spawn(async move {
            for (vd, off, len) in plan {
                let mut buf = MaybeFilled::new_unfilled(len);
                match core.read(vd, off, &mut buf).await {
                    Ok(filled) => {
                        if filled.as_slice() != &shadows[vd][off as usize..off as usize + len] {
                            *rerr.borrow_mut() = Some(format!(
                                "degraded read of failed vdev {vd} off {off} diverged from \
                                 the frozen shadow under concurrent survivor writes"
                            ));
                            return;
                        }
                    }
                    Err(e) => {
                        *rerr.borrow_mut() =
                            Some(format!("degraded read of failed vdev {vd} off {off}: {e}"));
                        return;
                    }
                }
                *dr.borrow_mut() += 1;
            }
        });
    }

    // Interleave concurrent `clear_idle` in the degraded window (oracle-sound
    // because failed parity victims stay failed on reopen and are replaced with
    // all-dirty spares).
    let ci_counters = ClearIdleCounters::default();
    if erng.random_bool(0.85) {
        let ci_rng = substream(h.seed, &format!("dg-clear-idle-{phase_no}"));
        spawn_clear_idle_task(&mut h.exe, h.rig.core.clone(), ci_rng, ci_counters.clone());
    }

    // Power-cut discipline:
    // - If ALL victims are parity disks (`!has_data_victim`), every data disk
    //   is healthy and read directly during recovery, so a genuine mid-flight
    //   torn power cut closes every write hole cleanly.
    // - If any victim is a `Data` disk (`Failed` or `Absent`), parity is
    //   authoritative and recovery reconstructs that data shard from survivors
    //   + parity; an UNFLUSHED torn write on a surviving data disk against
    //   parity is mathematically unrecoverable with zero spare redundancy
    //   (standard RAID degraded write hole). Therefore we run the live
    //   concurrent race to quiescence, flush surviving vdevs (leaving >= 1
    //   dirty region unsettled so `recover()` genuinely reconstructs), then cut
    //   power.
    let has_data_victim = victims.iter().any(|v| matches!(v.disk, DiskRef::Data(_)));

    let cut = drng.random_range(1..4000);
    let mut extra_dirty_lane: Option<(usize, u64, Vec<u8>)> = None;
    if has_data_victim {
        let out = h.exe.run_until(|| false, 10_000_000);
        ensure!(
            h,
            matches!(out, RunOutcome::Stalled),
            "degraded-crash unreadable-data workload stalled/budget ({out:?})"
        );
        // Flush surviving vdevs so every write is durable (no torn survivor vs
        // parity), and if `clear_idle` cleared every region, write+flush one
        // fresh lane so `recover()` is guaranteed non-trivial dirty work.
        let healthy_vdevs: Vec<usize> = (0..n_data)
            .filter(|v| !data_victim_indices.contains(v))
            .collect();
        let core = h.rig.core.clone();
        let hv = healthy_vdevs.clone();
        h.drive(
            async move {
                for v in hv {
                    core.flush(v).await.map_err(|e| e.to_string())?;
                }
                Ok::<_, String>(())
            },
            "degraded unreadable-data survivor flush",
        )?
        .map_err(|context| h.fail(context))?;
        if h.rig.core.dirty_region_union().is_empty()
            && let Some(&v) = healthy_vdevs.first()
        {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let pay_len = 4096u64
                .max(align)
                .min(h.geo.step_unit)
                .min(h.geo.data_lens[v]) as usize;
            let pay: Vec<u8> = (0..pay_len).map(|_| erng.random()).collect();
            let core = h.rig.core.clone();
            let p2 = pay.clone();
            h.drive(
                async move {
                    let mut buf = AlignedBuf::new(p2.len());
                    buf.as_mut_slice().copy_from_slice(&p2);
                    core.write(v, 0, &buf).await.map_err(|e| e.to_string())?;
                    core.flush(v).await.map_err(|e| e.to_string())
                },
                "degraded extra dirty flush",
            )?
            .map_err(|context| h.fail(context))?;
            extra_dirty_lane = Some((v, 0, pay));
        }
    } else {
        let cut_outcome = h.exe.run_until(|| false, cut);
        if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
            h.summary.cut_in_flight += 1;
        }
    }
    ci_counters.fold_into_checked(h, "degraded_crash_phase")?;
    let events: Vec<Ev> = events.borrow().clone();
    h.summary.degraded_reads_raced += *degraded_reads.borrow();
    if let Some(context) = read_err.borrow_mut().take() {
        return Err(h.fail(context));
    }

    // Untouched-victim oracle, first check — BEFORE the cut (and before any
    // intentional stand-in corruption for Absent disks).
    for (v, dev, snap) in &at_failure {
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "a write reached the degraded member {:?} during the degraded window \
             (volatile cache non-empty at the cut)",
            v.disk
        );
        ensure!(
            h,
            dev.durable_snapshot() == *snap,
            "the degraded member {:?}'s durable image changed during the degraded window",
            v.disk
        );
    }

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // For every Absent data victim, corrupt its durable bytes BEFORE reopen
    // and recovery: proves `recover()` reconstructs from survivors rather than
    // reading the stand-in placeholder.
    for v in &victims {
        if v.absent
            && let DiskRef::Data(i) = v.disk
        {
            let len = h.geo.data_lens[i as usize];
            h.rig.data[i as usize].corrupt_durable(0, len, &mut erng);
        }
    }

    // Reassemble via declarative `DataSlotSpec::{failed, absent}` /
    // `ParitySlotSpec::failed` (zero backing handles passed to `ArrayCore` for
    // `Failed` or `Absent` victims; parity is authoritative).
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let failed_data_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Data(i) if !v.absent => Some(i as usize),
            _ => None,
        })
        .collect();
    let absent_data_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Data(i) if v.absent => Some(i as usize),
            _ => None,
        })
        .collect();
    let failed_par_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Parity(j) => Some(j as usize),
            _ => None,
        })
        .collect();
    let g = h.geo.clone();
    let seed = h.seed;
    let fail_d = failed_data_indices.clone();
    let abs_d = absent_data_indices.clone();
    let fail_p = failed_par_indices.clone();
    let rig = h
        .drive(
            async move {
                reopen_rig_with_degraded(&g, data, parity, intents, &fail_d, &abs_d, &fail_p).await
            },
            "degraded-crash reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let mut armed_failed_eio_before: Vec<(usize, u64)> = Vec::new();
    for v in &victims {
        if v.bad_sector_on_recover
            && let DiskRef::Data(i) = v.disk
        {
            let idx = i as usize;
            armed_failed_eio_before.push((idx, h.rig.data[idx].fault_fires().fatal_eio));
            h.rig.data[idx].set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
            h.summary.failed_data_eio_recoveries += 1;
        }
    }

    let core = h.rig.core.clone();
    let rec_report = h
        .drive(
            async move { core.recover().await.map_err(|e| e.to_string()) },
            "degraded-crash recover",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    ensure!(
        h,
        rec_report.unrecoverable_bytes == 0,
        "within-tolerance degraded recovery (victims={} <= P={}) reported unrecoverable bytes: {:?}",
        victims.len(),
        n_par,
        rec_report
    );

    // Clear armed read-faults and confirm `recover()` never issued a read to
    // any `Failed` data disk (parity is authoritative).
    for (idx, before) in armed_failed_eio_before {
        ensure!(
            h,
            h.rig.data[idx].fault_fires().fatal_eio == before,
            "recover() read from Failed data[{idx}] instead of reconstructing from parity"
        );
        h.rig.data[idx].clear_faults();
    }

    // Standard crash oracle on the surviving writers.
    if has_data_victim {
        // Every lane completed and was flushed before the cut.
        for l in lanes.iter() {
            h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                .copy_from_slice(&l.payload);
        }
        if let Some((v, off, pay)) = extra_dirty_lane {
            h.shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
        }
    } else {
        let committed_set = committed(&events, &lanes);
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
                "degraded post-recovery reads",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        for (k, l) in lanes.iter().enumerate() {
            let got = &read_back[k];
            let baseline =
                &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
            if committed_set.contains(&k) {
                ensure!(
                    h,
                    got == &l.payload,
                    "committed lane {k} lost (vdev {}, off {}) in the degraded window",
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
                        "lane {k} sector {s} holds a third value (degraded window)"
                    );
                }
            }
            h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
        }
    }

    // Shadow-exact reads while STILL degraded: every Failed / Absent data vdev
    // is served by reconstruction over the parity recovery just rebuilt.
    h.verify_shadow("degraded post-recovery read-back")?;

    // Settle on surviving parity disks.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded post-crash settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    // F11: Unconditional raw survivor parity audit using `h.shadow` as ground
    // truth — runs even when one or more data disks are `Absent` (and hold no
    // backing handle in `ArrayCore`).
    let live: Vec<usize> = (0..n_par)
        .filter(|&j| !victims.iter().any(|v| v.disk == DiskRef::Parity(j as u32)))
        .collect();
    let shadow_refs: Vec<&[u8]> = h.shadow.iter().map(Vec::as_slice).collect();
    testkit::check_parity_against_images(
        &shadow_refs,
        &h.rig.parity,
        h.rig.core.io_align(),
        h.geo.n_parity,
        Some(&live),
    )
    .map_err(|e| {
        h.fail(format!(
            "degraded post-recovery audit (survivors, shadow): write hole — {e}"
        ))
    })?;

    // Untouched-victim oracle, final check (for all non-Absent victims).
    for (v, dev, snap) in &at_failure {
        if v.absent {
            continue;
        }
        ensure!(
            h,
            dev.durable_snapshot() == *snap,
            "the failed member {:?}'s durable image changed across reopen/recovery",
            v.disk
        );
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "a write reached the failed member {:?} during reopen/recovery",
            v.disk
        );
    }

    // Replace + rebuild every victim sequentially back to all-healthy.
    for (slot, v) in victims.iter().enumerate() {
        let label = if slot == 0 {
            format!("dg-spare-{phase_no}")
        } else {
            format!("dg-spare-{phase_no}-{slot}")
        };
        let mid_ci = if matches!(v.disk, DiskRef::Parity(_)) && erng.random_bool(0.5) {
            Some(if erng.random_bool(0.35) { 0 } else { 1000 })
        } else {
            None
        };
        replace_and_rebuild_victim(h, v.disk, &label, mid_ci)?;
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded-crash post-rebuild settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("degraded-crash post-rebuild audit")?;

    // Periodically verify `> P` missing unrecoverable-byte accounting on a
    // lightweight scratch rig matching this seed's geometry.
    if erng.random_bool(0.65) {
        beyond_tolerance_scratch_check(h)?;
    }
    Ok(())
}
