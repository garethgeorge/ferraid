use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, DiskHealth};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;
use crate::{RunOutcome, SimDev, substream};

use crate::fuzz::harness::{Harness, ensure, plan_lanes};
use crate::fuzz::types::{Failure, FuzzConfig};

/// Shared async task completion slot used by concurrent fuzz scenarios.
pub(super) type TaskSlot<T> = Rc<RefCell<Option<Result<T, String>>>>;

/// Helper: read `dev_writes` for `target` from `ArrayCore::disk_metrics()`.
pub(super) fn disk_dev_writes(core: &ArrayCore<SimDev>, target: DiskRef) -> u64 {
    core.disk_metrics()
        .into_iter()
        .find(|(d, _)| *d == target)
        .map(|(_, m)| m.dev_writes)
        .unwrap_or(0)
}

/// Probe `RangeLockTable` liveness at specific granule indices right after a
/// cooperative mid-sweep cancel (`cancel_verify` / `cancel_scrub` /
/// `cancel_rebuild`): writes to a healthy covering vdev (or issues a locked
/// degraded read on `exclude_vdev` when no other disk covers that granule, e.g.
/// `N = 1` or a ragged deep disk). Any leaked stripe lock stalls `h.drive`.
pub(super) fn probe_granule_locks(
    h: &mut Harness,
    granules: &[u64],
    exclude_vdev: Option<usize>,
    rng: &mut ChaCha8Rng,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let total_granules = h.rig.core.parity_cover().div_ceil(h.geo.granule);
    let mut seen: Vec<u64> = Vec::with_capacity(granules.len());
    for &g_idx in granules {
        if g_idx >= total_granules || seen.contains(&g_idx) {
            continue;
        }
        seen.push(g_idx);
        let off = g_idx * h.geo.granule;
        let healthy_v = (0..h.geo.data_lens.len()).find(|&v| {
            exclude_vdev != Some(v)
                && h.geo.data_lens[v] > off
                && h.rig.core.data_health(v) == Some(DiskHealth::Healthy)
        });
        if let Some(v) = healthy_v {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let len = align.min(h.geo.data_lens[v] - off) as usize;
            let pay: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            let core = h.rig.core.clone();
            let p = pay.clone();
            h.drive(
                async move {
                    let mut buf = AlignedBuf::new(p.len());
                    buf.as_mut_slice().copy_from_slice(&p);
                    core.write(v, off, &buf).await.map_err(|e| e.to_string())
                },
                what,
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
            h.shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
        } else if let Some(v) = exclude_vdev
            && h.geo.data_lens[v] > off
        {
            // Degraded read acquires `self.locks.lock(g_idx..g_idx + 1)` too.
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let len = align.min(h.geo.data_lens[v] - off) as usize;
            let expected = h.shadow[v][off as usize..off as usize + len].to_vec();
            let core = h.rig.core.clone();
            let got = h
                .drive(
                    async move {
                        let mut buf = AlignedBuf::new(len);
                        core.read(v, off, &mut buf)
                            .await
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>(buf.as_slice().to_vec())
                    },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            ensure!(
                h,
                got == expected,
                "{what}: degraded lock-probe read of vdev {v} granule {g_idx} mismatched shadow"
            );
        }
    }
    Ok(())
}

/// Plain writes + flushes, then settle (commits everything). A seeded ~25%
/// of these phases additionally run a full scrub CONCURRENTLY with the
/// writer lanes (the scrub-vs-live-RMW stripe-lock interaction). On the
/// remaining phases, a dedicated substream (`wl-verify-cancel-{epoch}`)
/// additionally exercises concurrent read-only `verify_step` (asserting
/// `mismatched_granules == 0`) and mid-sweep cooperative `cancel_verify` /
/// `cancel_scrub` alongside active disjoint-lane writers with lock-leak
/// probes at the exact cancelled granules.
///
/// Why the existing oracles stay valid with the scrub/verify in the mix: every
/// phase exits through a settle (or scrub-done flush) + `audit_durable`, so
/// a workload phase always *starts* with the live view a consistent codeword
/// everywhere, and each `ArrayCore::write` preserves live consistency under
/// its stripe lock. `scrub_step` and `verify_step` inspect each granule under
/// that same lock, so they can only ever observe a consistent live codeword —
/// `scrub_step` repairs nothing and `verify_step` reports zero mismatches,
/// leaving the shadow, the durable data images, and `audit_durable`'s
/// expectations untouched. Cooperative `cancel_verify` / `cancel_scrub` resets
/// the cursor cleanly so no stale cursor leaks into later phases.
///
/// Determinism note: the sub-branch draws come from dedicated substreams
/// (`wl-scrub-{epoch}` and `wl-verify-cancel-{epoch}`), NOT `phase_rng`, so
/// every existing consumer's draw sequence is unperturbed.
pub(in crate::fuzz) fn workload_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.workloads += 1;
    h.epoch += 1;
    let lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    let concurrent_scrub = {
        let mut rng = substream(h.seed, &format!("wl-scrub-{}", h.epoch));
        rng.random_bool(0.25)
    };
    let core = h.rig.core.clone();
    let payloads: Vec<(usize, u64, Vec<u8>)> = lanes
        .iter()
        .map(|l| (l.vdev, l.off, l.payload.clone()))
        .collect();

    if concurrent_scrub {
        // Writers and a scrub-to-completion task run concurrently; the
        // settle happens only after BOTH finish (settle requires quiescence).
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let wres = wres.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                for (vdev, off, pay) in &payloads {
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(*vdev, *off, &buf).await {
                        out = Err(format!("write: {e}"));
                        break;
                    }
                }
                *wres.borrow_mut() = Some(out);
            });
        }
        let sres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let sres = sres.clone();
            h.exe.spawn(async move {
                let out = loop {
                    match core.scrub_step(4).await {
                        Ok(r) if r.progress.done => break Ok(r.repaired_parity),
                        Ok(_) => {}
                        Err(e) => break Err(format!("concurrent scrub: {e}")),
                    }
                };
                *sres.borrow_mut() = Some(out);
            });
        }
        let (w2, s2) = (wres.clone(), sres.clone());
        let out = h.exe.run_until(
            move || w2.borrow().is_some() && s2.borrow().is_some(),
            10_000_000,
        );
        if !matches!(out, RunOutcome::PredicateMet) {
            return Err(h.fail(format!(
                "workload+scrub phase: executor stalled/budget ({out:?})"
            )));
        }
        let werr = wres.borrow_mut().take().unwrap();
        let repaired = sres.borrow_mut().take().unwrap();
        werr.map_err(|context| h.fail(context))?;
        let repaired = repaired.map_err(|context| h.fail(context))?;
        ensure!(
            h,
            repaired == 0,
            "concurrent scrub repaired {repaired} granules in a consistent \
             array (live write hole under the stripe lock)"
        );
        h.summary.workload_scrubs += 1;
        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| format!("settle: {e}")) },
            "workload+scrub settle",
        )?
        .map_err(|context| h.fail(context))?;
        for l in &lanes {
            h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                .copy_from_slice(&l.payload);
        }
        return h.audit_durable("workload settle audit");
    }

    let mut vrng = substream(h.seed, &format!("wl-verify-cancel-{}", h.epoch));
    if vrng.random_bool(0.85) {
        let total_granules = h.rig.core.parity_cover().div_ceil(h.geo.granule);
        let mode = if total_granules >= 2 {
            vrng.random_range(0..3u32)
        } else {
            0
        };
        let payloads = Rc::new(payloads);
        let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
            let core = core.clone();
            let payloads = payloads.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < payloads.len() {
                    let (vdev, off, ref pay) = payloads[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(vdev, off, &buf).await {
                        out = Err(format!("concurrent writer {t}: {e}"));
                        break;
                    }
                    k += 2;
                }
                *slot.borrow_mut() = Some(out);
            });
        }

        match mode {
            0 => {
                // Concurrent clean `verify_step` racing active disjoint-lane writers.
                let batch = vrng.random_range(1..=4u64);
                let vres: TaskSlot<(u64, u64, u64)> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let vres = vres.clone();
                    h.exe.spawn(async move {
                        let out = loop {
                            match core.verify_step(batch).await {
                                Ok(r) if r.progress.done => {
                                    if r.aborted {
                                        break Err("completed verify reported aborted=true".into());
                                    }
                                    break Ok((
                                        r.clean_granules,
                                        r.mismatched_granules,
                                        r.progress.total,
                                    ));
                                }
                                Ok(_) => yield_now().await,
                                Err(e) => break Err(format!("concurrent verify: {e}")),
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
                    "workload+verify phase: executor stalled/budget ({out:?})"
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
                let (clean, mismatched, total) = vres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                ensure!(
                    h,
                    mismatched == 0 && clean == total,
                    "concurrent clean verify saw mismatched={mismatched}, clean={clean}, total={total}"
                );
                ensure!(
                    h,
                    h.rig.core.verify_report().is_none(),
                    "completed verify left verify_report() populated"
                );
                h.summary.verify_runs += 1;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
            }
            1 => {
                // Cooperative mid-sweep `cancel_verify` between step batches alongside writers.
                let b1 = vrng.random_range(1..=(total_granules / 2).max(1));
                let second_step = vrng.random_bool(0.5);
                let pre_cancel_yield = vrng.random_bool(0.5);
                let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let cres = cres.clone();
                    h.exe.spawn(async move {
                        let out = async {
                            let r1 = core
                                .verify_step(b1)
                                .await
                                .map_err(|e| format!("cancel_verify step1: {e}"))?;
                            if r1.progress.done || r1.aborted || r1.mismatched_granules != 0 {
                                return Err(format!("unexpected verify step1 report: {r1:?}"));
                            }
                            let mut expected_cursor = r1.progress.cursor;
                            if second_step && expected_cursor + 1 < total_granules {
                                yield_now().await;
                                let r2 = core
                                    .verify_step(1)
                                    .await
                                    .map_err(|e| format!("cancel_verify step2: {e}"))?;
                                if r2.progress.done || r2.aborted || r2.mismatched_granules != 0 {
                                    return Err(format!("unexpected verify step2 report: {r2:?}"));
                                }
                                expected_cursor = r2.progress.cursor;
                            }
                            if pre_cancel_yield {
                                yield_now().await;
                            }
                            let cancelled = core
                                .cancel_verify()
                                .ok_or_else(|| "cancel_verify returned None".to_string())?;
                            if !cancelled.aborted
                                || cancelled.progress.done
                                || cancelled.progress.cursor != expected_cursor
                                || cancelled.mismatched_granules != 0
                            {
                                return Err(format!("bad cancel_verify report: {cancelled:?}"));
                            }
                            if core.verify_report().is_some() || core.cancel_verify().is_some() {
                                return Err("verify state lingered after cancel_verify".into());
                            }
                            Ok::<u64, String>(cancelled.progress.cursor)
                        }
                        .await;
                        *cres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, c2) = (wres0.clone(), wres1.clone(), cres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && c2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "workload+cancel_verify phase: executor stalled/budget ({out:?})"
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
                let cursor = cres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
                probe_granule_locks(
                    h,
                    &[cursor.saturating_sub(1), cursor],
                    None,
                    &mut vrng,
                    "post-cancel_verify lock probe",
                )?;
                h.summary.cancelled_jobs += 1;
                h.summary.cancel_verify_runs += 1;
            }
            _ => {
                // Cooperative mid-sweep `cancel_scrub` between step batches alongside writers.
                let b1 = vrng.random_range(1..=(total_granules / 2).max(1));
                let second_step = vrng.random_bool(0.5);
                let pre_cancel_yield = vrng.random_bool(0.5);
                let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let cres = cres.clone();
                    h.exe.spawn(async move {
                        let out = async {
                            let r1 = core
                                .scrub_step(b1)
                                .await
                                .map_err(|e| format!("cancel_scrub step1: {e}"))?;
                            if r1.progress.done || r1.aborted || r1.repaired_parity != 0 {
                                return Err(format!("unexpected scrub step1 report: {r1:?}"));
                            }
                            let mut expected_cursor = r1.progress.cursor;
                            if second_step && expected_cursor + 1 < total_granules {
                                yield_now().await;
                                let r2 = core
                                    .scrub_step(1)
                                    .await
                                    .map_err(|e| format!("cancel_scrub step2: {e}"))?;
                                if r2.progress.done || r2.aborted || r2.repaired_parity != 0 {
                                    return Err(format!("unexpected scrub step2 report: {r2:?}"));
                                }
                                expected_cursor = r2.progress.cursor;
                            }
                            if pre_cancel_yield {
                                yield_now().await;
                            }
                            let cancelled = core
                                .cancel_scrub()
                                .ok_or_else(|| "cancel_scrub returned None".to_string())?;
                            if !cancelled.aborted
                                || cancelled.progress.done
                                || cancelled.progress.cursor != expected_cursor
                                || cancelled.repaired_parity != 0
                            {
                                return Err(format!("bad cancel_scrub report: {cancelled:?}"));
                            }
                            if core.scrub_report().is_some() || core.cancel_scrub().is_some() {
                                return Err("scrub state lingered after cancel_scrub".into());
                            }
                            // F10: scrub vs verify mutual-exclusion / independent restart race.
                            let v_part = core
                                .verify_step(1)
                                .await
                                .map_err(|e| format!("post-cancel_scrub verify_step: {e}"))?;
                            if let Some(vc) = core.cancel_verify()
                                && !vc.aborted
                            {
                                return Err(format!("bad post-cancel_scrub verify cancel: {vc:?}"));
                            }
                            if v_part.aborted {
                                return Err(format!("unexpected aborted verify_step: {v_part:?}"));
                            }
                            Ok::<u64, String>(cancelled.progress.cursor)
                        }
                        .await;
                        *cres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, c2) = (wres0.clone(), wres1.clone(), cres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && c2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "workload+cancel_scrub phase: executor stalled/budget ({out:?})"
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
                let cursor = cres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| h.fail(context))?;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
                probe_granule_locks(
                    h,
                    &[cursor.saturating_sub(1), cursor],
                    None,
                    &mut vrng,
                    "post-cancel_scrub lock probe",
                )?;
                h.summary.cancelled_jobs += 1;
                h.summary.cancel_scrub_runs += 1;
                h.summary.scrub_cancel_races += 1;
            }
        }

        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| format!("settle: {e}")) },
            "workload+verify/cancel settle",
        )?
        .map_err(|context| h.fail(context))?;
        return h.audit_durable("workload settle audit");
    }

    let res = h.drive(
        async move {
            for (vdev, off, pay) in &payloads {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(pay);
                core.write(*vdev, *off, &buf)
                    .await
                    .map_err(|e| format!("write: {e}"))?;
            }
            core.settle().await.map_err(|e| format!("settle: {e}"))
        },
        "workload phase",
    )?;
    res.map_err(|context| h.fail(context))?;
    for l in &lanes {
        h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
            .copy_from_slice(&l.payload);
    }
    h.audit_durable("workload settle audit")
}
