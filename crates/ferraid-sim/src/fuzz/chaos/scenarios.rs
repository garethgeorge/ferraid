use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentError;
use rand::Rng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;
use crate::testkit;
use crate::{FaultAction, OpKind, RunOutcome, SimDev, substream};

use crate::fuzz::geometry::{reopen_rig, reopen_rig_with_degraded};
use crate::fuzz::harness::{Ev, Harness, committed, ensure, plan_lanes};
use crate::fuzz::phases::crash_fault_corrupt::{ClearIdleCounters, spawn_clear_idle_task};
use crate::fuzz::phases::degraded::{replace_and_rebuild_victim, victim_simdev};
use crate::fuzz::types::{Failure, FuzzConfig};

pub(super) fn chaos_fault_storm_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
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

    // Snapshot fault counters across all disks so we accurately tally fires.
    let before_fires: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    // Queue a burst of transient EIOs on one parity disk (directly stressing
    // #8.1A alongside `clear_idle`) and a straggler DelaySteps on another disk.
    let storm_par = crng.random_range(0..h.rig.parity.len());
    let burst = crng.random_range(2..=4usize);
    for _ in 0..burst {
        let op = if crng.random_bool(0.7) {
            OpKind::Write
        } else {
            OpKind::Read
        };
        h.rig.parity[storm_par].push_fault(op, FaultAction::ErrIo { transient: true });
    }
    let slow_data = crng.random_range(0..h.rig.data.len());
    let delay = crng.random_range(1..=4u32);
    h.rig.data[slow_data].set_fault_all(OpKind::Write, FaultAction::DelaySteps(delay));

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

    // Concurrent `clear_idle` + concurrent `scrub_step` (tolerating transient
    // scrub errors from the storm).
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-ci-{phase_no}")),
        ci_counters.clone(),
    );
    let scrub_err: Rc<RefCell<Option<(bool, String)>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let serr = scrub_err.clone();
        let step_bytes = 2 * h.geo.step_unit;
        h.exe.spawn(async move {
            for _ in 0..8 {
                match core.scrub_step(step_bytes).await {
                    Ok(r) if r.progress.done => break,
                    Ok(_) => yield_now().await,
                    Err(e) => {
                        let is_io = matches!(
                            e,
                            ArrayError::Dev(_) | ArrayError::Intent(IntentError::Dev(_))
                        );
                        if !is_io {
                            let mut slot = serr.borrow_mut();
                            if slot.is_none() {
                                *slot = Some((is_io, e.to_string()));
                            }
                            break;
                        }
                        yield_now().await;
                    }
                }
            }
        });
    }

    let cut = crng.random_range(20..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_allowing_io_err(h, "chaos_fault_storm")?;
    if let Some((_, msg)) = scrub_err.borrow_mut().take() {
        return Err(h.fail(format!("chaos_fault_storm: scrub unexpected error: {msg}")));
    }

    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    let events: Vec<Ev> = events.borrow().clone();
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "chaos storm reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos storm recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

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
                        .map_err(|e| format!("chaos storm read: {e}"))?;
                    out.push(filled.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos storm post-recovery reads",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos storm committed lane {k} lost (vdev {}, off {})",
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
                    "chaos storm lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos storm settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("chaos storm post-recovery audit")
}

pub(super) fn chaos_mid_rebuild_parity_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let j = crng.random_range(0..h.rig.parity.len());
    let target = DiskRef::Parity(j as u32);
    h.rig.parity[j].kill();
    h.rig.core.fail_disk(target);

    let spare_len = h.geo.parity_dev_len(h.pcover());
    let spare = SimDev::with_atomic_unit(
        spare_len,
        h.geo.parity_au[j],
        substream(h.seed, &format!("chaos-spare-{phase_no}-0")),
    );
    let (g, pcover) = (h.geo.clone(), h.pcover());
    let sp_int = SimDev::new(
        g.intent_dev_len(pcover),
        substream(h.seed, &format!("chaos-spare-int-{phase_no}-0")),
    );
    let sp_int_c = sp_int.clone();
    let log = h
        .drive(
            async move { g.create_intent(&sp_int_c, pcover, true).await },
            "chaos parity spare intent",
        )?
        .map_err(|context| h.fail(context))?;
    h.rig
        .core
        .replace_parity_disk(j, spare.clone(), log)
        .map_err(|e| h.fail(format!("chaos parity replace: {e}")))?;
    h.rig.parity[j] = spare;
    h.rig.intents[j] = sp_int;

    // Race partial parity rebuild against live writers + `clear_idle`, then cut.
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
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
    {
        let core = h.rig.core.clone();
        let step_bytes = 2 * h.geo.step_unit;
        h.exe.spawn(async move {
            loop {
                match core.parity_sync_step(step_bytes).await {
                    Ok(p) if p.progress.done => break,
                    Ok(_) => yield_now().await,
                    Err(_) => break,
                }
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-rb-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let cut = crng.random_range(15..500u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_checked(h, "chaos_mid_rebuild_parity")?;

    let events: Vec<Ev> = events.borrow().clone();
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "chaos mid-rebuild reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos mid-rebuild recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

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
                        .map_err(|e| format!("chaos mid-rebuild read: {e}"))?;
                    out.push(filled.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos mid-rebuild reads",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos mid-rebuild committed lane {k} lost"
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "chaos mid-rebuild lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos mid-rebuild settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("chaos mid-rebuild parity audit")
}

pub(super) fn chaos_cascaded_rebuild_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let fail_self = n_par < 2 || crng.random_bool(0.5);

    if fail_self {
        // Sub-arm A: fail the rebuilding spare mid-rebuild (#8.9) — verify
        // `rebuild_step` aborts, never promotes to Healthy, and a second spare
        // cleanly completes the rebuild.
        let vi = crng.random_range(0..n_data + n_par);
        let target = if vi < n_data {
            DiskRef::Data(vi as u32)
        } else {
            DiskRef::Parity((vi - n_data) as u32)
        };
        victim_simdev(&h.rig, target).kill();
        h.rig.core.fail_disk(target);

        let (spare_len, spare_au) = match target {
            DiskRef::Data(i) => (h.geo.data_lens[i as usize], h.geo.data_au[i as usize]),
            DiskRef::Parity(j) => (
                h.geo.parity_dev_len(h.pcover()),
                h.geo.parity_au[j as usize],
            ),
        };
        let spare1 = SimDev::with_atomic_unit(
            spare_len,
            spare_au,
            substream(h.seed, &format!("chaos-spare-{phase_no}-a1")),
        );
        match target {
            DiskRef::Data(i) => {
                h.rig
                    .core
                    .replace_data_disk(i as usize, spare1.clone())
                    .map_err(|e| h.fail(format!("chaos replace1: {e}")))?;
                h.rig.data[i as usize] = spare1;
            }
            DiskRef::Parity(j) => {
                let (g, pcover) = (h.geo.clone(), h.pcover());
                let sp_int = SimDev::new(
                    g.intent_dev_len(pcover),
                    substream(h.seed, &format!("chaos-spare-int-{phase_no}-a1")),
                );
                let sp_int_c = sp_int.clone();
                let log = h
                    .drive(
                        async move { g.create_intent(&sp_int_c, pcover, true).await },
                        "chaos spare1 intent",
                    )?
                    .map_err(|context| h.fail(context))?;
                h.rig
                    .core
                    .replace_parity_disk(j as usize, spare1.clone(), log)
                    .map_err(|e| h.fail(format!("chaos replace1: {e}")))?;
                h.rig.parity[j as usize] = spare1;
                h.rig.intents[j as usize] = sp_int;
            }
        }

        let core = h.rig.core.clone();
        let step_unit = h.geo.step_unit;
        let step1_done = h
            .drive(
                async move {
                    match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(2 * step_unit)
                            .await
                            .map(|r| r.progress.done)
                            .map_err(|e| e.to_string()),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(2 * step_unit)
                            .await
                            .map(|r| r.progress.done)
                            .map_err(|e| e.to_string()),
                    }
                },
                "chaos self-fail step1",
            )?
            .map_err(|context| h.fail(context))?;
        if !step1_done {
            h.rig.core.fail_disk(target);
            let core = h.rig.core.clone();
            let aborted = h.drive(
                async move {
                    for _ in 0..8 {
                        let res = match target {
                            DiskRef::Data(_) => core
                                .data_rebuild_step(8 * step_unit)
                                .await
                                .map(|r| r.progress.done),
                            DiskRef::Parity(_) => core
                                .parity_sync_step(8 * step_unit)
                                .await
                                .map(|r| r.progress.done),
                        };
                        match res {
                            Ok(true) => return false,
                            Ok(false) => {}
                            Err(_) => return true,
                        }
                    }
                    false
                },
                "chaos self-fail abort check",
            )?;
            ensure!(
                h,
                aborted,
                "chaos mid-rebuild fail_disk({target:?}) did not abort rebuild/sync step"
            );
            ensure!(
                h,
                h.rig.core.health().contains(&(target, DiskHealth::Failed)),
                "chaos mid-rebuild failed target {target:?} was promoted away from Failed"
            );
            replace_and_rebuild_victim(h, target, &format!("chaos-spare-{phase_no}-a2"), None)?;
        }
        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| e.to_string()) },
            "chaos self-fail settle",
        )?
        .map_err(|context| h.fail(context))?;
        return h.audit_durable("chaos self-fail post-rebuild audit");
    }

    // Sub-arm B (P >= 2): replace parity victim v1 -> step partway -> fail a
    // second distinct member v2 mid-rebuild -> run live surviving writes +
    // `clear_idle` -> power cut -> reopen with v2 re-failed -> recover ->
    // replace & rebuild v2 -> full audit.
    let v1_idx = crng.random_range(0..n_par);
    let v1 = DiskRef::Parity(v1_idx as u32);
    let mut others: Vec<DiskRef> = (0..n_data)
        .map(|i| DiskRef::Data(i as u32))
        .chain(
            (0..n_par)
                .filter(|&j| j != v1_idx)
                .map(|j| DiskRef::Parity(j as u32)),
        )
        .collect();
    others.shuffle(crng);
    let v2 = others[0];

    h.rig.parity[v1_idx].kill();
    h.rig.core.fail_disk(v1);
    let spare_len = h.geo.parity_dev_len(h.pcover());
    let spare1 = SimDev::with_atomic_unit(
        spare_len,
        h.geo.parity_au[v1_idx],
        substream(h.seed, &format!("chaos-spare-{phase_no}-b1")),
    );
    let (g, pcover) = (h.geo.clone(), h.pcover());
    let sp_int = SimDev::new(
        g.intent_dev_len(pcover),
        substream(h.seed, &format!("chaos-spare-int-{phase_no}-b1")),
    );
    let sp_int_c = sp_int.clone();
    let log = h
        .drive(
            async move { g.create_intent(&sp_int_c, pcover, true).await },
            "chaos b1 intent",
        )?
        .map_err(|context| h.fail(context))?;
    h.rig
        .core
        .replace_parity_disk(v1_idx, spare1.clone(), log)
        .map_err(|e| h.fail(format!("chaos b1 replace: {e}")))?;
    h.rig.parity[v1_idx] = spare1;
    h.rig.intents[v1_idx] = sp_int;

    // Step v1 partway, then fail v2 mid-rebuild.
    let core = h.rig.core.clone();
    let step_bytes = 2 * h.geo.step_unit;
    let _ = h
        .drive(
            async move {
                core.parity_sync_step(step_bytes)
                    .await
                    .map_err(|e| e.to_string())
            },
            "chaos b1 step",
        )?
        .map_err(|context| h.fail(context))?;
    h.rig.core.fail_disk(v2);

    // Run surviving writers + `clear_idle`, then power-cut mid-flight.
    h.epoch += 1;
    let mut lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    if let DiskRef::Data(i) = v2 {
        lanes.retain(|l| l.vdev != i as usize);
    }
    let lanes = Rc::new(lanes);
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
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
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-b-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let v2_is_data = matches!(v2, DiskRef::Data(_));
    let cut = crng.random_range(15..600u64);
    if v2_is_data {
        let out = h.exe.run_until(|| false, 10_000_000);
        ensure!(
            h,
            matches!(out, RunOutcome::Stalled),
            "chaos cascade degraded-data workload stalled/budget ({out:?})"
        );
        let core = h.rig.core.clone();
        h.drive(
            async move { core.flush_all().await.map_err(|e| e.to_string()) },
            "chaos cascade flush_all",
        )?
        .map_err(|context| h.fail(context))?;
    } else {
        let cut_outcome = h.exe.run_until(|| false, cut);
        if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
            h.summary.cut_in_flight += 1;
        }
    }
    ci_counters.fold_into_checked(h, "chaos_cascaded_rebuild")?;
    let events: Vec<Ev> = events.borrow().clone();

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reopen:
    // - If `v2` is a `Data` disk, `v1` (partially rebuilt parity spare) was
    //   never promoted before the cut and `v2` is `Failed`, so reopen with
    //   both `v1` and `v2` Failed (surviving healthy parity in `P >= 2`
    //   covers `v2`).
    // - If `v2` is a `Parity` disk, all data disks are healthy, so `v1`'s
    //   all-dirty parity spare is recovered in full from healthy data while
    //   `v2` stays Failed.
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let (failed_data, failed_parity) = match v2 {
        DiskRef::Data(d_idx) => (vec![d_idx as usize], vec![v1_idx]),
        DiskRef::Parity(p_idx) => (Vec::new(), vec![p_idx as usize]),
    };
    let rig = h
        .drive(
            async move {
                reopen_rig_with_degraded(
                    &g,
                    data,
                    parity,
                    intents,
                    &failed_data,
                    &[],
                    &failed_parity,
                )
                .await
            },
            "chaos cascade reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos cascade recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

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
                        .map_err(|e| format!("chaos cascade read: {e}"))?;
                    out.push(filled.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos cascade reads",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos cascade committed lane {k} lost"
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "chaos cascade lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }
    h.verify_shadow("chaos cascade degraded read-back")?;

    // Replace + rebuild failed victim(s) to restore full health and verify full audit.
    if v2_is_data {
        replace_and_rebuild_victim(h, v1, &format!("chaos-spare-{phase_no}-b1r"), None)?;
    }
    replace_and_rebuild_victim(h, v2, &format!("chaos-spare-{phase_no}-b2"), None)?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos cascade settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("chaos cascade final audit")
}

/// Chaos scenario 3: adversarial `power_cut_reordered` during active
/// concurrent writes + `clear_idle`. Selectively persists newer un-flushed
/// `ack_seq` sectors while dropping older ones, directly hunting flush-watermark
/// and intent-before-data ordering bugs under the full block-contract oracle.
pub(super) fn chaos_reordered_cache_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.reordered_cache_cuts += 1;
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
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
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-reord-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let cut = crng.random_range(15..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_checked(h, "chaos_reordered_cache")?;
    let events: Vec<Ev> = events.borrow().clone();

    let mut cut_rng = substream(h.seed, &format!("chaos-reord-cut-{phase_no}"));
    for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
        d.power_cut_reordered(&mut cut_rng);
    }
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "reordered-cache reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "reordered-cache recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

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
                        .map_err(|e| format!("reordered-cache read: {e}"))?;
                    out.push(filled.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "reordered-cache post-recovery reads",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "reordered-cache committed lane {k} lost (vdev {}, off {})",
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
                    "reordered-cache lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "reordered-cache settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("reordered-cache post-recovery audit")
}

/// Chaos scenario 4: `PhantomWrite` and `MisdirectedWrite` blast-radius
/// verification.
///
/// 1. Parity-side `PhantomWrite` or `MisdirectedWrite` (armed after priming
///    the target region's intent bit so the fault hits parity data, not the
///    intent log) MUST be detected and healed by `scrub` with zero data-disk
///    modification.
/// 2. Data-side `PhantomWrite` MUST be adopted cleanly into parity by `scrub`
///    without panicking, leaking stripe locks, or corrupting unrelated stripes.
pub(super) fn chaos_phantom_misdirected_scenario(
    h: &mut Harness,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let mut prng = substream(seed, &format!("chaos-pm-{phase_no}"));

    // --- Part 1: parity-side PhantomWrite or MisdirectedWrite ---
    let j = prng.random_range(0..h.rig.parity.len());
    let v = prng.random_range(0..h.geo.data_lens.len());
    let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
    let len = align;
    let vlen = h.geo.data_lens[v];
    let n_slots = vlen / align;
    let off = prng.random_range(0..n_slots) * align;

    // Prime the region's intent bit dirty so the next write hits parity data
    // directly without an intervening intent-log write.
    let mut prime_pay: Vec<u8> = (0..len as usize).map(|_| prng.random::<u8>()).collect();
    if prime_pay == h.shadow[v][off as usize..off as usize + len as usize] {
        prime_pay[0] ^= 0xFF;
    }
    {
        let core = h.rig.core.clone();
        let p = prime_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(v, off, &buf).await.map_err(|e| e.to_string())
            },
            "phantom/misdirected prime write",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    h.shadow[v][off as usize..off as usize + len as usize].copy_from_slice(&prime_pay);

    let use_misdirected = prng.random_bool(0.5);
    let action = if use_misdirected {
        let pc = h.rig.core.parity_cover();
        let g = h.geo.step_unit;
        let par_align = align.max(h.rig.parity[j].atomic_unit() as u64);
        let target_off = if pc > g {
            let cur_g = off / g;
            let ng = pc.div_ceil(g);
            let other_g = (cur_g + prng.random_range(1..ng)) % ng;
            let max_start = pc.saturating_sub(len);
            (other_g * g).min(max_start - (max_start % par_align))
        } else {
            let slots = (pc / par_align).max(1);
            let cur_s = off / par_align;
            let other_s = (cur_s + 1) % slots;
            other_s * par_align
        };
        FaultAction::MisdirectedWrite { target_off }
    } else {
        FaultAction::PhantomWrite
    };

    let pc = h.rig.core.parity_cover();
    let g = h.geo.step_unit;
    let before = h.rig.parity[j].fault_fires();
    let before_target = if let FaultAction::MisdirectedWrite { target_off } = action
        && pc > g
        && (target_off / g) != (off / g)
    {
        let snap = h.rig.parity[j].durable_snapshot();
        Some((
            target_off,
            snap[target_off as usize..target_off as usize + len as usize].to_vec(),
        ))
    } else {
        None
    };
    h.rig.parity[j].push_fault(OpKind::Write, action);

    let mut pay2: Vec<u8> = (0..len as usize).map(|_| prng.random::<u8>()).collect();
    if pay2 == prime_pay {
        pay2[0] ^= 0xFF;
    }
    {
        let core = h.rig.core.clone();
        let p = pay2.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(v, off, &buf).await.map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "parity phantom/misdirected write+settle",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    h.shadow[v][off as usize..off as usize + len as usize].copy_from_slice(&pay2);

    let after = h.rig.parity[j].fault_fires();
    if let Some((target_off, ref tb)) = before_target {
        let snap = h.rig.parity[j].durable_snapshot();
        let after_target = &snap[target_off as usize..target_off as usize + len as usize];
        ensure!(
            h,
            after_target != tb.as_slice(),
            "misdirected parity write at {target_off} left identical bytes"
        );
    }
    let fired = if use_misdirected {
        let d = after.misdirected_write - before.misdirected_write;
        h.summary.misdirected_write_fires += d;
        d
    } else {
        let d = after.phantom_write - before.phantom_write;
        h.summary.phantom_write_fires += d;
        d
    };
    h.rig.parity[j].clear_faults();
    ensure!(
        h,
        fired >= 1,
        "parity phantom/misdirected fault ({action:?}) never fired"
    );

    let data_before: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let core = h.rig.core.clone();
    let g = h.geo.step_unit;
    let report = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(g).await.map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "parity phantom/misdirected scrub",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    // F12: A MisdirectedWrite landing in a distinct step_unit chunk leaves `off` stale
    // AND corrupts `target_off`, so scrub MUST repair at least 2 parity chunks.
    let pc = h.rig.core.parity_cover();
    let expected_repaired = if let FaultAction::MisdirectedWrite { target_off } = action
        && pc > g
        && (target_off / g) != (off / g)
    {
        2
    } else {
        1
    };
    ensure!(
        h,
        report.repaired_parity >= expected_repaired,
        "scrub repaired {} chunks (expected >= {expected_repaired}) for parity {action:?}: {report:?}",
        report.repaired_parity
    );
    h.audit_durable("parity phantom/misdirected post-scrub audit")?;
    let data_after: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    ensure!(
        h,
        data_before == data_after,
        "scrub modified data disks while healing parity {action:?}"
    );
    h.verify_shadow("parity phantom/misdirected post-scrub shadow")?;

    // --- Part 2: data-side PhantomWrite ---
    let dv = crng.random_range(0..h.geo.data_lens.len());
    let d_align = h.rig.core.vdev_io_align(dv).unwrap_or(512) as u64;
    let d_len = d_align;
    let d_slots = h.geo.data_lens[dv] / d_align;
    let d_off = prng.random_range(0..d_slots) * d_align;
    let d_pay: Vec<u8> = h.shadow[dv][d_off as usize..d_off as usize + d_len as usize]
        .iter()
        .map(|&b| b ^ 0x5A)
        .collect();

    let d_before = h.rig.data[dv].fault_fires();
    h.rig.data[dv].push_fault(OpKind::Write, FaultAction::PhantomWrite);
    {
        let core = h.rig.core.clone();
        let p = d_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(dv, d_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "data phantom write+settle",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    let d_fired = h.rig.data[dv].fault_fires().phantom_write - d_before.phantom_write;
    h.rig.data[dv].clear_faults();
    ensure!(h, d_fired >= 1, "data-side PhantomWrite never fired");
    h.summary.phantom_write_fires += d_fired;

    // Scrub must adopt the retained old data bytes cleanly into parity without
    // panicking, leaking stripe locks, or corrupting unrelated stripes.
    let core = h.rig.core.clone();
    let scrub_bytes = 16 * h.geo.step_unit;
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
            "data phantom scrub",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    ensure!(
        h,
        report.repaired_parity >= 1,
        "scrub failed to adopt data-side PhantomWrite into parity: {report:?}"
    );
    h.audit_durable("data phantom post-scrub audit")?;
    h.verify_shadow("data phantom post-scrub shadow")?;

    // Follow-up normal write on the same stripe proves no stripe lock leaked.
    {
        let core = h.rig.core.clone();
        let p = d_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(dv, d_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "data phantom post-scrub lock-leak probe",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    h.shadow[dv][d_off as usize..d_off as usize + d_len as usize].copy_from_slice(&d_pay);
    h.audit_durable("data phantom post-probe audit")?;
    h.summary.phantom_misdirected_scrubs += 1;
    Ok(())
}
