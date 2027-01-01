use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentError;
use rand::Rng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;

use crate::dev::MarkovFaultModel;
use crate::exec::yield_now;
use crate::testkit;
use crate::{FaultAction, OpKind, RunOutcome, SimDev, substream};

use crate::fuzz::geometry::{Geometry, reopen_rig, reopen_rig_degraded, reopen_rig_with_degraded};
use crate::fuzz::harness::{Harness, Lane, ensure};
use crate::fuzz::phases::crash_fault_corrupt::{ClearIdleCounters, spawn_clear_idle_task};
use crate::fuzz::phases::degraded::replace_and_rebuild_victim;
use crate::fuzz::types::{Failure, FuzzConfig};

/// Queue a deterministic `MarkovFaultModel` transient error storm on `dev`,
/// guaranteeing at least 1 and at most 6 transient faults are armed so both
/// liveness and progress are ensured.
fn arm_markov_transient_storm(dev: &SimDev, op: OpKind, rng: &mut ChaCha8Rng) -> usize {
    let mut model = MarkovFaultModel::new();
    let mut pushed = 0usize;
    for _ in 0..16 {
        if let Some(act) = model.next_fault(rng, false) {
            dev.push_fault(op, act);
            pushed += 1;
            if pushed >= 6 {
                break;
            }
        }
    }
    if pushed == 0 {
        for _ in 0..64 {
            if let Some(act) = model.next_fault(rng, false) {
                dev.push_fault(op, act);
                pushed += 1;
                break;
            }
        }
    }
    if pushed == 0 {
        dev.push_fault(op, FaultAction::ErrIo { transient: true });
        pushed = 1;
    }
    pushed
}

/// Plan deliberately overlapping wide lanes spanning `1..=2.5` step units (when
/// disk size permits), aligned to each vdev's `vdev_io_align`.
fn plan_overlapping_wide_lanes(
    seed: u64,
    label: &str,
    geo: &Geometry,
    core: &ArrayCore<SimDev>,
    exclude_vdev: Option<usize>,
    count: usize,
) -> Vec<Lane> {
    let mut rng = substream(seed, label);
    let eligible: Vec<usize> = (0..geo.data_lens.len())
        .filter(|&v| exclude_vdev != Some(v))
        .collect();
    if eligible.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Lane> = Vec::with_capacity(count);
    for k in 0..count {
        // Cluster pairs of writes onto the same vdev/stripe to force overlap.
        let vdev = if k > 0 && k % 2 == 1 {
            out[k - 1].vdev
        } else {
            *eligible.choose(&mut rng).unwrap()
        };
        let vlen = geo.data_lens[vdev];
        let align = core.vdev_io_align(vdev).unwrap_or(512) as u64;
        let lo = geo.step_unit.min(vlen);
        let hi = (geo.step_unit * 5 / 2).min(vlen);
        let size = if hi > lo {
            ((rng.random_range(lo..=hi) / align) * align).max(align)
        } else {
            ((lo / align) * align).max(align)
        }
        .min(vlen);
        let max_off = vlen - size;
        let off = if k > 0 && k % 2 == 1 && out[k - 1].vdev == vdev && max_off > 0 {
            // Overlap the previous lane by shifting by +/- align..step_unit.
            let prev = out[k - 1].off;
            let shift = rng.random_range(0..=(geo.step_unit / align)) * align;
            let cand = if prev + shift <= max_off {
                prev + shift
            } else {
                prev.saturating_sub(shift).min(max_off)
            };
            (cand / align) * align
        } else if max_off == 0 {
            0
        } else {
            rng.random_range(0..=(max_off / align)) * align
        };
        let mut prng = substream(seed, &format!("{label}-pay-{k}"));
        let payload: Vec<u8> = (0..size as usize).map(|_| prng.random()).collect();
        out.push(Lane { vdev, off, payload });
    }
    out
}

/// Build per-vdev, per-atomic-unit legal sector candidate sets for overlapping
/// concurrent writes (baseline plus every lane touching that sector).
fn build_legal_sector_sets(h: &Harness, lanes: &[Lane]) -> Vec<Vec<Vec<Vec<u8>>>> {
    let mut legal: Vec<Vec<Vec<Vec<u8>>>> = h
        .geo
        .data_lens
        .iter()
        .enumerate()
        .map(|(v, &vlen)| {
            let au = h.rig.data[v].atomic_unit() as usize;
            let n_sec = vlen as usize / au;
            (0..n_sec)
                .map(|s| vec![h.shadow[v][s * au..(s + 1) * au].to_vec()])
                .collect()
        })
        .collect();
    for l in lanes {
        let au = h.rig.data[l.vdev].atomic_unit() as usize;
        let start = l.off as usize / au;
        let count = l.payload.len() / au;
        for i in 0..count {
            let slice = l.payload[i * au..(i + 1) * au].to_vec();
            let cands = &mut legal[l.vdev][start + i];
            if !cands.contains(&slice) {
                cands.push(slice);
            }
        }
    }
    legal
}

/// Verify every vdev in `check_vdevs` against `legal` sector-by-sector and
/// adopt the recovered bytes into `h.shadow`.
fn verify_and_adopt_legal(
    h: &mut Harness,
    check_vdevs: &[usize],
    legal: &[Vec<Vec<Vec<u8>>>],
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let core = h.rig.core.clone();
    let lens = h.geo.data_lens.clone();
    let step_unit = h.geo.step_unit;
    let vdevs = check_vdevs.to_vec();
    let what_owned = what.to_string();
    let images: Vec<(usize, Vec<u8>)> = h
        .drive(
            async move {
                let mut out = Vec::with_capacity(vdevs.len());
                for v in vdevs {
                    let vlen = lens[v];
                    let mut img = Vec::with_capacity(vlen as usize);
                    let mut off = 0u64;
                    while off < vlen {
                        let chunk = step_unit.min(vlen - off) as usize;
                        let mut buf = MaybeFilled::new_unfilled(chunk);
                        let filled = core
                            .read(v, off, &mut buf)
                            .await
                            .map_err(|e| format!("{what_owned} read vdev {v} off {off}: {e}"))?;
                        img.extend_from_slice(filled.as_slice());
                        off += chunk as u64;
                    }
                    out.push((v, img));
                }
                Ok::<_, String>(out)
            },
            what,
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    for (v, img) in images {
        let au = h.rig.data[v].atomic_unit() as usize;
        for (s, sector) in img.chunks(au).enumerate() {
            ensure!(
                h,
                legal[v][s].iter().any(|c| c.as_slice() == sector),
                "{what}: vdev {v} sector {s} holds a third value outside legal candidate set"
            );
        }
        h.shadow[v] = img;
    }
    Ok(())
}

/// Chaos scenario 5: asymmetric extreme stragglers (`DelaySteps(40..=100)`) +
/// overlapping wide lanes + `clear_idle` + concurrent `scrub` (Stage 1) +
/// degraded `degraded_read` (Stage 2) + `MarkovFaultModel` bursty transient
/// `EAGAIN` storms.
pub(super) fn chaos_straggler_markov_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let mut sm_rng = substream(seed, &format!("chaos-sm-{phase_no}"));

    // --- Stage 1: all-healthy straggler + Markov storm + overlapping wide
    // lanes + clear_idle + concurrent scrub -> power cut -> recover ---
    h.epoch += 1;
    let n_lanes = (cfg.lanes_per_epoch as usize).clamp(6, 12);
    let lanes = Rc::new(plan_overlapping_wide_lanes(
        seed,
        &format!("chaos-sm1-lanes-{phase_no}"),
        &h.geo,
        &h.rig.core,
        None,
        n_lanes,
    ));
    let legal = build_legal_sector_sets(h, &lanes);

    let before_fires: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    let slow_par = sm_rng.random_range(0..h.rig.parity.len());
    let extreme_delay = sm_rng.random_range(40..=100u32);
    h.rig.parity[slow_par].set_fault_all(OpKind::Write, FaultAction::DelaySteps(extreme_delay));

    let storm_is_par = h.rig.parity.len() > 1 && sm_rng.random_bool(0.5);
    let storm_op = if sm_rng.random_bool(0.7) {
        OpKind::Write
    } else {
        OpKind::Read
    };
    if storm_is_par {
        let pj = (slow_par + 1) % h.rig.parity.len();
        arm_markov_transient_storm(&h.rig.parity[pj], storm_op, &mut sm_rng);
    } else {
        let di = sm_rng.random_range(0..h.rig.data.len());
        arm_markov_transient_storm(&h.rig.data[di], storm_op, &mut sm_rng);
    }

    let write_err1: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    for t in 0..3usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let werr = write_err1.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                // F12: Never ignore dropped/fatal writes. Retry transient errors
                // across the Markov burst (<= 6 faults per disk); fail on fatal
                // error or exhausted retries.
                let mut ok = false;
                let mut last_err = None;
                for _ in 0..16 {
                    match core.write(l.vdev, l.off, &buf).await {
                        Ok(()) => {
                            ok = true;
                            break;
                        }
                        Err(e) if matches!(e, ArrayError::Dev(de) if !de.is_fatal()) => {
                            last_err = Some(e.to_string());
                            yield_now().await;
                        }
                        Err(e) => {
                            *werr.borrow_mut() = Some(format!(
                                "straggler-markov stage1 fatal write error vdev {} off {}: {e}",
                                l.vdev, l.off
                            ));
                            return;
                        }
                    }
                }
                if !ok {
                    *werr.borrow_mut() = Some(format!(
                        "straggler-markov stage1 write exhausted retries vdev {} off {}: {:?}",
                        l.vdev, l.off, last_err
                    ));
                    return;
                }
                if k % 2 == 1
                    && let Err(e) = core.flush(l.vdev).await
                {
                    let is_io = matches!(
                        e,
                        ArrayError::Dev(_) | ArrayError::Intent(IntentError::Dev(_))
                    );
                    if !is_io {
                        *werr.borrow_mut() = Some(format!(
                            "straggler-markov stage1 flush unexpected error vdev {}: {e}",
                            l.vdev
                        ));
                        return;
                    }
                }
                k += 3;
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(seed, &format!("chaos-sm1-ci-{phase_no}")),
        ci_counters.clone(),
    );
    let scrub_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let serr = scrub_err.clone();
        let step_bytes = 2 * h.geo.step_unit;
        h.exe.spawn(async move {
            for _ in 0..6 {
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
                                *slot = Some(e.to_string());
                            }
                            break;
                        }
                        yield_now().await;
                    }
                }
            }
        });
    }

    let cut = crng.random_range(120..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_allowing_io_err(h, "straggler-markov stage1")?;
    if let Some(msg) = scrub_err.borrow_mut().take() {
        return Err(h.fail(format!(
            "straggler-markov stage1: scrub unexpected error: {msg}"
        )));
    }
    if let Some(context) = write_err1.borrow_mut().take() {
        return Err(Failure::array(seed, None, context));
    }
    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    if sm_rng.random_bool(0.5) {
        for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
            d.power_cut_reordered(&mut sm_rng);
        }
        h.summary.reordered_cache_cuts += 1;
    } else {
        testkit::power_cut_all(&h.rig);
    }
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "straggler-markov stage1 reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "straggler-markov stage1 recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    let all_vdevs: Vec<usize> = (0..h.geo.data_lens.len()).collect();
    verify_and_adopt_legal(h, &all_vdevs, &legal, "straggler-markov stage1 oracle")?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "straggler-markov stage1 settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("straggler-markov stage1 audit")?;

    // --- Stage 2: degraded straggler + Markov storm + overlapping wide lanes
    // + racing degraded_read + clear_idle ---
    let d_victim = sm_rng.random_range(0..h.geo.data_lens.len());
    let victim_ref = DiskRef::Data(d_victim as u32);
    h.rig.core.fail_disk(victim_ref);

    let before_fires2: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    let slow_delay2 = sm_rng.random_range(40..=100u32);
    h.rig.parity[0].set_fault_all(OpKind::Read, FaultAction::DelaySteps(slow_delay2));
    arm_markov_transient_storm(&h.rig.parity[0], OpKind::Write, &mut sm_rng);
    if h.rig.data.len() > 1 {
        let surv = (d_victim + 1) % h.rig.data.len();
        arm_markov_transient_storm(&h.rig.data[surv], OpKind::Read, &mut sm_rng);
    }

    let lanes2 = Rc::new(plan_overlapping_wide_lanes(
        seed,
        &format!("chaos-sm2-lanes-{phase_no}"),
        &h.geo,
        &h.rig.core,
        Some(d_victim),
        6,
    ));
    let legal2 = build_legal_sector_sets(h, &lanes2);

    let write_err2: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes2 = lanes2.clone();
        let werr = write_err2.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes2.len() {
                let l = &lanes2[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                // F12: Never ignore dropped/fatal writes.
                let mut ok = false;
                let mut last_err = None;
                for _ in 0..16 {
                    match core.write(l.vdev, l.off, &buf).await {
                        Ok(()) => {
                            ok = true;
                            break;
                        }
                        Err(e) if matches!(e, ArrayError::Dev(de) if !de.is_fatal()) => {
                            last_err = Some(e.to_string());
                            yield_now().await;
                        }
                        Err(e) => {
                            *werr.borrow_mut() = Some(format!(
                                "straggler-markov stage2 fatal write error vdev {} off {}: {e}",
                                l.vdev, l.off
                            ));
                            return;
                        }
                    }
                }
                if !ok {
                    *werr.borrow_mut() = Some(format!(
                        "straggler-markov stage2 write exhausted retries vdev {} off {}: {:?}",
                        l.vdev, l.off, last_err
                    ));
                    return;
                }
                k += 2;
            }
        });
    }

    let degraded_reads = Rc::new(RefCell::new(0u64));
    let read_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let vlen = h.geo.data_lens[d_victim];
        let step_unit = h.geo.step_unit;
        let vsteps = h.step_count(vlen);
        let victim_shadow = h.shadow[d_victim].clone();
        let (dr, rerr) = (degraded_reads.clone(), read_err.clone());
        h.exe.spawn(async move {
            for gi in 0..vsteps.min(4) {
                let off = gi * step_unit;
                let len = step_unit.min(vlen - off) as usize;
                let mut buf = MaybeFilled::new_unfilled(len);
                let mut succeeded = false;
                for _ in 0..24 {
                    match core.read(d_victim, off, &mut buf).await {
                        Ok(filled) => {
                            if filled.as_slice() != &victim_shadow[off as usize..off as usize + len]
                            {
                                *rerr.borrow_mut() = Some(format!(
                                    "straggler-markov degraded read vdev {d_victim} off {off} \
                                     diverged from frozen shadow"
                                ));
                                return;
                            }
                            *dr.borrow_mut() += 1;
                            succeeded = true;
                            break;
                        }
                        Err(_) => yield_now().await,
                    }
                }
                if !succeeded {
                    *rerr.borrow_mut() = Some(format!(
                        "straggler-markov degraded read vdev {d_victim} off {off} exhausted retries"
                    ));
                    return;
                }
            }
        });
    }

    let ci_counters2 = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(seed, &format!("chaos-sm2-ci-{phase_no}")),
        ci_counters2.clone(),
    );

    let out = h.exe.run_until(|| false, 10_000_000);
    ensure!(
        h,
        matches!(out, RunOutcome::Stalled),
        "straggler-markov stage2 stalled/budget ({out:?})"
    );
    ci_counters2.fold_into_allowing_io_err(h, "straggler-markov stage2")?;
    if let Some(context) = write_err2.borrow_mut().take() {
        return Err(Failure::array(seed, None, context));
    }
    h.summary.degraded_reads_raced += *degraded_reads.borrow();
    if let Some(context) = read_err.borrow_mut().take() {
        return Err(Failure::array(seed, None, context));
    }
    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires2) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    // Flush surviving data + parity before power cut (standard degraded
    // write-hole discipline since `d_victim` is Failed and parity is
    // authoritative).
    let core = h.rig.core.clone();
    h.drive(
        async move { core.flush_all().await.map_err(|e| e.to_string()) },
        "straggler-markov stage2 flush_all",
    )?
    .map_err(|context| h.fail(context))?;

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move {
                reopen_rig_with_degraded(&g, data, parity, intents, &[d_victim], &[], &[]).await
            },
            "straggler-markov stage2 reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "straggler-markov stage2 recover",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    let survivors: Vec<usize> = (0..h.geo.data_lens.len())
        .filter(|&v| v != d_victim)
        .collect();
    verify_and_adopt_legal(h, &survivors, &legal2, "straggler-markov stage2 oracle")?;
    h.verify_shadow("straggler-markov stage2 degraded shadow")?;

    replace_and_rebuild_victim(h, victim_ref, &format!("chaos-sm-spare-{phase_no}"), None)?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "straggler-markov stage2 settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("straggler-markov stage2 audit")?;

    h.summary.extreme_straggler_runs += 1;
    h.summary.overlapping_lane_runs += 1;
    h.summary.markov_storms += 1;
    Ok(())
}

/// Chaos scenario 6: multi-step chained failure cascade:
/// `fail(d0) -> replace(d0, s1) -> fail(p0) mid-rebuild (when P >= 2) ->
/// power_cut -> degraded start (d0 Absent + dead p0 Failed) -> replace(d0, s2)
/// -> fail spare s2 mid-rebuild -> replace(d0, s3) -> rebuild -> replace p0 ->
/// scrub -> full shadow & parity oracle`.
pub(super) fn chaos_chained_cascade_scenario(
    h: &mut Harness,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let d0_idx = crng.random_range(0..n_data);
    let d0 = DiskRef::Data(d0_idx as u32);
    let fail_p0 = n_par >= 2;
    let p0 = DiskRef::Parity(0);

    // 1. fail(d0)
    h.rig.data[d0_idx].kill();
    h.rig.core.fail_disk(d0);

    // 2. replace(d0, s1) and partially rebuild
    let s1 = SimDev::with_atomic_unit(
        h.geo.data_lens[d0_idx],
        h.geo.data_au[d0_idx],
        substream(seed, &format!("cascade-{phase_no}-s1")),
    );
    h.rig
        .core
        .replace_data_disk(d0_idx, s1.clone())
        .map_err(|e| Failure::array(seed, None, format!("cascade replace s1: {e}")))?;
    h.rig.data[d0_idx] = s1;

    let core = h.rig.core.clone();
    let step_unit = h.geo.step_unit;
    let _ = h
        .drive(
            async move {
                core.data_rebuild_step(step_unit)
                    .await
                    .map_err(|e| e.to_string())
            },
            "cascade s1 partial rebuild",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;

    // 3. fail(p0) mid-rebuild (when P >= 2), plus a flushed surviving write so
    //    degraded-start recovery has genuine dirty work.
    if fail_p0 {
        h.rig.parity[0].kill();
        h.rig.core.fail_disk(p0);
    }
    if n_data >= 2 {
        let d_live = (d0_idx + 1) % n_data;
        let align = h.rig.core.vdev_io_align(d_live).unwrap_or(512) as u64;
        let len = align.min(h.geo.data_lens[d_live]) as usize;
        let pay: Vec<u8> = h.shadow[d_live][..len].iter().map(|&b| b ^ 0x6C).collect();
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(d_live, 0, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.flush(d_live).await.map_err(|e| e.to_string())
            },
            "cascade surviving write+flush",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
        h.shadow[d_live][..len].copy_from_slice(&pay);
    }

    // 4. power_cut -> degraded start (d0 Absent because s1 was only partially
    //    rebuilt; p0 Failed with `None` intent because p0 is physically dead).
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let failed_par: Vec<usize> = if fail_p0 { vec![0] } else { Vec::new() };
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let fp = failed_par.clone();
    let rig = h
        .drive(
            async move { reopen_rig_degraded(&g, data, parity, intents, &fp).await },
            "cascade degraded reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    h.rig.core.mark_absent(d0);

    let core = h.rig.core.clone();
    let rec = h
        .drive(
            async move { core.recover().await.map_err(|e| e.to_string()) },
            "cascade degraded recover",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    ensure!(
        h,
        rec.unrecoverable_bytes == 0,
        "cascade degraded recovery reported unrecoverable bytes: {rec:?}"
    );
    h.verify_shadow("cascade degraded-start read-back")?;

    // 5. replace(d0, s2) -> partial rebuild -> fail spare s2 mid-rebuild!
    let s2 = SimDev::with_atomic_unit(
        h.geo.data_lens[d0_idx],
        h.geo.data_au[d0_idx],
        substream(seed, &format!("cascade-{phase_no}-s2")),
    );
    h.rig
        .core
        .replace_data_disk(d0_idx, s2.clone())
        .map_err(|e| Failure::array(seed, None, format!("cascade replace s2: {e}")))?;
    h.rig.data[d0_idx] = s2;

    let core = h.rig.core.clone();
    let step2 = h
        .drive(
            async move {
                core.data_rebuild_step(step_unit)
                    .await
                    .map_err(|e| e.to_string())
            },
            "cascade s2 partial rebuild",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig.data[d0_idx].kill();
    h.rig.core.fail_disk(d0);
    if !step2.progress.done {
        let core = h.rig.core.clone();
        let aborted = h.drive(
            async move {
                for _ in 0..8 {
                    match core.data_rebuild_step(4 * step_unit).await {
                        Ok(p) if p.progress.done => return false,
                        Ok(_) => {}
                        Err(_) => return true,
                    }
                }
                false
            },
            "cascade s2 fail-spare abort check",
        )?;
        ensure!(
            h,
            aborted,
            "cascade failing spare s2 mid-rebuild did not abort data_rebuild_step"
        );
        ensure!(
            h,
            h.rig.core.health().contains(&(d0, DiskHealth::Failed)),
            "cascade failed spare s2 was promoted away from Failed"
        );
    }

    // 6. replace(d0, s3) -> rebuild to completion (still with p0 failed if P>=2)
    replace_and_rebuild_victim(h, d0, &format!("cascade-{phase_no}-s3"), None)?;

    // 7. replace(p0, sp) -> rebuild p0 to completion
    if fail_p0 {
        replace_and_rebuild_victim(h, p0, &format!("cascade-{phase_no}-p0"), Some(0))?;
    }

    // 8. settle -> scrub (must report 0 repairs) -> full oracle
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "cascade final settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    let core = h.rig.core.clone();
    let scrub_bytes = 16 * step_unit;
    let scrub = h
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
            "cascade final scrub",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    ensure!(
        h,
        scrub.repaired_parity == 0,
        "cascade final scrub found unexpected parity inconsistency: {scrub:?}"
    );
    h.verify_shadow("cascade final read-back")?;
    h.audit_durable("cascade final audit")?;
    h.summary.chained_cascades += 1;
    Ok(())
}
