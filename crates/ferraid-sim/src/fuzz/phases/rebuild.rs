use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use rand::Rng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;
use crate::testkit;
use crate::{RunOutcome, SimDev, substream};

use crate::fuzz::geometry::{reopen_rig, reopen_rig_degraded};
use crate::fuzz::harness::{Harness, ensure};
use crate::fuzz::types::{Failure, FuzzConfig};

use super::workload::{disk_dev_write_bytes, disk_dev_writes, probe_stripe_locks};

/// Cooperative mid-sweep `cancel_rebuild` alongside active writers (or
/// degraded reads when `N == 1` and the sole data disk is rebuilding).
/// Verifies `cancel_rebuild` resets target health back to `Failed` without
/// double-counting `disks_failed`, frees `RangeLockTable` stripe locks at the
/// cancelled offsets, and allows subsequent writers + `settle()` to complete.
fn cancel_rebuild_with_writers(
    h: &mut Harness,
    target: DiskRef,
    spare_len: u64,
    spare_au: u32,
    total_bytes: u64,
    rb_rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let step_unit = h.geo.step_unit;
    let total_steps = total_bytes.div_ceil(step_unit);
    let failed_before = h.rig.core.stats().disks_failed;
    let spare = SimDev::with_atomic_unit(
        spare_len,
        spare_au,
        substream(
            seed,
            &format!("fr-cancel-spare-{}", h.summary.fail_rebuilds),
        ),
    );
    match target {
        DiskRef::Data(i) => {
            h.rig
                .core
                .replace_data_disk(i as usize, spare.clone())
                .map_err(|e| Failure::array(seed, None, format!("cancel-rebuild replace: {e}")))?;
        }
        DiskRef::Parity(j) => {
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(
                    seed,
                    &format!("fr-cancel-spare-int-{}", h.summary.fail_rebuilds),
                ),
            );
            let log = h
                .drive(
                    async move { g.create_intent(&sp_int, pcover, true).await },
                    "cancel-rebuild spare intent",
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            h.rig
                .core
                .replace_parity_disk(j as usize, spare.clone(), log)
                .map_err(|e| Failure::array(seed, None, format!("cancel-rebuild replace: {e}")))?;
        }
    }

    let exclude_vdev = match target {
        DiskRef::Data(i) => Some(i as usize),
        DiskRef::Parity(_) => None,
    };
    let mut candidates: Vec<(usize, u64, usize)> = Vec::new();
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        if exclude_vdev == Some(v) {
            continue;
        }
        let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
        for g_idx in 0..vlen.div_ceil(step_unit) {
            let lo = g_idx * step_unit;
            let len = align.min(vlen - lo) as usize;
            candidates.push((v, lo, len));
        }
    }
    candidates.shuffle(rb_rng);
    let active_lanes: Vec<(usize, u64, Vec<u8>)> = candidates
        .into_iter()
        .take(6)
        .map(|(v, lo, len)| {
            let pay: Vec<u8> = (0..len).map(|_| rb_rng.random()).collect();
            (v, lo, pay)
        })
        .collect();

    let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    let active_lanes = Rc::new(active_lanes);
    if !active_lanes.is_empty() {
        for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
            let core = h.rig.core.clone();
            let al = active_lanes.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < al.len() {
                    let (v, lo, ref pay) = al[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(v, lo, &buf).await {
                        out = Err(format!("cancel-rebuild writer {t}: {e}"));
                        break;
                    }
                    k += 2;
                }
                *slot.borrow_mut() = Some(out);
            });
        }
    } else if let DiskRef::Data(i) = target {
        // N = 1 rebuilding Data(0): race degraded reads instead of writes.
        let v = i as usize;
        let vlen = h.geo.data_lens[v];
        let sh = h.shadow[v].clone();
        let core = h.rig.core.clone();
        let slot = wres0.clone();
        h.exe.spawn(async move {
            let mut out = Ok(());
            for g_idx in 0..total_steps.min(4) {
                let off = g_idx * step_unit;
                let len = step_unit.min(vlen - off) as usize;
                let mut buf = MaybeFilled::new_unfilled(len);
                match core.read(v, off, &mut buf).await {
                    Ok(filled) if filled.as_slice() == &sh[off as usize..off as usize + len] => {}
                    Ok(_) => {
                        out = Err(format!("cancel-rebuild degraded read mismatch at {off}"));
                        break;
                    }
                    Err(e) => {
                        out = Err(format!("cancel-rebuild degraded read: {e}"));
                        break;
                    }
                }
            }
            *slot.borrow_mut() = Some(out);
        });
        *wres1.borrow_mut() = Some(Ok(()));
    } else {
        *wres0.borrow_mut() = Some(Ok(()));
        *wres1.borrow_mut() = Some(Ok(()));
    }

    let b1_bytes = rb_rng.random_range(1..=(total_steps / 2).max(1)) * step_unit;
    let second_step = rb_rng.random_bool(0.5);
    let pre_cancel_yield = rb_rng.random_bool(0.5);
    let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let cres = cres.clone();
        h.exe.spawn(async move {
            let out = async {
                let mut expected_cursor = match target {
                    DiskRef::Data(_) => {
                        let r1 = core
                            .data_rebuild_step(b1_bytes)
                            .await
                            .map_err(|e| format!("cancel_data_rebuild step1: {e}"))?;
                        if r1.progress.done || r1.target != target || r1.progress.cursor != b1_bytes
                        {
                            return Err(format!("unexpected data rebuild step1 report: {r1:?}"));
                        }
                        r1.progress.cursor
                    }
                    DiskRef::Parity(_) => {
                        let r1 = core
                            .parity_sync_step(b1_bytes)
                            .await
                            .map_err(|e| format!("cancel_parity_sync step1: {e}"))?;
                        if r1.progress.done
                            || !r1.includes_target(target)
                            || r1.progress.cursor != b1_bytes
                        {
                            return Err(format!("unexpected parity sync step1 report: {r1:?}"));
                        }
                        r1.progress.cursor
                    }
                };
                if second_step && expected_cursor + step_unit < total_bytes {
                    yield_now().await;
                    expected_cursor = match target {
                        DiskRef::Data(_) => {
                            let r2 = core
                                .data_rebuild_step(step_unit)
                                .await
                                .map_err(|e| format!("cancel_data_rebuild step2: {e}"))?;
                            if r2.progress.done || r2.target != target {
                                return Err(format!(
                                    "unexpected data rebuild step2 report: {r2:?}"
                                ));
                            }
                            r2.progress.cursor
                        }
                        DiskRef::Parity(_) => {
                            let r2 = core
                                .parity_sync_step(step_unit)
                                .await
                                .map_err(|e| format!("cancel_parity_sync step2: {e}"))?;
                            if r2.progress.done || !r2.includes_target(target) {
                                return Err(format!("unexpected parity sync step2 report: {r2:?}"));
                            }
                            r2.progress.cursor
                        }
                    };
                }
                if pre_cancel_yield {
                    yield_now().await;
                }
                let cursor = match target {
                    DiskRef::Data(_) => {
                        let cancelled = core
                            .cancel_data_rebuild()
                            .ok_or_else(|| "cancel_data_rebuild returned None".to_string())?;
                        if cancelled.target != target
                            || cancelled.progress.done
                            || cancelled.progress.cursor != expected_cursor
                        {
                            return Err(format!("bad cancel_data_rebuild report: {cancelled:?}"));
                        }
                        if core.data_rebuild_report().is_some()
                            || core.cancel_data_rebuild().is_some()
                        {
                            return Err(
                                "data rebuild state lingered after cancel_data_rebuild".into()
                            );
                        }
                        cancelled.progress.cursor
                    }
                    DiskRef::Parity(_) => {
                        let cancelled = core
                            .cancel_parity_sync()
                            .ok_or_else(|| "cancel_parity_sync returned None".to_string())?;
                        if !cancelled.includes_target(target)
                            || cancelled.progress.done
                            || cancelled.progress.cursor != expected_cursor
                        {
                            return Err(format!("bad cancel_parity_sync report: {cancelled:?}"));
                        }
                        if core.parity_sync_report().is_some()
                            || core.cancel_parity_sync().is_some()
                        {
                            return Err(
                                "parity sync state lingered after cancel_parity_sync".into()
                            );
                        }
                        cancelled.progress.cursor
                    }
                };
                Ok::<u64, String>(cursor)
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
        "cancel_rebuild+writers stalled/budget ({out:?})"
    );
    wres0
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure::array(seed, None, context))?;
    wres1
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure::array(seed, None, context))?;
    let cursor = cres
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure::array(seed, None, context))?;

    ensure!(
        h,
        h.rig.core.health().contains(&(target, DiskHealth::Failed)),
        "cancel_rebuild did not return {target:?} to Failed"
    );
    ensure!(
        h,
        h.rig.core.stats().disks_failed == failed_before,
        "cancel_rebuild inflated disks_failed (before={failed_before}, after={})",
        h.rig.core.stats().disks_failed
    );

    for (v, lo, pay) in active_lanes.iter() {
        h.shadow[*v][*lo as usize..*lo as usize + pay.len()].copy_from_slice(pay);
    }
    probe_stripe_locks(
        h,
        &[cursor.saturating_sub(step_unit), cursor],
        exclude_vdev,
        rb_rng,
        "post-cancel_rebuild lock probe",
    )?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-cancel_rebuild settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.verify_shadow("post-cancel_rebuild shadow")?;
    h.summary.cancelled_jobs += 1;
    h.summary.cancel_rebuild_runs += 1;
    Ok(())
}

/// Issue one aligned live write + flush on a surviving data disk (if any)
/// during a checkpointed rebuild leg so `recover()` on reopen exercises
/// non-trivial dirty recovery alongside `cursor_bytes` resume.
fn live_flushed_write_surviving(
    h: &mut Harness,
    target: DiskRef,
    rng: &mut ChaCha8Rng,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let exclude = match target {
        DiskRef::Data(i) => Some(i as usize),
        DiskRef::Parity(_) => None,
    };
    let eligible: Vec<usize> = (0..h.geo.data_lens.len())
        .filter(|&v| exclude != Some(v))
        .collect();
    let Some(&v) = eligible.choose(rng) else {
        return Ok(());
    };
    let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
    let n_slots = h.geo.data_lens[v] / align;
    let off = rng.random_range(0..n_slots) * align;
    let pay: Vec<u8> = (0..align as usize).map(|_| rng.random()).collect();
    let core = h.rig.core.clone();
    let p = pay.clone();
    h.drive(
        async move {
            let mut buf = AlignedBuf::new(p.len());
            buf.as_mut_slice().copy_from_slice(&p);
            core.write(v, off, &buf).await.map_err(|e| e.to_string())?;
            core.flush(v).await.map_err(|e| e.to_string())
        },
        what,
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
    Ok(())
}

/// Reopen after a mid-rebuild power cut, run `recover()`, verify out-of-bounds
/// `start_bytes` rejection (when `check_oob` is set), and resume rebuilding
/// `target` onto `spare` from `cursor` via `replace_data_disk_at_cursor` /
/// `replace_parity_disk_at_cursor`.
fn reopen_recover_resume_at_cursor(
    h: &mut Harness,
    target: DiskRef,
    spare: &SimDev,
    cursor: u64,
    total: u64,
    check_oob: bool,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    match target {
        DiskRef::Data(i) => {
            let rig = h
                .drive(
                    async move { reopen_rig(&g, data, parity, intents).await },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            h.rig = rig;
            h.rig.core.mark_absent(target);
            let core = h.rig.core.clone();
            let rec = h
                .drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            ensure!(
                h,
                rec.unrecoverable_bytes == 0,
                "{what}: degraded recovery reported unrecoverable bytes: {rec:?}"
            );
            ensure!(
                h,
                spare.volatile_sector_count() == 0,
                "{what}: Absent data spare was written during recovery"
            );
            let win_len = h.geo.data_lens[i as usize];
            if check_oob {
                let bad_win = spare
                    .slice(0, win_len)
                    .map_err(|e| Failure::array(seed, None, format!("{what} oob slice: {e}")))?;
                let err = h
                    .rig
                    .core
                    .replace_data_disk_at_cursor(i as usize, bad_win, total + 1);
                ensure!(
                    h,
                    matches!(err, Err(ArrayError::Geometry(_)))
                        && h.rig.core.health().contains(&(target, DiskHealth::Absent)),
                    "{what}: out-of-bounds start_bytes was not cleanly rejected: {err:?}"
                );
            }
            let win = spare
                .slice(0, win_len)
                .map_err(|e| Failure::array(seed, None, format!("{what} resume slice: {e}")))?;
            h.rig
                .core
                .replace_data_disk_at_cursor(i as usize, win, cursor)
                .map_err(|e| {
                    Failure::array(
                        seed,
                        None,
                        format!("{what} replace_data_disk_at_cursor({cursor}): {e}"),
                    )
                })?;
        }
        DiskRef::Parity(j) => {
            let fp = vec![j as usize];
            let rig = h
                .drive(
                    async move { reopen_rig_degraded(&g, data, parity, intents, &fp).await },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            h.rig = rig;
            let core = h.rig.core.clone();
            let rec = h
                .drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            ensure!(
                h,
                rec.unrecoverable_bytes == 0,
                "{what}: parity-degraded recovery reported unrecoverable bytes: {rec:?}"
            );
            ensure!(
                h,
                spare.volatile_sector_count() == 0,
                "{what}: Failed parity spare was written during recovery"
            );
            // Format fresh all-dirty intent log on standalone intent device;
            // parity disk [0..pcover) retains flushed bytes 0..cursor.
            let (g2, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = h.rig.intents[j as usize].clone();
            if check_oob {
                let g3 = g2.clone();
                let sp_int_c = sp_int.clone();
                let bad_ilog = h
                    .drive(
                        async move { g3.create_intent(&sp_int_c, pcover, true).await },
                        what,
                    )?
                    .map_err(|context| Failure::array(seed, None, context))?;
                let err = h.rig.core.replace_parity_disk_at_cursor(
                    j as usize,
                    spare.clone(),
                    bad_ilog,
                    total + 1,
                );
                ensure!(
                    h,
                    matches!(err, Err(ArrayError::Geometry(_)))
                        && h.rig.core.health().contains(&(target, DiskHealth::Failed)),
                    "{what}: out-of-bounds parity start_bytes was not cleanly rejected: {err:?}"
                );
            }
            let ilog = h
                .drive(
                    async move { g2.create_intent(&sp_int, pcover, true).await },
                    what,
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
            h.rig
                .core
                .replace_parity_disk_at_cursor(j as usize, spare.clone(), ilog, cursor)
                .map_err(|e| {
                    Failure::array(
                        seed,
                        None,
                        format!("{what} parity replace_parity_disk_at_cursor({cursor}): {e}"),
                    )
                })?;
        }
    }
    match target {
        DiskRef::Data(_) => {
            let snap = h.rig.core.data_rebuild_report();
            ensure!(
                h,
                snap.is_some_and(|r| {
                    r.target == target
                        && r.progress.cursor == cursor
                        && r.progress.total == total
                        && !r.progress.done
                }),
                "{what}: unexpected data_rebuild_report after resume at cursor {cursor}: {snap:?}"
            );
        }
        DiskRef::Parity(_) => {
            let snap = h.rig.core.parity_sync_report();
            ensure!(
                h,
                snap.is_some_and(|r| {
                    r.includes_target(target)
                        && r.progress.cursor == cursor
                        && r.progress.total == total
                        && !r.progress.done
                }),
                "{what}: unexpected parity_sync_report after resume at cursor {cursor}: {snap:?}"
            );
        }
    }
    Ok(())
}

/// Multi-crash `cursor_bytes` checkpointed rebuild resume
/// (`replace_data_disk_at_cursor` / `replace_parity_disk_at_cursor`):
/// 1. Leg 1: rebuild partial batch (`cursor_1 > 0 && !done`), flush spare +
///    record `cursor_1`, optionally write an unflushed chunk past `cursor_1`,
///    then **power cut #1** -> reopen -> recover -> resume at `cursor_1`.
/// 2. Leg 2: rebuild more batches (`cursor_2 > cursor_1 && !done`), flush spare
///    and record `cursor_2`, optionally write an unflushed chunk past `cursor_2`,
///    then **power cut #2** -> reopen -> recover -> resume at `cursor_2`.
/// 3. Leg 3: finish rebuild to completion (verifying exact remaining write bytes
///    `total - cursor_2`), settle, `verify_shadow`, and `audit_durable`.
fn multi_crash_checkpoint_rebuild(
    h: &mut Harness,
    _cfg: &FuzzConfig,
    target: DiskRef,
    cursor_1_already: Option<u64>,
    ckpt_rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let step_unit = h.geo.step_unit;
    let total = match target {
        DiskRef::Data(i) => h.geo.data_lens[i as usize],
        DiskRef::Parity(_) => h.rig.core.parity_cover(),
    };
    let total_steps = total.div_ceil(step_unit);
    let spare = match target {
        DiskRef::Data(i) => h.rig.data[i as usize].clone(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].clone(),
    };

    // --- Leg 1: 0 .. cursor_1 ---
    let cursor_1 = if let Some(c1) = cursor_1_already {
        c1
    } else {
        let max_s1 = (total_steps / 2).max(1).min(total_steps - 2);
        let step1_bytes = ckpt_rng.random_range(1..=max_s1) * step_unit;
        let core = h.rig.core.clone();
        let rep1 = h
            .drive(
                async move {
                    match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(step1_bytes)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(step1_bytes)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                    }
                },
                "ckpt rebuild leg1",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        ensure!(
            h,
            rep1.cursor == step1_bytes && rep1.cursor > 0 && !rep1.done,
            "ckpt rebuild leg1 unexpected progress: {rep1:?}"
        );
        rep1.cursor
    };

    if ckpt_rng.random_bool(0.75) {
        live_flushed_write_surviving(h, target, ckpt_rng, "ckpt rebuild leg1 live write")?;
    }
    {
        let sp = spare.clone();
        h.drive(
            async move { sp.flush().await.map_err(|e| e.to_string()) },
            "ckpt rebuild leg1 spare flush",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    ensure!(
        h,
        spare.volatile_sector_count() == 0,
        "ckpt rebuild leg1 spare volatile cache non-empty after flush"
    );

    // Optional unflushed chunk past cursor_1 to test torn writes past checkpoint.
    if cursor_1 + step_unit < total && ckpt_rng.random_bool(0.75) {
        let core = h.rig.core.clone();
        let extra = h
            .drive(
                async move {
                    match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(step_unit)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(step_unit)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                    }
                },
                "ckpt rebuild leg1 unflushed step",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        ensure!(
            h,
            !extra.done,
            "ckpt rebuild leg1 unflushed step unexpectedly completed: {extra:?}"
        );
    }

    // --- Power Cut #1 -> Reopen #1 -> Recover #1 -> Resume at cursor_1 ---
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();
    reopen_recover_resume_at_cursor(h, target, &spare, cursor_1, total, true, "ckpt crash1")?;

    // --- Leg 2: cursor_1 .. cursor_2 ---
    let rem_steps = (total - cursor_1).div_ceil(step_unit);
    let step2_bytes = ckpt_rng.random_range(1..=(rem_steps - 1)) * step_unit;
    let cursor_2 = {
        let core = h.rig.core.clone();
        let rep2 = h
            .drive(
                async move {
                    match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(step2_bytes)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(step2_bytes)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                    }
                },
                "ckpt rebuild leg2",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        ensure!(
            h,
            rep2.cursor == cursor_1 + step2_bytes && rep2.cursor > cursor_1 && !rep2.done,
            "ckpt rebuild leg2 unexpected progress (cursor_1={cursor_1}, step2_bytes={step2_bytes}): {rep2:?}"
        );
        rep2.cursor
    };

    if ckpt_rng.random_bool(0.75) {
        live_flushed_write_surviving(h, target, ckpt_rng, "ckpt rebuild leg2 live write")?;
    }
    {
        let sp = spare.clone();
        h.drive(
            async move { sp.flush().await.map_err(|e| e.to_string()) },
            "ckpt rebuild leg2 spare flush",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    ensure!(
        h,
        spare.volatile_sector_count() == 0,
        "ckpt rebuild leg2 spare volatile cache non-empty after flush"
    );

    if cursor_2 + step_unit < total && ckpt_rng.random_bool(0.75) {
        let core = h.rig.core.clone();
        let extra2 = h
            .drive(
                async move {
                    match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(step_unit)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(step_unit)
                            .await
                            .map(|r| r.progress)
                            .map_err(|e| e.to_string()),
                    }
                },
                "ckpt rebuild leg2 unflushed step",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        ensure!(
            h,
            !extra2.done,
            "ckpt rebuild leg2 unflushed step unexpectedly completed: {extra2:?}"
        );
    }

    // --- Power Cut #2 -> Reopen #2 -> Recover #2 -> Resume at cursor_2 ---
    if ckpt_rng.random_bool(0.5) {
        for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
            d.power_cut_reordered(ckpt_rng);
        }
    } else {
        testkit::power_cut_all(&h.rig);
    }
    h.exe.clear_tasks();
    reopen_recover_resume_at_cursor(h, target, &spare, cursor_2, total, false, "ckpt crash2")?;

    // --- Leg 3: cursor_2 .. total to completion ---
    let writes_before = disk_dev_writes(&h.rig.core, target);
    let write_bytes_before = disk_dev_write_bytes(&h.rig.core, target);
    let batch3_bytes = ckpt_rng.random_range(1..=4u64) * step_unit;

    // For a Data target with surviving peers, race a live writer concurrently
    // with the final resume leg; `Data(i)` rejects guest writes while
    // rebuilding, so its `dev_write_bytes` delta is still strictly `total - cursor_2`.
    let race_lane: Option<(usize, u64, Vec<u8>)> = if let DiskRef::Data(di) = target {
        let surv: Vec<usize> = (0..h.geo.data_lens.len())
            .filter(|&v| v != di as usize)
            .collect();
        surv.choose(ckpt_rng).map(|&v| {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let n_slots = h.geo.data_lens[v] / align;
            let off = ckpt_rng.random_range(0..n_slots) * align;
            let pay: Vec<u8> = (0..align as usize).map(|_| ckpt_rng.random()).collect();
            (v, off, pay)
        })
    } else {
        None
    };

    if let Some((rv, roff, rpay)) = race_lane {
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = h.rig.core.clone();
            let wres = wres.clone();
            let p = rpay.clone();
            h.exe.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = core
                    .write(rv, roff, &buf)
                    .await
                    .map_err(|e| format!("ckpt leg3 writer: {e}"));
                *wres.borrow_mut() = Some(out);
            });
        }
        let rres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = h.rig.core.clone();
            let rres = rres.clone();
            h.exe.spawn(async move {
                let out = loop {
                    let res = match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(batch3_bytes)
                            .await
                            .map(|r| r.progress.done),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(batch3_bytes)
                            .await
                            .map(|r| r.progress.done),
                    };
                    match res {
                        Ok(true) => break Ok(()),
                        Ok(false) => yield_now().await,
                        Err(e) => break Err(format!("ckpt leg3 rebuild: {e}")),
                    }
                };
                *rres.borrow_mut() = Some(out);
            });
        }
        let (w2, r2) = (wres.clone(), rres.clone());
        let out = h.exe.run_until(
            move || w2.borrow().is_some() && r2.borrow().is_some(),
            10_000_000,
        );
        ensure!(
            h,
            matches!(out, RunOutcome::PredicateMet),
            "ckpt rebuild leg3+writer stalled/budget ({out:?})"
        );
        wres.borrow_mut()
            .take()
            .unwrap()
            .map_err(|context| Failure::array(seed, None, context))?;
        rres.borrow_mut()
            .take()
            .unwrap()
            .map_err(|context| Failure::array(seed, None, context))?;
        h.shadow[rv][roff as usize..roff as usize + rpay.len()].copy_from_slice(&rpay);
    } else {
        let core = h.rig.core.clone();
        h.drive(
            async move {
                loop {
                    let done = match target {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(batch3_bytes)
                            .await
                            .map(|r| r.progress.done)
                            .map_err(|e| e.to_string())?,
                        DiskRef::Parity(_) => core
                            .parity_sync_step(batch3_bytes)
                            .await
                            .map(|r| r.progress.done)
                            .map_err(|e| e.to_string())?,
                    };
                    if done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "ckpt rebuild leg3",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }

    let writes_after = disk_dev_writes(&h.rig.core, target);
    let write_bytes_after = disk_dev_write_bytes(&h.rig.core, target);
    let expected_writes = (total - cursor_2).div_ceil(batch3_bytes);
    ensure!(
        h,
        writes_after - writes_before == expected_writes
            && write_bytes_after - write_bytes_before == total - cursor_2,
        "ckpt leg3 wrote {} ops / {} bytes instead of {} ops / {} remaining bytes (cursor_2={cursor_2}, total={total})",
        writes_after - writes_before,
        write_bytes_after - write_bytes_before,
        expected_writes,
        total - cursor_2
    );
    let idle_after = match target {
        DiskRef::Data(_) => h.rig.core.data_rebuild_report().is_none(),
        DiskRef::Parity(_) => h.rig.core.parity_sync_report().is_none(),
    };
    ensure!(
        h,
        h.rig.core.health().contains(&(target, DiskHealth::Healthy)) && idle_after,
        "ckpt rebuild did not promote {target:?} to Healthy cleanly"
    );

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "ckpt rebuild final settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.verify_shadow("ckpt rebuild final read-back")?;
    h.audit_durable("ckpt rebuild final audit")?;
    h.summary.multi_crash_checkpoint_resumes += 1;
    Ok(())
}

/// Kill a disk, verify degraded reads, replace and rebuild.
pub(in crate::fuzz) fn fail_rebuild_phase(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.fail_rebuilds += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-fail settle",
    )?
    .map_err(|context| h.fail(context))?;

    let n = h.rig.data.len();
    let victim = rng.random_range(0..n + h.rig.parity.len());
    let (target, spare_len, spare_au) = if victim < n {
        (
            DiskRef::Data(victim as u32),
            h.geo.data_lens[victim],
            h.geo.data_au[victim],
        )
    } else {
        // A parity spare is a parity-shaped disk: usable prefix >= pcover
        // plus its own tail metadata window.
        let pj = victim - n;
        (
            DiskRef::Parity(pj as u32),
            h.geo.parity_dev_len(h.pcover()),
            h.geo.parity_au[pj],
        )
    };
    match target {
        DiskRef::Data(i) => h.rig.data[i as usize].kill(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].kill(),
    }
    h.rig.core.fail_disk(target);

    // Degraded correctness before the rebuild.
    h.verify_shadow("degraded read-back")?;

    let mut rb_rng = substream(
        h.seed,
        &format!("fr-cancel-ckpt-{}", h.summary.fail_rebuilds),
    );
    let step_unit = h.geo.step_unit;
    let target_total_bytes = match target {
        DiskRef::Data(i) => h.geo.data_lens[i as usize],
        DiskRef::Parity(_) => h.rig.core.parity_cover(),
    };
    let target_total_steps = target_total_bytes.div_ceil(step_unit);

    // Periodically exercise cooperative mid-sweep `cancel_rebuild` alongside
    // active writers before installing the final spare (leaves `target` back
    // in `Failed` so the full replace + rebuild flow below runs unchanged).
    if target_total_steps >= 2 && rb_rng.random_bool(0.45) {
        cancel_rebuild_with_writers(
            h,
            target,
            spare_len,
            spare_au,
            target_total_bytes,
            &mut rb_rng,
        )?;
    }

    let spare = SimDev::with_atomic_unit(
        spare_len,
        spare_au,
        substream(h.seed, &format!("spare-{}", h.summary.fail_rebuilds)),
    );
    match target {
        DiskRef::Data(i) => {
            h.rig
                .core
                .replace_data_disk(i as usize, spare.clone())
                .map_err(|e| h.fail(format!("replace: {e}")))?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            // Parity spare: fresh ALL-DIRTY standalone intent log.
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(h.seed, &format!("spare-intent-{}", h.summary.fail_rebuilds)),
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
                .map_err(|e| h.fail(format!("replace: {e}")))?;
            h.rig.parity[j as usize] = spare;
            h.rig.intents[j as usize] = sp_int;
        }
    }

    // For a parity spare, interleave `clear_idle` mid-sync (from a fresh
    // substream `fr-clear-idle-{n}`) and occasionally cut power mid-sync to
    // verify `clear_idle` never clears a syncing parity spare's un-synced
    // regions (#8.1B). When the single-cut arm does not fire and at least 2
    // step units remain, optionally run the 2-crash `replace_parity_disk_at_cursor`
    // checkpoint resume flow.
    if matches!(target, DiskRef::Parity(_)) {
        let mut fr_rng = substream(
            h.seed,
            &format!("fr-clear-idle-{}", h.summary.fail_rebuilds),
        );
        let step_n = if target_total_steps >= 3 {
            4u64.min(target_total_steps - 2)
        } else {
            1
        };
        let step_bytes = step_n * step_unit;
        let core = h.rig.core.clone();
        let first = h
            .drive(
                async move {
                    core.parity_sync_step(step_bytes)
                        .await
                        .map_err(|e| e.to_string())
                },
                "parity sync first step",
            )?
            .map_err(|context| h.fail(context))?;
        if !first.progress.done {
            if fr_rng.random_bool(0.9) {
                let dwell = if fr_rng.random_bool(0.35) { 0 } else { 1000 };
                let core = h.rig.core.clone();
                let cleared = h
                    .drive(
                        async move {
                            core.clear_idle(2000, dwell)
                                .await
                                .map_err(|e| e.to_string())
                        },
                        "mid-parity-rebuild clear_idle",
                    )?
                    .map_err(|context| h.fail(context))?;
                h.summary.clear_idle_runs += 1;
                h.summary.clear_idle_cleared += cleared;
                if dwell == 0 {
                    h.summary.clear_idle_zero_dwell += 1;
                }
            }
            if fr_rng.random_bool(0.5) {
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
                        "mid-rebuild reopen",
                    )?
                    .map_err(|context| Failure::array(seed, None, context))?;
                h.rig = rig;
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    "mid-rebuild recover",
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.settle().await.map_err(|e| e.to_string()) },
                    "mid-rebuild post-recover settle",
                )?
                .map_err(|context| Failure::array(seed, None, context))?;
                return h.audit_durable("mid-parity-rebuild crash recovery audit");
            }
            if target_total_steps >= 3
                && first.progress.cursor + step_unit < target_total_bytes
                && rb_rng.random_bool(0.70)
            {
                return multi_crash_checkpoint_rebuild(
                    h,
                    cfg,
                    target,
                    Some(first.progress.cursor),
                    &mut rb_rng,
                );
            }
        }
    } else if target_total_steps >= 3 && rb_rng.random_bool(0.65) {
        return multi_crash_checkpoint_rebuild(h, cfg, target, None, &mut rb_rng);
    }

    let core = h.rig.core.clone();
    let final_step_bytes = 8 * step_unit;
    match target {
        DiskRef::Data(_) => {
            if core.data_rebuild_report().is_some() {
                h.drive(
                    async move {
                        loop {
                            let p = core
                                .data_rebuild_step(final_step_bytes)
                                .await
                                .map_err(|e| e.to_string())?;
                            if p.progress.done {
                                return Ok::<_, String>(());
                            }
                        }
                    },
                    "rebuild",
                )?
                .map_err(|context| h.fail(context))?;
            }
        }
        DiskRef::Parity(_) => {
            if core.parity_sync_report().is_some() {
                h.drive(
                    async move {
                        loop {
                            let p = core
                                .parity_sync_step(final_step_bytes)
                                .await
                                .map_err(|e| e.to_string())?;
                            if p.progress.done {
                                return Ok::<_, String>(());
                            }
                        }
                    },
                    "parity sync",
                )?
                .map_err(|context| h.fail(context))?;
            }
        }
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-rebuild settle",
    )?
    .map_err(|context| h.fail(context))?;
    h.audit_durable("post-rebuild audit")
}
