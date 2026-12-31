use std::time::Duration;

use ferraid_core::array::{ArrayError, ArrayStats, BoundedSample, DiskHealth, ScrubReport};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::SWEEP_CHUNK_BYTES;
use ferraid_core::meta::Guid;
use ferraid_proto::status::{ArrayState, ArrayStatus, MetadataStatus};

use super::super::peek::CoreSnapshot;
use super::*;

fn test_peek() -> PeekHandle {
    PeekHandle::new(CoreSnapshot {
        snapshot_version: 0,
        boot_id: 1,
        started_at: Instant::now(),
        status: ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid([0x11; 16]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops: Vec::new(),
            recent_jobs: Vec::new(),
            region_size: 65536,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        },
        disk_telemetry: Vec::new(),
        vdevs: Vec::new(),
        user_recovery_unavailable: false,
        last_sweep: None,
    })
}

fn scrub_report(cursor: u64, total: u64, done: bool, items: &[u64]) -> ScrubReport {
    ScrubReport {
        progress: Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Bytes,
            cursor,
            total,
            done,
        },
        clean_bytes: cursor.saturating_sub(items.len() as u64),
        repaired_parity: items.len() as u64,
        repaired_bytes: 0,
        repairs: BoundedSample {
            items: items.to_vec(),
            dropped: 0,
        },
        aborted: false,
    }
}

async fn drive_test_scrub(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    steps: &Cell<u64>,
    mut step_fn: impl FnMut(u64) -> Result<ScrubReport, ArrayError>,
    mut cancel_fn: impl FnMut(u64) -> Option<ScrubReport>,
) -> StepJobOutcome<ScrubReport> {
    drive_step_job(
        job,
        shutdown,
        None,
        |_| {
            let n = steps.get() + 1;
            steps.set(n);
            std::future::ready(step_fn(n))
        },
        || cancel_fn(steps.get()),
        |r| LiveJobSnapshot::Scrub(r.clone()),
    )
    .await
}

struct PausedTestHarness {
    exe: smol::LocalExecutor<'static>,
    peek: PeekHandle,
    registry: Rc<JobRegistry>,
    shutdown: Rc<Cell<bool>>,
    steps_run: Rc<Cell<u64>>,
    cancel_called: Rc<Cell<bool>>,
    task: smol::Task<StepJobOutcome<ScrubReport>>,
}

fn spawn_paused_job_test(op: OpKind, total: u64, cancel_returns_some: bool) -> PausedTestHarness {
    let exe = smol::LocalExecutor::new();
    let peek = test_peek();
    let registry = Rc::new(JobRegistry::new(1, 65536));
    let shutdown = Rc::new(Cell::new(false));
    let steps_run = Rc::new(Cell::new(0u64));
    let cancel_called = Rc::new(Cell::new(false));

    let job = match op {
        OpKind::Scrub => &registry.scrub,
        OpKind::Verify => &registry.verify,
        _ => panic!("unexpected op"),
    };
    assert!(registry.try_begin(job).is_some());

    let reg_task = Rc::clone(&registry);
    let sd_task = Rc::clone(&shutdown);
    let steps_task = Rc::clone(&steps_run);
    let cancel_task = Rc::clone(&cancel_called);
    let peek_task = peek.clone();

    let task = exe.spawn(async move {
        let job = match op {
            OpKind::Scrub => &reg_task.scrub,
            OpKind::Verify => &reg_task.verify,
            _ => unreachable!(),
        };
        drive_test_scrub(
            job,
            &sd_task,
            &steps_task,
            |n| {
                if n == 1 {
                    reg_task
                        .apply_control(op, JobAction::Pause, &peek_task)
                        .unwrap();
                }
                Ok(scrub_report(n, total, n >= total, &[n]))
            },
            |n| {
                cancel_task.set(true);
                cancel_returns_some.then(|| scrub_report(n, total, false, &[n]))
            },
        )
        .await
    });

    while exe.try_tick() {}
    // Task must be parked at PauseWait after step 1; step 2 has NOT run.
    assert_eq!(steps_run.get(), 1);
    assert!(!task.is_finished());

    PausedTestHarness {
        exe,
        peek,
        registry,
        shutdown,
        steps_run,
        cancel_called,
        task,
    }
}

#[test]
fn drive_step_job_completes_normally() {
    let job = BackgroundJob::new(7, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);
    let steps = Cell::new(0u64);
    let cancel_called = Cell::new(false);

    let outcome = smol::block_on(drive_test_scrub(
        &job,
        &shutdown,
        &steps,
        |n| {
            Ok(match n {
                1 => scrub_report(1, 3, false, &[10]),
                2 => scrub_report(2, 3, false, &[10, 20, 30]),
                _ => scrub_report(3, 3, true, &[10, 20, 30]),
            })
        },
        |_| {
            cancel_called.set(true);
            None
        },
    ));

    assert!(!cancel_called.get());
    assert_eq!(steps.get(), 3);
    match outcome {
        StepJobOutcome::Done(rep) => {
            assert!(rep.progress.done);
            assert_eq!(rep.progress.cursor, 3);
        }
        other => panic!("expected Done, got {other:?}"),
    }
    let op = job.op_progress(1).expect("snapshot published");
    assert!(!op.paused);
    assert!(op.cancellable);
}

#[test]
fn drive_step_job_pause_parks_and_resume_wakes_to_completion() {
    let h = spawn_paused_job_test(OpKind::Scrub, 2, false);
    assert!(h.registry.scrub.op_progress(1).unwrap().paused);

    // Resuming via JobRegistry wakes the parked future and finishes step 2.
    h.registry
        .apply_control(OpKind::Scrub, JobAction::Resume, &h.peek)
        .unwrap();
    assert!(!h.registry.scrub.op_progress(1).unwrap().paused);

    let outcome = smol::block_on(h.exe.run(h.task));
    assert_eq!(h.steps_run.get(), 2);
    assert!(matches!(outcome, StepJobOutcome::Done(r) if r.progress.cursor == 2));

    let (events, latest, missed) = h.peek.events(None, None);
    assert_eq!(missed, 0);
    assert!(latest >= 2);
    assert!(events.iter().any(|e| {
        e.kind
            == EventKind::JobPaused {
                op: OpKind::Scrub,
                disk: None,
                guid: None,
            }
    }));
    assert!(events.iter().any(|e| {
        e.kind
            == EventKind::JobResumed {
                op: OpKind::Scrub,
                disk: None,
                guid: None,
            }
    }));
}

#[test]
fn drive_step_job_cancel_while_running_calls_cancel_fn_and_stops() {
    // Case 1: cancel_fn supplies a report.
    let job = BackgroundJob::new(7, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);
    let steps = Cell::new(0u64);
    let cancel_calls = Cell::new(0u64);

    let outcome = smol::block_on(drive_test_scrub(
        &job,
        &shutdown,
        &steps,
        |n| {
            assert!(job.request_cancel());
            Ok(scrub_report(n, 5, false, &[n]))
        },
        |n| {
            cancel_calls.set(cancel_calls.get() + 1);
            let mut r = scrub_report(n, 5, false, &[1]);
            r.aborted = true;
            Some(r)
        },
    ));
    assert_eq!(steps.get(), 1);
    assert_eq!(cancel_calls.get(), 1);
    assert!(matches!(
        outcome,
        StepJobOutcome::Cancelled(Some(r)) if r.aborted && r.progress.cursor == 1
    ));

    // Case 2: cancel_fn returns None -> falls back to last step snapshot.
    let job2 = BackgroundJob::new(7, true);
    assert!(job2.try_begin(2));
    let steps2 = Cell::new(0u64);
    let outcome2 = smol::block_on(drive_test_scrub(
        &job2,
        &shutdown,
        &steps2,
        |n| {
            assert!(job2.request_cancel());
            Ok(scrub_report(n, 5, false, &[42]))
        },
        |_| None,
    ));
    assert_eq!(steps2.get(), 1);
    assert!(matches!(
        outcome2,
        StepJobOutcome::Cancelled(Some(r)) if r.progress.cursor == 1
    ));
}

#[test]
fn drive_step_job_cancel_while_paused_wakes_and_cancels() {
    let h = spawn_paused_job_test(OpKind::Verify, 4, true);

    h.registry
        .apply_control(OpKind::Verify, JobAction::Cancel, &h.peek)
        .unwrap();
    let outcome = smol::block_on(h.exe.run(h.task));
    assert_eq!(
        h.steps_run.get(),
        1,
        "must not run another step after cancel"
    );
    assert!(h.cancel_called.get());
    assert!(matches!(
        outcome,
        StepJobOutcome::Cancelled(Some(r)) if r.progress.cursor == 1
    ));
}

#[test]
fn drive_step_job_shutdown_while_paused_wakes_and_interrupts() {
    let h = spawn_paused_job_test(OpKind::Scrub, 4, false);

    h.shutdown.set(true);
    h.registry.wake_all_for_shutdown();

    let outcome = smol::block_on(h.exe.run(h.task));
    assert_eq!(h.steps_run.get(), 1);
    assert!(
        !h.cancel_called.get(),
        "shutdown interrupt must not call cancel_fn"
    );
    assert!(matches!(
        outcome,
        StepJobOutcome::Interrupted(Some(r)) if r.progress.cursor == 1
    ));
}

#[test]
fn drive_step_job_propagates_step_error_with_last_snapshot() {
    let job = BackgroundJob::new(7, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);
    let steps = Cell::new(0u64);

    let outcome = smol::block_on(drive_test_scrub(
        &job,
        &shutdown,
        &steps,
        |n| {
            if n == 1 {
                Ok(scrub_report(1, 3, false, &[]))
            } else {
                Err(ArrayError::Geometry("injected step failure"))
            }
        },
        |_| None,
    ));

    assert_eq!(steps.get(), 2);
    match outcome {
        StepJobOutcome::Failed(Some(last), ArrayError::Geometry(msg)) => {
            assert_eq!(last.progress.cursor, 1);
            assert_eq!(msg, "injected step failure");
        }
        other => panic!("expected Failed with last snapshot, got {other:?}"),
    }
}

#[test]
fn job_registry_controls_and_outcome_visible_before_progress_clears() {
    let peek = test_peek();
    let registry = JobRegistry::new(77, 65536);

    // Boot recovery starts running with (boot_id=77, job_id=1) and appears in active progress.
    let active = registry.collect_active_progress();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].boot_id, 77);
    assert_eq!(active[0].job_id, 1);
    assert_eq!(active[0].snapshot.progress().kind, OpKind::Resync);

    // IdleClear slot rejects concurrent runs, allocates monotonic job_ids on record, and updates history.
    assert!(registry.try_begin_idle_clear());
    assert!(!registry.try_begin_idle_clear());
    let idle_done = registry.finish_idle_clear(3, JobTerminalState::Succeeded, 5);
    assert_eq!(idle_done.boot_id, 77);
    assert_eq!(idle_done.job_id, 2);
    assert!(registry.try_begin_idle_clear());
    let idle_done2 = registry.finish_idle_clear(3, JobTerminalState::Succeeded, 5);
    assert_eq!(idle_done2.boot_id, 77);
    assert_eq!(idle_done2.job_id, 3);

    // Non-controllable ops are rejected with InvalidRequest.
    for op in [OpKind::Resync, OpKind::IdleClear] {
        let err = registry
            .apply_control(op, JobAction::Pause, &peek)
            .unwrap_err();
        assert!(matches!(
            err,
            CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            }
        ));
    }

    // Idle controllable ops are rejected with NotFound.
    for op in [OpKind::Scrub, OpKind::Verify, OpKind::Rebuild] {
        let err = registry
            .apply_control(op, JobAction::Pause, &peek)
            .unwrap_err();
        assert!(matches!(
            err,
            CoordRpcError::Error {
                code: RpcErrorCode::NotFound,
                ..
            }
        ));
    }

    // Running job rejects duplicate Pause / unpaused Resume with InvalidState.
    let reb_id = registry
        .try_begin(&registry.rebuild)
        .expect("rebuild job_id");
    assert_eq!(reb_id, 4);
    assert!(registry.try_begin(&registry.rebuild).is_none());
    registry
        .rebuild
        .publish_snapshot(LiveJobSnapshot::Scrub(scrub_report(0, 10, false, &[])));
    let active = registry.collect_active_progress();
    assert_eq!(active.len(), 2);
    assert_eq!(active[1].boot_id, 77);
    assert_eq!(active[1].job_id, 4);
    assert!(
        registry
            .apply_control(OpKind::Rebuild, JobAction::Resume, &peek)
            .is_err()
    );
    registry
        .apply_control(OpKind::Rebuild, JobAction::Pause, &peek)
        .unwrap();
    assert!(matches!(
        registry.apply_control(OpKind::Rebuild, JobAction::Pause, &peek),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidState,
            ..
        })
    ));
    registry
        .apply_control(OpKind::Rebuild, JobAction::Resume, &peek)
        .unwrap();
    registry
        .apply_control(OpKind::Rebuild, JobAction::Cancel, &peek)
        .unwrap();
    assert!(registry.rebuild.is_cancelled());

    // Finishing a job via JobRegistry::finish_job records its CompletedJob
    // in history and clears active progress + running flag.
    let completed = CompletedJob {
        boot_id: 77,
        job_id: reb_id,
        outcome: JobOutcome::Scrub {
            report: scrub_report(2, 2, true, &[]),
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 42,
        finished_at_unix_ms: 0,
    };
    registry.finish_job(&registry.rebuild, completed.clone());
    assert!(!registry.rebuild.running());
    assert_eq!(registry.rebuild.job_id(), 0);
    assert!(registry.rebuild.op_progress(1).is_none());
    assert_eq!(registry.history_snapshot(), vec![completed, idle_done2]);
}

#[test]
fn drive_step_job_cancelled_error_does_not_call_cancel_fn() {
    let job = BackgroundJob::new(7, true);
    let shutdown = Cell::new(false);
    let calls = Cell::new(0u32);
    let cancel_called = Cell::new(false);

    let fut = drive_step_job(
        &job,
        &shutdown,
        None,
        |_| {
            let n = calls.get();
            calls.set(n + 1);
            async move {
                if n == 0 {
                    Ok(scrub_report(1, 4, false, &[]))
                } else {
                    Err(ArrayError::Cancelled)
                }
            }
        },
        || {
            cancel_called.set(true);
            Some(scrub_report(9, 9, true, &[]))
        },
        |r| LiveJobSnapshot::Scrub(r.clone()),
    );
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    let outcome = match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("drive_step_job unexpectedly parked"),
    };

    assert!(
        !cancel_called.get(),
        "cancel_fn must not run on ArrayError::Cancelled"
    );
    match outcome {
        StepJobOutcome::Cancelled(Some(r)) => {
            assert_eq!(r.progress.cursor, 1);
            assert_eq!(r.progress.total, 4);
        }
        other => panic!("expected Cancelled(Some(last)), got {other:?}"),
    }
}

#[test]
fn recovery_op_progress_uses_bytes_for_rate_and_eta_mid_region() {
    let region_size = 1 << 20;
    let job = BackgroundJob::new_boot_recovery(9, 1);
    job.started
        .set(Some(Instant::now() - std::time::Duration::from_secs(2)));

    // Mid-region progress: 0/1 regions finished, but 2_048_000 / 4_096_000 bytes done.
    job.publish_snapshot(LiveJobSnapshot::Resync(RecoveryReport {
        progress: Progress {
            kind: OpKind::Resync,
            unit: OpUnit::Regions,
            cursor: 0,
            total: 1,
            done: false,
        },
        bytes_rewritten: 450 * 4096,
        unrecoverable_bytes: 50 * 4096,
        total_bytes: 1000 * 4096,
        was_clean: false,
    }));
    let op = job
        .op_progress(region_size)
        .expect("recovery progress active");
    // 500 * 4096 = 2_048_000 bytes over ~2 s => ~1_024_000 B/s, ETA ~2000 ms.
    assert!(
        op.rate.bytes_per_sec >= 500_000 && op.rate.bytes_per_sec <= 1_100_000,
        "expected byte-based throughput ~1 MiB/s mid-region, got {:?}",
        op.rate
    );
    let eta = op.rate.eta_ms.expect("ETA must be computed mid-region");
    assert!(
        (1_500..=3_000).contains(&eta),
        "expected ETA ~2000 ms, got {eta} ms"
    );

    // Fallback when total_bytes == 0 uses region_size.
    job.publish_snapshot(LiveJobSnapshot::Resync(RecoveryReport {
        progress: Progress {
            kind: OpKind::Resync,
            unit: OpUnit::Regions,
            cursor: 1,
            total: 4,
            done: false,
        },
        bytes_rewritten: 0,
        unrecoverable_bytes: 0,
        total_bytes: 0,
        was_clean: false,
    }));
    let fallback = job
        .op_progress(region_size)
        .expect("fallback progress active");
    assert!(
        fallback.rate.bytes_per_sec >= 200_000,
        "expected region-based fallback rate, got {:?}",
        fallback.rate
    );
    assert!(fallback.rate.eta_ms.is_some());
}

#[test]
fn job_registry_release_idle_clear_preserves_history_and_releases_slot() {
    let registry = JobRegistry::new(55, 65536);

    // 1. Real clear allocates job_id=2, records history, and releases the slot.
    assert!(registry.try_begin_idle_clear());
    let cleared_job = registry.finish_idle_clear(2, JobTerminalState::Succeeded, 12);
    assert_eq!(cleared_job.boot_id, 55);
    assert_eq!(cleared_job.job_id, 2);
    assert_eq!(registry.history_snapshot(), vec![cleared_job.clone()]);

    // 2. No-op pass releases the slot WITHOUT clobbering history OR burning a job_id.
    assert!(registry.try_begin_idle_clear());
    assert!(!registry.try_begin_idle_clear());
    registry.release_idle_clear();
    assert_eq!(registry.history_snapshot(), vec![cleared_job]);

    // 3. Slot is free again; a failed IdleClear gets job_id=3 (not 4) and IS recorded.
    assert!(registry.try_begin_idle_clear());
    let failed_job = registry.finish_idle_clear(
        0,
        JobTerminalState::Failed {
            message: "injected intent EIO".into(),
        },
        3,
    );
    assert_eq!(failed_job.boot_id, 55);
    assert_eq!(failed_job.job_id, 3);
    assert_eq!(registry.history_snapshot(), vec![failed_job]);
    assert!(registry.try_begin_idle_clear());
    registry.release_idle_clear();
}

#[test]
fn guest_io_activity_paces_while_active_or_in_cooldown_and_resets_when_idle() {
    let activity = Rc::new(GuestIoActivity::with_params(
        Duration::from_millis(50),
        Duration::from_millis(2),
    ));
    let t0 = Instant::now();
    assert!(!activity.is_busy_at(t0));
    assert_eq!(activity.step_bytes(), SWEEP_CHUNK_BYTES);
    assert_eq!(activity.pause_duration(), None);

    // Overlapping foreground I/Os keep `is_busy` true until the last guard drops.
    let g1 = activity.enter();
    let g2 = activity.enter();
    assert!(activity.is_busy());
    assert_eq!(activity.step_bytes(), THROTTLED_STEP_BYTES);
    assert_eq!(activity.pause_duration(), Some(Duration::from_millis(2)));

    drop(g1);
    assert!(activity.is_busy());
    assert!(activity.last_completed.get().is_none());

    drop(g2);
    let done_at = activity
        .last_completed
        .get()
        .expect("last_completed stamped");
    assert!(activity.is_busy_at(done_at + Duration::from_millis(25)));
    assert!(!activity.is_busy_at(done_at + Duration::from_millis(50)));
    assert!(
        activity.last_completed.get().is_none(),
        "expired cooldown must clear last_completed so idle checks skip clock reads"
    );
    assert_eq!(activity.step_bytes(), SWEEP_CHUNK_BYTES);
    assert_eq!(activity.pause_duration(), None);
}

#[test]
fn drive_step_job_adjusts_step_budget_for_guest_activity_and_interrupts_pause_immediately() {
    // 1. Step budget dynamically switches 256 KiB -> 64 KiB under guest I/O and back.
    let activity = Rc::new(GuestIoActivity::with_params(
        Duration::ZERO,
        Duration::from_millis(1),
    ));
    let pacer = JobPacer::new_without_doorbell(Rc::clone(&activity));
    let job = BackgroundJob::new(11, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);
    let budgets = RefCell::new(Vec::new());
    let active_guard: RefCell<Option<GuestIoGuard>> = RefCell::new(None);
    let step_idx = Cell::new(0u64);

    let outcome = smol::block_on(drive_step_job(
        &job,
        &shutdown,
        Some(&pacer),
        |step_bytes| {
            budgets.borrow_mut().push(step_bytes);
            let n = step_idx.get() + 1;
            step_idx.set(n);
            if n == 1 {
                *active_guard.borrow_mut() = Some(activity.enter());
            } else if n == 2 {
                *active_guard.borrow_mut() = None;
            }
            std::future::ready(Ok(scrub_report(n, 3, n >= 3, &[])))
        },
        || None,
        |r| LiveJobSnapshot::Scrub(r.clone()),
    ));
    assert!(matches!(outcome, StepJobOutcome::Done(_)));
    assert_eq!(
        *budgets.borrow(),
        vec![SWEEP_CHUNK_BYTES, THROTTLED_STEP_BYTES, SWEEP_CHUNK_BYTES]
    );

    // 2. Cancel and shutdown must wake a parked throttle timer immediately
    //    (never waiting out a long step_pause).
    for trigger_cancel in [true, false] {
        let exe = smol::LocalExecutor::new();
        let slow_activity = Rc::new(GuestIoActivity::with_params(
            Duration::from_secs(10),
            Duration::from_secs(10),
        ));
        let _held = slow_activity.enter();
        let slow_pacer = Rc::new(JobPacer::new_without_doorbell(Rc::clone(&slow_activity)));
        let slow_job = Rc::new(BackgroundJob::new(12, true));
        assert!(slow_job.try_begin(1));
        let sd = Rc::new(Cell::new(false));

        let job_t = Rc::clone(&slow_job);
        let sd_t = Rc::clone(&sd);
        let pacer_t = Rc::clone(&slow_pacer);
        let steps = Rc::new(Cell::new(0u64));
        let steps_t = Rc::clone(&steps);

        let task = exe.spawn(async move {
            drive_step_job(
                &job_t,
                &sd_t,
                Some(&pacer_t),
                |_| {
                    let n = steps_t.get() + 1;
                    steps_t.set(n);
                    std::future::ready(Ok(scrub_report(n, 5, false, &[])))
                },
                || Some(scrub_report(steps_t.get(), 5, false, &[])),
                |r| LiveJobSnapshot::Scrub(r.clone()),
            )
            .await
        });

        while exe.try_tick() {}
        assert_eq!(steps.get(), 1);
        assert!(
            !task.is_finished(),
            "job must be parked in ThrottleWait after step 1"
        );

        let t0 = Instant::now();
        if trigger_cancel {
            assert!(slow_job.request_cancel());
        } else {
            sd.set(true);
            slow_job.wake_for_shutdown();
        }
        let out = smol::block_on(exe.run(task));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "throttle pause must wake immediately on cancel/shutdown, took {:?}",
            t0.elapsed()
        );
        assert_eq!(steps.get(), 1);
        if trigger_cancel {
            assert!(matches!(out, StepJobOutcome::Cancelled(Some(_))));
        } else {
            assert!(matches!(out, StepJobOutcome::Interrupted(Some(_))));
        }
    }

    // 3. Pause arriving while parked in ThrottleWait must wake immediately,
    //    run `post_step` + pause flush checkpoint, and then park cleanly in
    //    `wait_if_paused` until resumed (which clears `clean_pause` before
    //    running step 2).
    {
        struct PauseThrottleStepper {
            steps: Rc<Cell<u64>>,
            flushes: Rc<RefCell<Vec<(u64, bool)>>>,
            resume_clears: Rc<Cell<u64>>,
        }
        impl CheckpointedStepper for PauseThrottleStepper {
            type Report = ScrubReport;
            fn to_snapshot(&self, r: &ScrubReport) -> LiveJobSnapshot {
                LiveJobSnapshot::Scrub(r.clone())
            }
            async fn clear_clean_pause_on_resume(&self) {
                self.resume_clears.set(self.resume_clears.get() + 1);
            }
            async fn step_core(&self, _step_bytes: u64) -> Result<ScrubReport, ArrayError> {
                let n = self.steps.get() + 1;
                self.steps.set(n);
                Ok(scrub_report(n, 2, n >= 2, &[]))
            }
            async fn flush_and_checkpoint(
                &self,
                cursor: u64,
                clean_pause: bool,
            ) -> CheckpointFlushResult {
                self.flushes.borrow_mut().push((cursor, clean_pause));
                CheckpointFlushResult {
                    persisted_all_targets: true,
                    cadence_cursor: cursor,
                    wrote_clean_pause: clean_pause,
                }
            }
        }

        let exe = smol::LocalExecutor::new();
        let slow_activity = Rc::new(GuestIoActivity::with_params(
            Duration::from_secs(10),
            Duration::from_secs(10),
        ));
        let _held = slow_activity.enter();
        let slow_pacer = Rc::new(JobPacer::new_without_doorbell(Rc::clone(&slow_activity)));
        let slow_job = Rc::new(BackgroundJob::new(13, true));
        assert!(slow_job.try_begin(1));
        let sd = Rc::new(Cell::new(false));
        let steps = Rc::new(Cell::new(0u64));
        let flushes = Rc::new(RefCell::new(Vec::new()));
        let resume_clears = Rc::new(Cell::new(0u64));

        let job_t = Rc::clone(&slow_job);
        let sd_t = Rc::clone(&sd);
        let pacer_t = Rc::clone(&slow_pacer);
        let stepper = PauseThrottleStepper {
            steps: Rc::clone(&steps),
            flushes: Rc::clone(&flushes),
            resume_clears: Rc::clone(&resume_clears),
        };

        let task = exe.spawn(async move {
            let cadence = CheckpointCadence::new(0, u64::MAX, Duration::from_secs(60));
            drive_checkpointed_steps(&stepper, &job_t, &sd_t, Some(&pacer_t), &cadence).await
        });

        while exe.try_tick() {}
        assert_eq!(steps.get(), 1);
        assert!(flushes.borrow().is_empty());

        assert!(slow_job.request_pause());
        while exe.try_tick() {}
        assert_eq!(
            *flushes.borrow(),
            vec![(1, true)],
            "Pause arriving during ThrottleWait must write pause checkpoint before parking"
        );
        assert_eq!(steps.get(), 1, "must stay parked until resumed");
        assert!(!task.is_finished());

        assert!(slow_job.request_resume());
        let out = smol::block_on(exe.run(task));
        assert_eq!(resume_clears.get(), 1);
        assert!(matches!(out, StepJobOutcome::Done(r) if r.progress.cursor == 2));
    }
}

#[test]
fn multi_target_reconcile_and_terminal_resolution() {
    let targets: Vec<(DiskRef, Cell<TargetResolution>)> = vec![
        (DiskRef::Data(0), Cell::new(TargetResolution::Promoted)), // already resolved -> skipped
        (DiskRef::Data(1), Cell::new(TargetResolution::Active)),
        (DiskRef::Data(2), Cell::new(TargetResolution::Active)),
        (DiskRef::Data(3), Cell::new(TargetResolution::Active)),
        (DiskRef::Data(4), Cell::new(TargetResolution::Active)),
    ];
    let disk_health = |dref| match dref {
        DiskRef::Data(0) | DiskRef::Data(1) => Some(DiskHealth::Healthy),
        DiskRef::Data(2) => Some(DiskHealth::ClearingFailed),
        DiskRef::Data(3) => Some(DiskHealth::Clearing),
        // Data(4) absent -> treated as failed.
        _ => None,
    };
    let promoted = RefCell::new(Vec::new());
    let failed = RefCell::new(Vec::new());

    smol::block_on(reconcile_target_transitions(
        &targets,
        |t| t.0,
        |t| t.1.get(),
        disk_health,
        |idx| {
            let promoted = &promoted;
            let targets = &targets;
            async move {
                promoted.borrow_mut().push(idx);
                targets[idx].1.set(TargetResolution::Promoted);
            }
        },
        |idx| {
            let failed = &failed;
            let targets = &targets;
            async move {
                failed.borrow_mut().push(idx);
                targets[idx].1.set(TargetResolution::Failed);
            }
        },
    ));
    assert_eq!(*promoted.borrow(), vec![1]);
    assert_eq!(*failed.borrow(), vec![2, 4]);
    assert_eq!(targets[3].1.get(), TargetResolution::Active);

    // Terminal precedence: commit errors beat runtime failures; partial failure notes survivors.
    assert_eq!(
        resolve_multi_target_terminal(
            "online clear",
            [
                ("d0", TargetResolution::Promoted),
                ("d1", TargetResolution::Promoted),
                ("d2", TargetResolution::Promoted),
            ],
            &[],
        ),
        JobTerminalState::Succeeded
    );
    assert_eq!(
        resolve_multi_target_terminal(
            "online clear",
            [
                ("d0", TargetResolution::Promoted),
                ("d1", TargetResolution::Failed),
                ("d2", TargetResolution::Failed),
            ],
            &["d0: commit err".into()],
        ),
        JobTerminalState::Failed {
            message: "online clear completed but promotion failed: d0: commit err".into(),
        }
    );
    assert_eq!(
        resolve_multi_target_terminal(
            "parity sync",
            [
                ("d0", TargetResolution::Promoted),
                ("d1", TargetResolution::Failed),
                ("d2", TargetResolution::Promoted),
            ],
            &[],
        ),
        JobTerminalState::Failed {
            message: "parity sync failed on d1; remaining targets completed".into(),
        }
    );
    assert_eq!(
        resolve_multi_target_terminal("parity sync", [("p1", TargetResolution::Failed)], &[]),
        JobTerminalState::Failed {
            message: "parity sync failed on p1".into(),
        }
    );
}

#[test]
fn checkpoint_cadence_retry_cooldown_avoids_flush_storm_and_retries_after_backoff() {
    let job = BackgroundJob::new(1, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);

    // 1. Cooldown clamps at 5 s for large `time_threshold` and suppresses
    //    immediate per-step flush storms while never blocking Pause/Shutdown.
    let long_cadence = CheckpointCadence::new(0, 1024, Duration::from_secs(60));
    assert_eq!(long_cadence.retry_cooldown(), Duration::from_secs(5));
    assert_eq!(
        long_cadence.evaluate(1024, &job, &shutdown),
        CheckpointAction::Periodic
    );
    long_cadence.mark_attempt_failed();
    assert_eq!(
        long_cadence.evaluate(1024 + 256, &job, &shutdown),
        CheckpointAction::None,
        "failed checkpoint must not hammer flush() on the next 256 KiB step"
    );
    assert!(job.request_pause());
    assert_eq!(
        long_cadence.evaluate(1024 + 256, &job, &shutdown),
        CheckpointAction::Pause,
        "retry cooldown must never suppress Pause checkpoints"
    );
    assert!(job.request_resume());
    shutdown.set(true);
    assert_eq!(
        long_cadence.evaluate(1024 + 256, &job, &shutdown),
        CheckpointAction::DeferShutdown
    );
    shutdown.set(false);

    // 2. Small `time_threshold` bounds retry cooldown to `time_threshold`,
    //    retrying promptly once elapsed and resetting once checkpoint succeeds.
    let short_cadence = CheckpointCadence::new(0, 1024, Duration::from_millis(25));
    assert_eq!(short_cadence.retry_cooldown(), Duration::from_millis(25));
    assert_eq!(
        short_cadence.evaluate(1024, &job, &shutdown),
        CheckpointAction::Periodic
    );
    short_cadence.mark_attempt_failed();
    assert_eq!(
        short_cadence.evaluate(1280, &job, &shutdown),
        CheckpointAction::None
    );
    std::thread::sleep(Duration::from_millis(35));
    assert_eq!(
        short_cadence.evaluate(1280, &job, &shutdown),
        CheckpointAction::Periodic,
        "must retry once bounded cooldown elapses without waiting for another bytes_threshold"
    );
    short_cadence.mark_checkpointed(1280, false);
    assert_eq!(
        short_cadence.evaluate(1280 + 512, &job, &shutdown),
        CheckpointAction::None
    );
    assert_eq!(
        short_cadence.evaluate(1280 + 1024, &job, &shutdown),
        CheckpointAction::Periodic
    );
}

#[test]
fn checkpoint_cadence_record_flush_handles_all_success_and_clean_pause_combinations() {
    let job = BackgroundJob::new(2, true);
    assert!(job.try_begin(1));
    let shutdown = Cell::new(false);
    let cadence = CheckpointCadence::new(0, 1024, Duration::from_secs(60));

    // 1. All targets persisted with clean_pause = false (periodic OR pause with core_ok = false):
    //    advances cadence cursor cleanly without arming resume clear.
    cadence.record_flush(CheckpointFlushResult {
        persisted_all_targets: true,
        cadence_cursor: 1024,
        wrote_clean_pause: false,
    });
    assert!(!cadence.take_resumed_from_pause());
    assert_eq!(
        cadence.evaluate(1024 + 512, &job, &shutdown),
        CheckpointAction::None
    );
    assert_eq!(
        cadence.evaluate(2048, &job, &shutdown),
        CheckpointAction::Periodic
    );

    // 2. All targets persisted with clean_pause = true:
    //    advances cadence cursor and arms one-shot `take_resumed_from_pause`.
    cadence.record_flush(CheckpointFlushResult {
        persisted_all_targets: true,
        cadence_cursor: 2048,
        wrote_clean_pause: true,
    });
    assert!(cadence.take_resumed_from_pause());
    assert!(!cadence.take_resumed_from_pause());
    assert_eq!(
        cadence.evaluate(2048 + 512, &job, &shutdown),
        CheckpointAction::None
    );

    // 3. Failed flush with wrote_clean_pause = false:
    //    holds cursor, arms retry cooldown, does NOT arm resume clear.
    cadence.record_flush(CheckpointFlushResult {
        persisted_all_targets: false,
        cadence_cursor: 3072,
        wrote_clean_pause: false,
    });
    assert!(!cadence.take_resumed_from_pause());
    assert_eq!(
        cadence.evaluate(4096, &job, &shutdown),
        CheckpointAction::None,
        "failed flush must activate retry cooldown"
    );

    // 4. Failed flush with wrote_clean_pause = true (partial clean pause or
    //    failed checkpoints.state fdatasync): holds cursor, arms retry cooldown,
    //    AND arms `take_resumed_from_pause` so resume clears `clean_pause = false`.
    cadence.record_flush(CheckpointFlushResult {
        persisted_all_targets: false,
        cadence_cursor: 4096,
        wrote_clean_pause: true,
    });
    assert!(cadence.take_resumed_from_pause());
    assert!(!cadence.take_resumed_from_pause());
    assert_eq!(
        cadence.evaluate(8192, &job, &shutdown),
        CheckpointAction::None,
        "partial clean-pause failure must keep retry cooldown active"
    );
}

#[test]
fn drive_checkpointed_steps_honors_pause_preempt_and_shutdown_latched_during_post_step() {
    #[derive(Clone, Copy)]
    enum PostStepSignal {
        PauseOnStep1,
        PreemptOnStep1,
        ShutdownOnStep1,
    }

    struct SignalInPostStepStepper {
        job: Rc<BackgroundJob>,
        shutdown: Rc<Cell<bool>>,
        signal: PostStepSignal,
        steps: Rc<Cell<u64>>,
        flushes: Rc<RefCell<Vec<(u64, bool)>>>,
        resume_clears: Rc<Cell<u64>>,
    }

    impl CheckpointedStepper for SignalInPostStepStepper {
        type Report = ScrubReport;

        fn to_snapshot(&self, r: &ScrubReport) -> LiveJobSnapshot {
            LiveJobSnapshot::Scrub(r.clone())
        }

        async fn clear_clean_pause_on_resume(&self) {
            self.resume_clears.set(self.resume_clears.get() + 1);
        }

        async fn step_core(&self, _step_bytes: u64) -> Result<ScrubReport, ArrayError> {
            let n = self.steps.get() + 1;
            self.steps.set(n);
            Ok(scrub_report(n * 1024, 2048, n >= 2, &[]))
        }

        async fn post_step(&self, cursor: u64) {
            if cursor == 1024 {
                match self.signal {
                    PostStepSignal::PauseOnStep1 => assert!(self.job.request_pause()),
                    PostStepSignal::PreemptOnStep1 => assert!(self.job.request_preempt()),
                    PostStepSignal::ShutdownOnStep1 => self.shutdown.set(true),
                }
            }
        }

        async fn flush_and_checkpoint(
            &self,
            cursor: u64,
            clean_pause: bool,
        ) -> CheckpointFlushResult {
            self.flushes.borrow_mut().push((cursor, clean_pause));
            CheckpointFlushResult {
                persisted_all_targets: true,
                cadence_cursor: cursor,
                wrote_clean_pause: clean_pause,
            }
        }
    }

    // Case A: Pause latched DURING `post_step` (with bytes_threshold unreachable)
    // must immediately run `flush_and_checkpoint(clean_pause = true)` on that
    // same step before parking, and clear `clean_pause` upon resume.
    {
        let exe = smol::LocalExecutor::new();
        let job = Rc::new(BackgroundJob::new(20, true));
        assert!(job.try_begin(1));
        let shutdown = Rc::new(Cell::new(false));
        let steps = Rc::new(Cell::new(0u64));
        let flushes = Rc::new(RefCell::new(Vec::new()));
        let resume_clears = Rc::new(Cell::new(0u64));

        let job_t = Rc::clone(&job);
        let sd_t = Rc::clone(&shutdown);
        let stepper = SignalInPostStepStepper {
            job: Rc::clone(&job),
            shutdown: Rc::clone(&shutdown),
            signal: PostStepSignal::PauseOnStep1,
            steps: Rc::clone(&steps),
            flushes: Rc::clone(&flushes),
            resume_clears: Rc::clone(&resume_clears),
        };
        let task = exe.spawn(async move {
            let cadence = CheckpointCadence::new(0, u64::MAX, Duration::from_secs(60));
            drive_checkpointed_steps(&stepper, &job_t, &sd_t, None, &cadence).await
        });

        while exe.try_tick() {}
        assert_eq!(steps.get(), 1);
        assert_eq!(
            *flushes.borrow(),
            vec![(1024, true)],
            "Pause latched during post_step must flush clean-pause checkpoint immediately"
        );
        assert!(!task.is_finished(), "must park at wait_if_paused");

        assert!(job.request_resume());
        let out = smol::block_on(exe.run(task));
        assert_eq!(resume_clears.get(), 1);
        assert_eq!(steps.get(), 2);
        assert!(matches!(out, StepJobOutcome::Done(r) if r.progress.cursor == 2048));
    }

    // Case B & C: Preempt or Shutdown latched DURING `post_step` (even when
    // cursor >= bytes_threshold would otherwise trigger Periodic) must defer
    // flushing (`0` flush calls) and immediately return Interrupted.
    for signal in [
        PostStepSignal::PreemptOnStep1,
        PostStepSignal::ShutdownOnStep1,
    ] {
        let job = Rc::new(BackgroundJob::new(21, true));
        assert!(job.try_begin(1));
        let shutdown = Rc::new(Cell::new(false));
        let steps = Rc::new(Cell::new(0u64));
        let flushes = Rc::new(RefCell::new(Vec::new()));
        let resume_clears = Rc::new(Cell::new(0u64));
        let stepper = SignalInPostStepStepper {
            job: Rc::clone(&job),
            shutdown: Rc::clone(&shutdown),
            signal,
            steps: Rc::clone(&steps),
            flushes: Rc::clone(&flushes),
            resume_clears: Rc::clone(&resume_clears),
        };
        let cadence = CheckpointCadence::new(0, 512, Duration::from_secs(60));
        let out = smol::block_on(drive_checkpointed_steps(
            &stepper, &job, &shutdown, None, &cadence,
        ));
        assert_eq!(steps.get(), 1);
        assert!(
            flushes.borrow().is_empty(),
            "Preempt/Shutdown latched during post_step must suppress periodic flush"
        );
        assert_eq!(resume_clears.get(), 0);
        assert!(matches!(
            out,
            StepJobOutcome::Interrupted(Some(r)) if r.progress.cursor == 1024
        ));
    }
}
