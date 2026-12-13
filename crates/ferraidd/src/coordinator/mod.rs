//! The array coordinator: one thread owning the `ArrayCore` and everything
//! stateful — all member-disk IO (via its own io_uring), the per-parity-disk
//! write-intent logs (tail metadata windows of the same disks), the mirrored
//! on-disk config, stripe locks, and stats.
//!
//! ublk queue threads forward every guest op here through the mailbox +
//! eventfd doorbell, and completions travel back through per-queue
//! [`QueueBridge`]s that wake the queue's own ring — that transport and its
//! message/wire types all live in the [`mailbox`] child module. The loop:
//!
//! ```text
//! loop {
//!     drain mailbox → spawn op futures on the LocalExecutor
//!     tick executor until stalled
//!     break if shutting down and quiescent
//!     submit_and_drain the ring (blocks: IO CQEs and/or doorbell)
//! }
//! ```
//!
//! Liveness: ALL IO — guest data, parity, and intent-log metadata — goes
//! through `UringDev` handles on the coordinator's own ring, so a stalled
//! executor always implies either an in-flight ring op (its CQE resumes us)
//! or idleness (the armed doorbell resumes us). Crash recovery is no
//! exception: it runs as an `inflight`-counted driver task spawned before
//! the service loop starts, and its IO parks on the same ring, so the
//! loop's ordinary CQE/doorbell wakeups cover it — which is what lets
//! `Status` (and a clean `Shutdown`) be served WHILE a multi-hour initial
//! sync is still running. A background ticker thread feeds `CoordMsg::Tick`
//! through the ordinary mailbox for dwell-based lazy intent clearing;
//! wall-clock time exists only in that thread, never in the core.
//!
//! Identity now lives on the disks: [`spawn`] takes the member device PATHS
//! (assembly must happen on the coordinator thread — `UringDev` is
//! `Rc`-based and `!Send`), runs [`crate::discovery::assemble`], and owns
//! the resulting [`ConfigMirror`]. Admin verbs that change membership
//! (`Fail`, `Replace`, `Reattach`) commit through the mirror, and the `Tick`
//! handler additionally reconciles RUNTIME (IO-induced) member failures into
//! it (see [`CoordState::reconcile_failed_members`]).

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;

use anyhow::{Context, Result};
use ferraid_common::array::{
    ArrayCore, ArrayError, DiskHealth, OpKind, OpUnit, Progress, RecoveryReport,
};
use ferraid_common::blockdev::AlignedBuf;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::{Guid, MemberState};
use ferraid_common::status::{
    ArrayState, ArrayStatus, IdleClearSummary, MemberStatus, OpProgress, RebuildSummary,
    RecoverySummary, ScrubSummary,
};

use crate::uring_dev::{UringDev, UringReactor};

mod boot;
mod config;
mod jobs;
mod mailbox;
mod replace;

pub(crate) use boot::drive_to_completion;
use boot::{AssembledInfo, assemble_core};
pub use boot::{BootWaiter, CoordinatorBoot, RecoveryOutcome};
use config::ConfigManager;
use jobs::{BackgroundJob, ScrubRunOutcome, run_scrub};
pub use mailbox::{CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp};
use replace::ReplaceJob;

type Dev = WindowedDev<UringDev>;
type Core = ArrayCore<Dev>;

/// Dwell before an idle dirty region is durably cleared, and the tick cadence
/// that drives it.
const DWELL_MS: u64 = 10_000;
const TICK_MS: u64 = 2_000;

/// Spawn the coordinator: assembles the pool from the given member device
/// paths (anchors + mirrored config) and opens the metadata stores, then
/// enters the mailbox service loop with crash recovery running as a
/// background driver task. Returns as soon as assembly succeeded — BEFORE
/// recovery completes — so the caller can serve `Status` (state
/// "recovering") during a long initial sync; `CoordinatorBoot::waiter`
/// yields when the array is ready for IO.
///
/// Assembly happens ON the coordinator thread: `UringDev` handles are
/// `Rc`-based and cannot cross threads, so only the paths do.
pub fn spawn(devices: Vec<PathBuf>, allow_degraded: bool) -> Result<CoordinatorBoot> {
    let handle = CoordHandle::new()?;

    let (assembled_tx, assembled_rx) = mpsc::channel::<Result<AssembledInfo, String>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<RecoveryOutcome, String>>();
    let thread_handle = handle.clone();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(
                devices,
                allow_degraded,
                thread_handle,
                assembled_tx.clone(),
                ready_tx.clone(),
            );
            if let Err(e) = &res {
                // Whichever stage already reported ignores its send; whichever
                // is still waiting gets unblocked with the error.
                let msg = format!("{e:#}");
                let _ = assembled_tx.send(Err(msg.clone()));
                let _ = ready_tx.send(Err(msg));
            }
            res
        })
        .context("spawn coordinator thread")?;

    match assembled_rx.recv() {
        Ok(Ok(info)) => Ok(CoordinatorBoot {
            handle,
            join,
            vdev_sizes: info.vdev_sizes,
            vdev_io_aligns: info.vdev_io_aligns,
            vdev_names: info.vdev_names,
            meta: info.meta,
            seqno: info.seqno,
            waiter: BootWaiter { rx: ready_rx },
        }),
        Ok(Err(e)) => Err(anyhow::anyhow!("coordinator failed to start: {e}")),
        Err(_) => Err(anyhow::anyhow!("coordinator died before ready")),
    }
}

fn err_to_result(e: &ArrayError) -> i32 {
    match e {
        ArrayError::InvalidRequest | ArrayError::NoSuchDevice => -libc::EINVAL,
        _ => -libc::EIO,
    }
}

/// All coordinator-owned state, bundled so the service loop and each message
/// handler clone only the `Rc` handles they need instead of threading a dozen
/// locals through the loop. Lives on (and never leaves) the coordinator
/// thread; every field is single-threaded `Rc`/`Cell`/`RefCell`.
struct CoordState {
    core: Rc<Core>,
    exe: Rc<smol::LocalExecutor<'static>>,
    reactor: UringReactor,
    /// Outstanding driver/op tasks; a clean `Shutdown` waits for this to hit 0
    /// (with the ring idle). Every spawned task is counted via [`Self::spawn`].
    inflight: Rc<Cell<usize>>,
    /// The mirrored-config concern: single-flight mirror, committed-doc cache,
    /// live fan-out set, and member→device-path map (see [`ConfigManager`]).
    config: Rc<ConfigManager>,
    /// The rebuild job: at-most-one replace/rebuild running (a second
    /// concurrent replace is rejected on `try_begin`), in-flight progress,
    /// and the last completed outcome ([`RebuildSummary`]).
    rebuild: Rc<BackgroundJob<RebuildSummary>>,
    /// The scrub job: at-most-one-running, in-flight progress, last summary.
    scrub: Rc<BackgroundJob<ScrubSummary>>,
    /// This boot's recovery as the same tracker shape as rebuild/scrub, born
    /// running (`BackgroundJob::new_running`): while `running()`,
    /// content-touching admin verbs are rejected, `Tick`'s dwell clearing is
    /// suppressed, and guest IO cannot arrive; the driver's `finish` records
    /// the [`RecoverySummary`] outcome.
    recovery: Rc<BackgroundJob<RecoverySummary>>,
    /// The dwell-based idle-clear driver: at-most-one in flight (no
    /// meaningful progress; the last outcome surfaces failures in status
    /// instead of only the log).
    idle_clear: Rc<BackgroundJob<IdleClearSummary>>,
    /// Mirror of the loop's `shutting_down`, observed by the recovery driver.
    shutdown_flag: Rc<Cell<bool>>,
    /// Each data member's USABLE length, in `DiskRef::Data` order (for
    /// `Status`, and the size a data spare must be able to expose).
    vdev_sizes: Vec<u64>,
    iparams: ferraid_common::intent::IntentParams,
    array_guid: Guid,
    /// Parity cover in bytes: the usable prefix every parity member (and so
    /// every parity spare) must provide.
    parity_cover: u64,
    scrub_total_granules: u64,
}

impl CoordState {
    /// Spawn a detached task that is counted in `inflight` for the whole of its
    /// life: bump the counter, run `fut`, decrement when it completes. This is
    /// the single place the liveness invariant (a clean `Shutdown` waits for
    /// every in-flight task) is enforced — handlers never touch `inflight`.
    fn spawn(&self, fut: impl std::future::Future<Output = ()> + 'static) {
        self.inflight.set(self.inflight.get() + 1);
        let inflight = self.inflight.clone();
        self.exe
            .spawn(async move {
                fut.await;
                inflight.set(inflight.get() - 1);
            })
            .detach();
    }

    fn handle(&self, msg: CoordMsg, shutting_down: &mut bool) {
        match msg {
            CoordMsg::Io {
                vdev,
                tag,
                op,
                reply,
            } => self.on_io(vdev, tag, op, reply),
            CoordMsg::Settle { done } => self.on_settle(done),
            CoordMsg::Status { done } => self.on_status(done),
            CoordMsg::Fail { disk, done } => self.on_fail(disk, done),
            CoordMsg::Replace { disk, path, done } => self.on_replace(disk, path, done),
            CoordMsg::Reattach { disk, done } => self.on_reattach(disk, done),
            CoordMsg::Scrub { done } => self.on_scrub(done),
            CoordMsg::Tick { now_ms } => self.on_tick(now_ms),
            CoordMsg::Shutdown => {
                *shutting_down = true;
                self.shutdown_flag.set(true);
            }
        }
    }

    /// Guest data path: run one forwarded ublk op through `ArrayCore` and hand
    /// the result back via the originating queue's `QueueBridge`.
    fn on_io(&self, vdev: usize, tag: u16, op: VdevOp, reply: Arc<QueueBridge>) {
        if self.recovery.running() {
            // The ublk vdevs are created only after recovery completes, so
            // guest IO cannot arrive here.
            debug_assert!(false, "guest IO during recovery (no vdevs should exist)");
            drop(op);
            reply.complete(IoReply {
                tag,
                result: -libc::EIO,
                data: None,
            });
            return;
        }
        let core = self.core.clone();
        self.spawn(async move {
            let (result, data) = handle_io(&core, vdev, op).await;
            reply.complete(IoReply { tag, result, data });
        });
    }

    fn on_settle(&self, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        let core = self.core.clone();
        self.spawn(async move {
            let res = core.settle().await.map_err(|e| e.to_string());
            let _ = done.send(res);
        });
    }

    /// Lock-free `Status`: builds the shared [`ArrayStatus`] document inline
    /// (never spawned, no IO) so it answers even while recovery runs. This is
    /// the ONE place config identity, core health, and per-disk metrics are
    /// joined; everything downstream (wire, CLI) carries the document as-is.
    fn on_status(&self, done: mpsc::Sender<ArrayStatus>) {
        let (doc, seqno) = self.config.current();
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let members: Vec<MemberStatus> = self
            .config
            .member_statuses()
            .into_iter()
            .map(|m| {
                // A dref the core doesn't know (config/core divergence
                // mid-commit) reads Failed — the conservative answer.
                let h = health
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .map(|&(_, h)| h)
                    .unwrap_or(DiskHealth::Failed);
                let metrics = disk_metrics
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .map(|&(_, mm)| mm)
                    .unwrap_or_default();
                let size_bytes = match m.dref {
                    DiskRef::Data(i) => self.vdev_sizes.get(i as usize).copied().unwrap_or(0),
                    DiskRef::Parity(_) => self.parity_cover,
                };
                MemberStatus {
                    name: m.name,
                    guid: m.guid,
                    role: m.role,
                    state: m.state,
                    dref: m.dref,
                    dev_path: m.dev_path,
                    health: h,
                    size_bytes,
                    metrics,
                }
            })
            .collect();
        let ops: Vec<OpProgress> = [
            (
                self.recovery.progress(),
                self.recovery.elapsed_ms(),
                self.recovery.live_counters(),
            ),
            (
                self.rebuild.progress(),
                self.rebuild.elapsed_ms(),
                self.rebuild.live_counters(),
            ),
            (
                self.scrub.progress(),
                self.scrub.elapsed_ms(),
                self.scrub.live_counters(),
            ),
        ]
        .into_iter()
        .filter_map(|(p, elapsed_ms, (repaired_parity, read_errors))| {
            p.map(|progress| OpProgress {
                progress,
                elapsed_ms,
                repaired_parity,
                read_errors,
            })
        })
        .collect();
        let state = ArrayState::derive(self.recovery.running(), members.iter().map(|m| m.health));
        let _ = done.send(ArrayStatus {
            array_name: doc.array_name.clone(),
            array_guid: doc.array_guid,
            config_seqno: seqno,
            state,
            stats: self.core.stats(),
            dirty_regions: self.core.dirty_region_union().count_ones(),
            members,
            ops,
            last_rebuild: self.rebuild.last(),
            last_scrub: self.scrub.last(),
            last_recovery: self.recovery.last(),
            last_idle_clear: self.idle_clear.last(),
            granule_size: self.core.layout().granule_size(),
            region_size: self.core.layout().region_size(),
            parity_cover: self.parity_cover,
        });
    }

    fn on_fail(&self, disk: String, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        let (dref, guid, _role) = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                let _ = done.send(Err(e));
                return;
            }
        };
        // Failing a disk is a synchronous state flip in the core; the durable
        // state flip (and dropping the disk from the config fan-out — a failed
        // disk is never written again) commits async.
        self.core.fail_disk(dref);
        self.config.drop_from_fanout(guid);
        let config = self.config.clone();
        self.spawn(async move {
            let res = config
                .commit(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == guid) {
                        mm.state = MemberState::Failed;
                    }
                })
                .await
                .map(|_| ());
            let _ = done.send(res);
        });
    }

    fn on_replace(&self, disk: String, path: PathBuf, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        // Claim the single rebuild slot BEFORE the other pre-checks (mirrors
        // `on_scrub`): a second concurrent replace is cleanly rejected here
        // instead of streaming progress into the same job. Every rejection
        // below must release the claim via `abort` (which leaves the last
        // outcome untouched — a rejection is not a run).
        if !self.rebuild.try_begin() {
            let _ = done.send(Err("a replace/rebuild is already running".into()));
            return;
        }
        // Pre-validate everything `ArrayCore::replace_disk` would reject
        // (target Failed, spare large enough) BEFORE the job runs, so its
        // durable side effects — the spare's anchor/intent format and the
        // ReplacementMeta config row — only ever happen for a swap that will
        // be accepted. The core's own checks remain the authoritative
        // backstop.
        match self.prepare_replace_job(disk, path) {
            Ok(job) => self.spawn(job.run(done)),
            Err(e) => {
                self.rebuild.abort();
                let _ = done.send(Err(e));
            }
        }
    }

    /// Resolve, open, and pre-validate a replace request into a ready-to-run
    /// [`ReplaceJob`]. No durable side effects: the spare is only opened
    /// (on the coordinator's reactor — everything else, anchor, intent
    /// format, config commit, swap, rebuild, runs as a job whose IO parks on
    /// the ring) and checked against the core's replace preconditions.
    fn prepare_replace_job(&self, disk: String, path: PathBuf) -> Result<ReplaceJob, String> {
        let resolved = self.config.resolve(&disk)?;
        let old_guid = resolved.1;
        // Detect self-replace (`reattach`, or `replace` onto the member's own
        // backing device): this process already holds `flock(LOCK_EX)` on the
        // old fd in `ArrayCore`, so open unlocked and re-acquire the lock once
        // `core.replace_disk` swaps out and drops the old fd.
        let target_inode = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&path).ok().map(|md| (md.dev(), md.ino()))
        };
        let self_replace =
            target_inode.is_some() && target_inode == self.config.dev_inode(old_guid);
        let dev = if self_replace {
            UringDev::open_unlocked(&path, self.reactor.clone())
        } else {
            UringDev::open(&path, self.reactor.clone())
        }
        .map_err(|e| format!("{e:#}"))?;
        let spare_guid = crate::member_format::generate_guid().map_err(|e| format!("{e:#}"))?;
        let spare_path = path.display().to_string();
        let job = ReplaceJob::new(
            self,
            disk,
            resolved,
            spare_guid,
            dev,
            spare_path,
            self_replace,
        );
        job.validate()?;
        Ok(job)
    }

    /// Rebuild a failed member onto its OWN recorded device — a self-replace
    /// for a disk that dropped at runtime (e.g. a cable pull) and is
    /// available again at the same path. The handler only resolves the
    /// member's recorded device path, then funnels into the exact machinery
    /// `on_replace` uses: the same single-rebuild claim, the same
    /// pre-validation, the same [`ReplaceJob`]. That reuse is the point — a
    /// reattach gets a FRESH `UringDev` open (the old fd is dead after a
    /// cable drop), a fresh member GUID, an all-dirty intent log for parity,
    /// the `ReplacementMeta` crash-visibility commit, a full rebuild, and
    /// the completing config commit, with no second code path to keep
    /// correct.
    fn on_reattach(&self, disk: String, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        // Mirror `on_replace`'s guard order exactly: claim the single rebuild
        // slot BEFORE resolution/validation, so "already running" wins over
        // the other rejections; every rejection releases the claim via
        // `abort`.
        if !self.rebuild.try_begin() {
            let _ = done.send(Err("a replace/rebuild is already running".into()));
            return;
        }
        match self
            .recorded_dev_path(&disk)
            .and_then(|path| self.prepare_replace_job(disk, path))
        {
            Ok(job) => self.spawn(job.run(done)),
            Err(e) => {
                self.rebuild.abort();
                let _ = done.send(Err(e));
            }
        }
    }

    /// Resolve a member spec to the device path it was opened from, for
    /// `Reattach`. A member with no real recorded path was assembled with a
    /// stand-in for a missing disk (discovery records an empty path for
    /// stand-ins) — there is nothing to reopen, so the operator is pointed
    /// at `replace` with an explicit device.
    fn recorded_dev_path(&self, disk: &str) -> Result<PathBuf, String> {
        let (_dref, guid, _role) = self.config.resolve(disk)?;
        self.config
            .dev_path(guid)
            .map(PathBuf::from)
            .ok_or_else(|| {
                format!(
                    "member '{disk}' has no recorded device path (it was assembled with a \
                     stand-in for the missing disk); use `replace` with an explicit device"
                )
            })
    }

    fn on_scrub(&self, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        // Claim the single scrub slot BEFORE the health pre-check, so the
        // "already running" rejection still wins over the health error (check
        // order: recovering -> already-running -> health -> accept). If the
        // health check rejects, `abort` releases the slot without disturbing
        // the last summary (`finish` would clobber it).
        if !self.scrub.try_begin() {
            let _ = done.send(Err("a scrub is already running".into()));
            return;
        }
        // Pre-check what scrub_step would reject anyway, so the acceptance reply
        // carries the error instead of the log.
        if self
            .core
            .health()
            .iter()
            .any(|&(_, h)| h != DiskHealth::Healthy)
        {
            self.scrub.abort();
            let _ = done.send(Err("scrub requires a healthy array (rebuild first)".into()));
            return;
        }
        // Accept: publish "started" progress BEFORE replying so a status poll
        // never sees an accepted scrub as absent.
        self.scrub.publish(Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Granules,
            cursor: 0,
            total: self.scrub_total_granules,
            done: false,
        });
        let _ = done.send(Ok(()));
        let core = self.core.clone();
        let scrub = self.scrub.clone();
        let shutdown_flag = self.shutdown_flag.clone();
        let total = self.scrub_total_granules;
        self.spawn(async move {
            let (report, error) = match run_scrub(&core, &scrub, &shutdown_flag).await {
                ScrubRunOutcome::Done(report) => {
                    log::info!("scrub complete: {report:?}");
                    (report, None)
                }
                ScrubRunOutcome::Interrupted(last) => {
                    log::info!("scrub interrupted by shutdown");
                    (
                        last.unwrap_or_else(|| empty_scrub_report(total)),
                        Some("scrub interrupted by shutdown".into()),
                    )
                }
                ScrubRunOutcome::Failed(last, e) => {
                    log::error!("scrub failed: {e}");
                    (
                        last.unwrap_or_else(|| empty_scrub_report(total)),
                        Some(e.to_string()),
                    )
                }
            };
            scrub.finish(Some(ScrubSummary {
                report,
                duration_ms: scrub.elapsed_ms(),
                error,
            }));
        });
    }

    fn on_tick(&self, now_ms: u64) {
        // Health→config reconciliation runs on EVERY tick, recovery included
        // (see its doc comment for why); only the dwell clearing below is
        // suppressed while recovery owns the intent state.
        self.reconcile_failed_members();
        if self.recovery.running() {
            return;
        }
        // Dwell-based lazy clearing; at most one driver in flight.
        if !self.idle_clear.try_begin() {
            return;
        }
        let core = self.core.clone();
        let idle_clear = self.idle_clear.clone();
        self.spawn(async move {
            let (cleared_regions, error) = match core.clear_idle(now_ms, DWELL_MS).await {
                Ok(0) => (0, None),
                Ok(n) => {
                    log::debug!("cleared {n} idle intent region(s)");
                    (n, None)
                }
                Err(e) => {
                    // Retried on a later tick; the error also surfaces in
                    // status (`last_idle_clear`) instead of only this log.
                    log::warn!("clear_idle failed: {e}");
                    (0, Some(e.to_string()))
                }
            };
            idle_clear.finish(Some(IdleClearSummary {
                cleared_regions,
                duration_ms: idle_clear.elapsed_ms(),
                error,
            }));
        });
    }

    /// Persist RUNTIME (IO-induced) member failures into the mirrored config,
    /// driven from the 2 s `Tick`: every member whose core health is `Failed`
    /// but whose committed config state is still `Ok` gets `state: failed`
    /// committed (best-effort; a miss retries on the next tick).
    ///
    /// ## Why this must exist
    ///
    /// Only the admin `fail` verb committed `state: failed`; a self-failure
    /// (`ManagedDisk::mark_failed` on a fatal IO error) was RAM-only. If the
    /// daemon restarted before an operator acted, the next assembly
    /// re-admitted the member as `Ok`. For a parity member whose missed-write
    /// regions had meanwhile been lazily cleared from the SURVIVING intent
    /// logs (dwell clearing), nothing marks its stale parity
    /// recovery-suspect — it is silently trusted by later degraded reads,
    /// rebuilds, and scrubs: silent corruption. A data member is no better:
    /// its missed (degraded) writes live only in parity, and re-admitting the
    /// stale data lets recovery/scrub rewrite parity FROM it, destroying the
    /// only copy of acked writes. Committing `failed` makes the restart
    /// behave exactly like a restart after an admin `fail`.
    ///
    /// ## Interactions (why each case is safe)
    ///
    /// - **Mid-replace.** From the instant `core.replace_disk` swaps the
    ///   spare in, the target dref's health reads `Rebuilding`, not `Failed`,
    ///   so the reconciler skips it. If the spare then dies mid-rebuild the
    ///   dref reads `Failed` again, but the config slot still holds the OLD
    ///   member's GUID (the completing commit is what swaps GUIDs): if that
    ///   state is already `failed` (admin fail, or this reconciler on an
    ///   earlier tick) the member is filtered out — a no-op. In the one racy
    ///   window where a replace/reattach of a runtime-failed member was
    ///   accepted BEFORE this reconciler's first tick (config still `Ok`),
    ///   committing `failed` for the old GUID is simply correct — that
    ///   member IS failed until the completing commit replaces it.
    /// - **During recovery.** Reconciliation RUNS while recovering (`on_tick`
    ///   otherwise ignores ticks): recovery does IO to every disk, so a
    ///   member CAN self-fail mid-recovery, and the persistence hole is the
    ///   same. The commit is bounded ring metadata IO independent of the
    ///   recovery driver, and no admin commit can race it (content-touching
    ///   verbs are rejected while recovering). The dwell clearing stays
    ///   suppressed during recovery exactly as before.
    /// - **The single-flight commit discipline.** The tick is SKIPPED when a
    ///   commit is already in flight (`commit_in_flight`) rather than queued
    ///   — ticks recur, so nothing is lost. The spawned task re-verifies
    ///   staleness against the committed doc right before its own commit, so
    ///   an admin `fail` that raced the tick does not earn a redundant
    ///   commit. The residual collision (a `ReplaceJob` commit starting while
    ///   the reconciler's is in flight fails fast with a retryable error) is
    ///   possible at most once per failure edge — the reconciler commits only
    ///   on an `Ok`→`Failed` transition, never every tick.
    /// - **Fan-out.** A failed disk is never written again: it is dropped
    ///   from the config fan-out BEFORE the commit (`ConfigMirror::update`
    ///   fails wholesale if any fanned-out disk errors — exactly what the
    ///   just-died member would do), mirroring what `on_fail` does.
    fn reconcile_failed_members(&self) {
        if self.config.commit_in_flight() {
            return;
        }
        let health = self.core.health();
        let stale: Vec<Guid> = self
            .config
            .member_statuses()
            .into_iter()
            .filter(|m| {
                m.state == MemberState::Ok
                    && health
                        .iter()
                        .any(|&(d, h)| d == m.dref && h == DiskHealth::Failed)
            })
            .map(|m| m.guid)
            .collect();
        if stale.is_empty() {
            return;
        }
        for &g in &stale {
            self.config.drop_from_fanout(g);
        }
        let config = self.config.clone();
        self.spawn(async move {
            // Re-verify right before the commit: an admin `fail` (or a
            // completing replace) may have committed since the tick fired.
            let (doc, _) = config.current();
            let stale: Vec<Guid> = stale
                .into_iter()
                .filter(|g| {
                    doc.members
                        .iter()
                        .any(|m| m.guid == *g && m.state == MemberState::Ok)
                })
                .collect();
            if stale.is_empty() {
                return;
            }
            let named: Vec<String> = doc
                .members
                .iter()
                .filter(|m| stale.contains(&m.guid))
                .map(|m| m.name.clone())
                .collect();
            let res = config
                .commit(|m| {
                    for g in &stale {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == *g) {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await;
            match res {
                Ok(seqno) => log::warn!(
                    "persisted runtime failure of member(s) {named:?} to the config \
                     (seqno {seqno})"
                ),
                Err(e) => log::warn!(
                    "could not persist runtime failure of member(s) {named:?}: {e} \
                     (retrying on the next tick)"
                ),
            }
        });
    }
}

fn run(
    devices: Vec<PathBuf>,
    allow_degraded: bool,
    handle: CoordHandle,
    assembled_tx: mpsc::Sender<Result<AssembledInfo, String>>,
    ready_tx: mpsc::Sender<Result<RecoveryOutcome, String>>,
) -> Result<()> {
    let reactor = UringReactor::new(256)?;
    let mut doorbell_buf = Box::new(0u64);
    let exe = Rc::new(smol::LocalExecutor::new());

    // One-shot boot/assembly on this thread (the `UringDev` handles are
    // `Rc`-based and cannot cross threads): assemble the pool, build the
    // windows, open/recreate the intent logs, construct the core, and apply
    // the config's durable Failed states. See `boot::assemble_core`.
    let boot = assemble_core(&devices, allow_degraded, &reactor, &exe)?;
    let meta = boot.info.meta.clone();
    let seqno = boot.info.seqno;
    let array_guid = meta.array_guid;
    let vdev_sizes = boot.info.vdev_sizes.clone();

    // Assembly succeeded and the service loop is about to start: report back
    // now, BEFORE recovery — the caller serves `Status` while recovery runs.
    let _ = assembled_tx.send(Ok(boot.info));

    // Coordinator-owned state: the mirror (single-flight cell), the
    // committed-doc cache for Status, the live fan-out set and dev-path map
    // keyed by member GUID, the progress cells, and the recovery/shutdown
    // flags. Bundled into `CoordState` so each handler clones only what it
    // needs (see the `CoordState` doc comment).
    let state = CoordState {
        core: boot.core.clone(),
        exe: exe.clone(),
        reactor: reactor.clone(),
        inflight: Rc::new(Cell::new(0usize)),
        config: Rc::new(ConfigManager::new(
            boot.mirror,
            meta,
            seqno,
            boot.fanout,
            boot.dev_paths,
            boot.dev_inodes,
        )),
        rebuild: Rc::new(BackgroundJob::new()),
        scrub: Rc::new(BackgroundJob::new()),
        // Born running with a zero-total placeholder: a `Status` racing the
        // driver's first step sees the recovery op, never a gap.
        recovery: Rc::new(BackgroundJob::new_running(Progress {
            kind: OpKind::Recovery,
            unit: OpUnit::Regions,
            cursor: 0,
            total: 0,
            done: false,
        })),
        idle_clear: Rc::new(BackgroundJob::new()),
        shutdown_flag: Rc::new(Cell::new(false)),
        vdev_sizes,
        iparams: boot.iparams,
        array_guid,
        parity_cover: boot.parity_cover,
        scrub_total_granules: boot.scrub_total_granules,
    };
    let mut shutting_down = false;

    // Main service loop.
    reactor.arm_doorbell(
        handle.doorbell_raw(),
        &mut *doorbell_buf as *mut u64 as *mut u8,
    )?;

    // Recovery driver: resumable steps whose IO parks on the ring, so the
    // service loop below stays live (and serves Status) throughout. Counted
    // in `inflight` (via `state.spawn`) so a clean Shutdown waits for it to
    // bail.
    {
        let core = state.core.clone();
        let recovery = state.recovery.clone();
        let shutdown_flag = state.shutdown_flag.clone();
        let ready_tx = ready_tx.clone();
        state.spawn(async move {
            match run_recovery(&core, &recovery, &shutdown_flag).await {
                Ok(Some(r)) => {
                    log::info!(
                        "recovery: clean={} regions={} granules={}",
                        r.was_clean,
                        r.progress.total,
                        r.granules_rewritten
                    );
                    let outcome = RecoveryOutcome {
                        recovered_regions: r.progress.total,
                        was_clean: r.was_clean,
                    };
                    // `finish` records the outcome, clears progress, and drops
                    // the recovery gate (`running()` goes false) in the same
                    // order every other job uses. The summary is the core's
                    // report + the daemon-stamped wall clock.
                    recovery.finish(Some(RecoverySummary {
                        report: r,
                        duration_ms: recovery.elapsed_ms(),
                        error: None,
                    }));
                    let _ = ready_tx.send(Ok(outcome));
                }
                Ok(None) => {
                    // Shutdown observed between steps: the regions stay
                    // dirty and the next start's recovery redoes them. The
                    // gate stays up (nothing may run after a partial
                    // recovery) — the daemon is exiting anyway.
                    log::info!("recovery interrupted by shutdown; resumes on the next start");
                    let _ = ready_tx.send(Err("shut down during recovery".into()));
                }
                Err(e) => {
                    log::error!("recovery failed: {e}");
                    let _ = ready_tx.send(Err(format!("recovery failed: {e}")));
                }
            }
        });
    }

    // Ticker thread: feeds monotonic time through the mailbox for dwell-based
    // clearing. Wall clock lives here, never in the core.
    let ticker_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let handle = handle.clone();
        let stop = ticker_stop.clone();
        let epoch = std::time::Instant::now();
        std::thread::Builder::new()
            .name("ferraid-tick".into())
            .spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(TICK_MS));
                    handle.send(CoordMsg::Tick {
                        now_ms: epoch.elapsed().as_millis() as u64,
                    });
                }
            })
            .context("spawn ticker thread")?;
    }

    loop {
        let msgs: Vec<CoordMsg> = handle.take_all();
        for msg in msgs {
            state.handle(msg, &mut shutting_down);
        }

        while exe.try_tick() {}

        if shutting_down && state.inflight.get() == 0 && !reactor.has_inflight() {
            log::info!("coordinator shutting down");
            ticker_stop.store(true, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }

        if reactor.submit_and_drain()? {
            reactor.arm_doorbell(
                handle.doorbell_raw(),
                &mut *doorbell_buf as *mut u64 as *mut u8,
            )?;
        }
    }
}

/// A zero scrub report over `total` granules, for a sweep that died before
/// its first step produced one.
fn empty_scrub_report(total: u64) -> ferraid_common::array::ScrubReport {
    ferraid_common::array::ScrubReport {
        progress: Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Granules,
            cursor: 0,
            total,
            done: false,
        },
        clean: 0,
        repaired_parity: 0,
        repairs: Default::default(),
    }
}

async fn handle_io(core: &Core, vdev: usize, op: VdevOp) -> (i32, Option<AlignedBuf>) {
    match op {
        VdevOp::Read { off, len } => {
            let mut buf = AlignedBuf::new(len as usize);
            match core.read(vdev, off, &mut buf).await {
                Ok(()) => (len as i32, Some(buf)),
                Err(e) => {
                    log::warn!("read vdev {vdev} off {off}: {e}");
                    (err_to_result(&e), None)
                }
            }
        }
        VdevOp::Write { off, data } => {
            let result = match core.write(vdev, off, &data).await {
                Ok(()) => data.len() as i32,
                Err(e) => {
                    log::warn!("write vdev {vdev} off {off}: {e}");
                    err_to_result(&e)
                }
            };
            // Hand the data-in copy back to the originating queue thread so it
            // can recycle the `AlignedBuf` for its next write. This reuses the
            // IoReply return channel that already exists (reads use it to carry
            // data back), so no new cross-thread machinery is needed. The queue
            // thread reclaims it into a per-thread pool; see
            // `array_target::vd_io_task`.
            (result, Some(data))
        }
        VdevOp::Flush => match core.flush(vdev).await {
            Ok(()) => (0, None),
            Err(e) => {
                log::warn!("flush vdev {vdev}: {e}");
                (err_to_result(&e), None)
            }
        },
    }
}

/// Background recovery driver: step until recovery reports done, publishing
/// each step's progress to `job` and bailing between steps if a shutdown was
/// requested (`Ok(None)`; the dirty regions stay marked and the next start's
/// recovery redoes them).
///
/// A zero-region priming step sizes the dirty-region work list and publishes
/// the real `total` BEFORE any parity IO runs, so `Status` (and the CLI
/// progress bar) shows `0/N` immediately instead of the `0/0` placeholder —
/// which `Progress::pct` renders as a misleading 100% — for the whole first
/// region. Then one region per step so the published cursor advances as the
/// build proceeds rather than jumping straight to done. Region granularity is
/// coarse on tiny arrays but smooth on real multi-region ones; per-region
/// steps also keep the driver responsive to `shutdown` between regions.
async fn run_recovery<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
) -> Result<Option<RecoveryReport>, ArrayError> {
    // Prime: size the work list (no IO) and publish the true region total.
    // A trivial clean array reports done here with nothing to recompute.
    let plan = core.recover_step(0).await?;
    job.publish(plan.progress);
    if plan.progress.done {
        return Ok(Some(plan));
    }
    loop {
        if shutdown.get() {
            return Ok(None);
        }
        let r = core.recover_step(1).await?;
        job.publish(r.progress);
        if r.progress.done {
            return Ok(Some(r));
        }
    }
}
