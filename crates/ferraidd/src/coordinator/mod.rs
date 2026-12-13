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
    ArrayCore, ArrayError, DiskHealth, OffArrayIntentErrorPolicy, OpKind, OpUnit, Progress,
    RecoveryReport,
};
use ferraid_common::blockdev::AlignedBuf;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::{Guid, MemberRole, MemberState, MetadataMode};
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
pub use boot::{BootWaiter, CoordinatorBoot, RecoveryOutcome, StartOptions};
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
    spawn_with_options(
        devices,
        StartOptions {
            allow_degraded,
            ..Default::default()
        },
    )
}

/// Spawn the coordinator with full [`StartOptions`] (mode-aware assembly,
/// degraded R/W fencing vs `--read-only`, `OffArray` intent policy &
/// `clean_flag_only`, foreign pool handling, custom host config dir).
pub fn spawn_with_options(devices: Vec<PathBuf>, opts: StartOptions) -> Result<CoordinatorBoot> {
    let handle = CoordHandle::new()?;

    let (assembled_tx, assembled_rx) = mpsc::channel::<Result<AssembledInfo, String>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<RecoveryOutcome, String>>();
    let thread_handle = handle.clone();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(
                devices,
                opts,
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
            read_only: info.read_only,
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
    /// True when mounted/served strictly read-only (`-EROFS` on writes, all
    /// mutating RPCs and background config/intent writes disabled).
    read_only: bool,
    /// Resolved `OffArray` metadata directory for `intent_p*.img` / `clean_state.json`.
    offarray_meta_dir: Option<PathBuf>,
    /// True when `OffArray --clean-flag-only` mode is active.
    clean_flag_only: bool,
    /// `OffArray` intent error policy (retained for parity replaces).
    #[allow(dead_code)]
    offarray_policy: OffArrayIntentErrorPolicy,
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
        if self.read_only {
            match op {
                VdevOp::Write { data, .. } => {
                    reply.complete(IoReply {
                        tag,
                        result: -libc::EROFS,
                        data: Some(data),
                    });
                    return;
                }
                VdevOp::Flush => {
                    reply.complete(IoReply {
                        tag,
                        result: 0,
                        data: None,
                    });
                    return;
                }
                VdevOp::Read { .. } => {}
            }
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
        if self.read_only {
            // Strictly read-only: zero writes to disks, intent logs, or clean_state.json.
            let _ = done.send(Ok(()));
            return;
        }
        let core = self.core.clone();
        let config = self.config.clone();
        let clean_flag_only = self.clean_flag_only;
        let offarray_meta_dir = self.offarray_meta_dir.clone();
        self.spawn(async move {
            let res = core.settle().await.map_err(|e| e.to_string());
            let res = match res {
                Ok(()) => {
                    if clean_flag_only
                        && let Some(ref meta_dir) = offarray_meta_dir
                    {
                        let (doc, seqno) = config.current();
                        let n_parity = doc.members_of(MemberRole::Parity).count();
                        let any_intent_degraded =
                            (0..n_parity).any(|j| core.parity_intent_degraded(j));
                        if !any_intent_degraded && core.dirty_region_union().is_empty() {
                            if let Err(e) =
                                crate::host_config::mark_clean_on_shutdown(meta_dir, seqno)
                            {
                                let _ = done.send(Err(format!(
                                    "mark clean_state.json clean on shutdown: {e:#}"
                                )));
                                return;
                            }
                        } else {
                            log::warn!(
                                "skipping clean_state.json clean mark (intent_degraded={} dirty={})",
                                any_intent_degraded,
                                core.dirty_region_union().count_ones()
                            );
                        }
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            };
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
        let intent_degraded_members: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .enumerate()
            .filter(|&(j, _)| self.core.parity_intent_degraded(j))
            .map(|(_, m)| m.name.clone())
            .collect();
        let config_redundancy_warning = if doc.metadata_mode == MetadataMode::OffArray {
            self.config.check_offarray_redundancy()
        } else {
            None
        };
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
            metadata_mode: doc.metadata_mode,
            parity_scheme: doc.parity_scheme,
            read_only: self.read_only,
            intent_degraded_members,
            config_redundancy_warning,
        });
    }

    fn on_fail(&self, disk: String, done: mpsc::Sender<Result<(), String>>) {
        if self.read_only {
            let _ = done.send(Err("array is mounted read-only; `fail` is disabled".into()));
            return;
        }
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
        if self.read_only {
            let _ = done.send(Err(
                "array is mounted read-only; `replace` is disabled".into()
            ));
            return;
        }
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
        let (_dref, old_guid, role) = resolved;
        let (doc, _) = self.config.current();
        let metadata_mode = doc.metadata_mode;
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

        // In v2 modes (`ParityMeta` / `OffArray`), run Design 01 §5.4 pre-flight
        // safety guards BEFORE opening the spare R/W (so mount/holder/flock/
        // O_EXCL/foreign-signature refusals happen before taking flock or
        // touching the disk). Self-replace legitimately reuses the failed
        // member's own device and skips non-blank signature refusal.
        if !self_replace && metadata_mode != MetadataMode::TailAll {
            let target_role = match role {
                MemberRole::Data => crate::preflight::TargetRole::DataReplace,
                MemberRole::Parity => crate::preflight::TargetRole::Parity,
            };
            let pf_opts = crate::preflight::PreflightOpts {
                off_array: metadata_mode == MetadataMode::OffArray,
                ..Default::default()
            };
            crate::preflight::preflight_check_target(&path, target_role, pf_opts)
                .map_err(|e| format!("{e:#}"))?;
        }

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
            path,
            spare_path,
            self_replace,
        )?;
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
        if self.read_only {
            let _ = done.send(Err(
                "array is mounted read-only; `reattach` is disabled".into()
            ));
            return;
        }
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
        if self.read_only {
            let _ = done.send(Err("array is mounted read-only; `scrub` is disabled".into()));
            return;
        }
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
        if self.read_only {
            // Read-only mode issues zero config commits and zero intent-log writes.
            return;
        }
        // Health→config reconciliation runs on EVERY tick, recovery included
        // (see its doc comment for why); only the dwell clearing below is
        // suppressed while recovery owns the intent state.
        self.reconcile_failed_members();
        if self.recovery.running() || self.clean_flag_only {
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
    opts: StartOptions,
    handle: CoordHandle,
    assembled_tx: mpsc::Sender<Result<AssembledInfo, String>>,
    ready_tx: mpsc::Sender<Result<RecoveryOutcome, String>>,
) -> Result<()> {
    let reactor = UringReactor::new(256)?;
    let mut doorbell_buf = Box::new(0u64);
    let exe = Rc::new(smol::LocalExecutor::new());

    // One-shot boot/assembly on this thread (the `UringDev` handles are
    // `Rc`-based and cannot cross threads): assemble the pool, apply pre-write
    // fencing / identity refreshes, build windows, open/recreate intent logs,
    // construct the core, and apply durable Failed/Absent states.
    let boot = assemble_core(&devices, &opts, &reactor, &exe)?;
    let meta = boot.info.meta.clone();
    let seqno = boot.info.seqno;
    let array_guid = meta.array_guid;
    let vdev_sizes = boot.info.vdev_sizes.clone();
    let read_only = boot.read_only;
    let read_only_was_clean = boot.read_only_was_clean;

    // Assembly succeeded and the service loop is about to start: report back
    // now, BEFORE recovery — the caller serves `Status` while recovery runs.
    let _ = assembled_tx.send(Ok(boot.info));

    // Coordinator-owned state: the mirror (single-flight cell), the
    // committed-doc cache for Status, the live fan-out set and dev-path map
    // keyed by member GUID, the progress cells, and the recovery/shutdown
    // flags. Bundled into `CoordState` so each handler clones only what it
    // needs (see the `CoordState` doc comment).
    let config = Rc::new(ConfigManager::new(
        boot.mirror,
        meta,
        seqno,
        boot.fanout,
        boot.dev_paths,
        boot.meta_paths,
        boot.dev_inodes,
        boot.config_redundancy_warning,
    ));
    config.set_offarray_intent_inodes(boot.offarray_intent_inodes);

    let state = CoordState {
        core: boot.core.clone(),
        exe: exe.clone(),
        reactor: reactor.clone(),
        inflight: Rc::new(Cell::new(0usize)),
        config,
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
        read_only,
        offarray_meta_dir: boot.offarray_meta_dir,
        clean_flag_only: boot.clean_flag_only,
        offarray_policy: boot.offarray_policy,
    };
    let mut shutting_down = false;

    // Main service loop.
    reactor.arm_doorbell(
        handle.doorbell_raw(),
        &mut *doorbell_buf as *mut u64 as *mut u8,
    )?;

    // Recovery driver: in `--read-only` mode we NEVER write to parity disks or
    // intent logs, so we finish recovery immediately with zero writes.
    if read_only {
        let report = RecoveryReport {
            progress: Progress {
                kind: OpKind::Recovery,
                unit: OpUnit::Regions,
                cursor: 0,
                total: 0,
                done: true,
            },
            granules_rewritten: 0,
            unrecoverable_granules: 0,
            was_clean: read_only_was_clean,
        };
        state.recovery.finish(Some(RecoverySummary {
            report,
            duration_ms: state.recovery.elapsed_ms(),
            error: None,
        }));
        let _ = ready_tx.send(Ok(RecoveryOutcome {
            recovered_regions: 0,
            was_clean: read_only_was_clean,
        }));
    } else {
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
        aborted: false,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File, OpenOptions};
    use std::os::unix::fs::{FileExt, symlink};
    use std::os::unix::io::{FromRawFd, OwnedFd};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use ferraid_common::config_store::ConfigMirror;
    use ferraid_common::file_dev::FileDev;
    use ferraid_common::meta::{
        ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, MemberMeta, ParityScheme,
    };
    use ferraid_common::meta_region::{
        FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, PARITY_META_TAIL_BYTES,
        probe_anchor,
    };

    use crate::gpt::{
        generate_gpt_uuid, plan_fresh_data_gpt, plan_parity_tail_gpt, read_gpt, write_gpt_layout,
    };
    use crate::host_config::{
        CLEAN_STATE_FILENAME, CleanState, PosixHostConfigStore, read_clean_state,
        read_verified_config_file,
    };
    use crate::member_format::{
        format_parity_intent, generate_guid, intent_params_with_epoch, offarray_intent_path,
        open_parity_intent, parity_meta_geometry, write_member_anchor_v2,
    };

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_w3a_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_sparse(path: &Path, len: u64) {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .unwrap();
        f.set_len(len).unwrap();
    }

    fn send_io(handle: &CoordHandle, vdev: usize, op: VdevOp) -> IoReply {
        let bridge = QueueBridge::new().unwrap();
        handle.send(CoordMsg::Io {
            vdev,
            tag: 0,
            op,
            reply: bridge.clone(),
        });
        let mut counter = 0u64;
        // Wait for the queue bridge eventfd to fire.
        let rc = unsafe {
            libc::read(
                bridge.eventfd_raw(),
                &mut counter as *mut u64 as *mut libc::c_void,
                8,
            )
        };
        assert_eq!(rc, 8, "QueueBridge eventfd read");
        bridge.drain().pop().expect("one IoReply")
    }

    fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
        let mut buf = AlignedBuf::new(len);
        buf.as_mut_slice().fill(fill);
        send_io(handle, vdev, VdevOp::Write { off, data: buf }).result
    }

    fn read_vdev(handle: &CoordHandle, vdev: usize, off: u64, len: u32) -> (i32, Option<Vec<u8>>) {
        let reply = send_io(handle, vdev, VdevOp::Read { off, len });
        (reply.result, reply.data.map(|b| b.as_slice().to_vec()))
    }

    fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
        send_io(handle, vdev, VdevOp::Flush).result
    }

    fn stop_clean(boot: CoordinatorBoot) {
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    fn stop_unclean(boot: CoordinatorBoot) {
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    fn wait_rebuild_done(handle: &CoordHandle) -> RebuildSummary {
        for _ in 0..400 {
            let st = handle.status().unwrap();
            if st.op(OpKind::Rebuild).is_none()
                && let Some(last) = st.last_rebuild
            {
                return last;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("rebuild did not finish in time");
    }

    /// Format a 2-data + 1-parity `ParityMeta` pool on regular `.img` GPT files
    /// (20 MiB disks: 1 MiB head + 2 MiB P1 + 16 MiB P2 + Backup GPT).
    struct ParityMetaFixture {
        _dir: TmpDir,
        pools_dir: PathBuf,
        d0: PathBuf,
        d1: PathBuf,
        p0: PathBuf,
        array_guid: Guid,
        p1_start: u64,
        p1_len: u64,
        p2_start: u64,
        p2_len: u64,
        region_size: u64,
    }

    fn create_parity_meta_fixture(tag: &str, name: &str) -> ParityMetaFixture {
        let dir = TmpDir::new(tag);
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        // 20 MiB total: [0..1 MiB) GPT, [1..3 MiB) P1 (2 MiB), [3..19 MiB) P2 (16 MiB), tail Backup GPT.
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        let granule: u64 = 4096;
        let region: u64 = 64 << 10;

        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }

        let mut data_parts = Vec::new();
        for (i, path) in [&d0, &d1].iter().enumerate() {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            let specs = plan_fresh_data_gpt(
                disk_len,
                lbs,
                &format!("ferraid-data-{name}"),
                PARITY_META_TAIL_BYTES,
            )
            .unwrap();
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&f, disk_len, lbs, dg, &specs).unwrap();
            let p1 = tbl.partition(1).unwrap();
            data_parts.push((
                format!("d{i}"),
                p1.start_bytes(lbs),
                p1.len_bytes(lbs),
                p1.part_uuid_str(),
                tbl.disk_guid_str(),
            ));
        }

        let pf = OpenOptions::new().read(true).write(true).open(&p0).unwrap();
        let p_specs = plan_parity_tail_gpt(disk_len, lbs, name, PARITY_META_TAIL_BYTES).unwrap();
        let p_dg = generate_gpt_uuid().unwrap();
        let p_tbl = write_gpt_layout(&pf, disk_len, lbs, p_dg, &p_specs).unwrap();
        let p1 = p_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
        let p2 = p_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let p1_start = p1.start_bytes(lbs);
        let p1_len = p1.len_bytes(lbs);
        let p2_start = p2.start_bytes(lbs);
        let p2_len = p2.len_bytes(lbs);
        assert_eq!(data_parts[0].2, p1_len);
        assert_eq!(data_parts[1].2, p1_len);

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let d1_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();
        let p2_geom = parity_meta_geometry(p2_len, p1_len, region).unwrap();

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: granule,
            region_size: region,
            members: vec![
                MemberMeta {
                    guid: d0_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(data_parts[0].3.clone()),
                        gpt_disk_guid: Some(data_parts[0].4.clone()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: d1_guid,
                    name: "d1".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(data_parts[1].3.clone()),
                        gpt_disk_guid: Some(data_parts[1].4.clone()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p2_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(p1.part_uuid_str()),
                        gpt_disk_guid: Some(p_tbl.disk_guid_str()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let p0_fdev = FileDev::open(&p0, true).unwrap();
        let p2_win = WindowedDev::new(p0_fdev.clone(), p2_start, p2_len).unwrap();
        let intent_win = WindowedDev::new(p0_fdev, p2_start, p2_geom.intent_window_len()).unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, p1_len, 0);
        smol::block_on(format_parity_intent(intent_win, &iparams)).unwrap();
        smol::block_on(write_member_anchor_v2(
            &p2_win,
            &p2_geom,
            array_guid,
            p0_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format_with_host(
            vec![(p2_win, p2_geom)],
            store,
            meta,
        ))
        .unwrap();

        ParityMetaFixture {
            _dir: dir,
            pools_dir,
            d0,
            d1,
            p0,
            array_guid,
            p1_start,
            p1_len,
            p2_start,
            p2_len,
            region_size: region,
        }
    }

    fn read_file_range(path: &Path, off: u64, len: usize) -> Vec<u8> {
        let f = File::open(path).unwrap();
        let mut buf = vec![0u8; len];
        f.read_exact_at(&mut buf, off).unwrap();
        buf
    }

    #[test]
    fn parity_meta_regular_file_gpt_boot_io_restart_and_replace() {
        let fx = create_parity_meta_fixture("pm_io", "pmpool");
        let file_len = fs::metadata(&fx.d0).unwrap().len();
        let p1_end = fx.p1_start + fx.p1_len;

        // Snapshot every byte outside Partition 1 on both data disks (head GPT + trailing slack + backup GPT).
        let d0_head_before = read_file_range(&fx.d0, 0, fx.p1_start as usize);
        let d0_tail_before = read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize);
        let d1_head_before = read_file_range(&fx.d1, 0, fx.p1_start as usize);
        let d1_tail_before = read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize);

        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            ..Default::default()
        };

        // 1. First boot: initial parity sync + IO + clean shutdown.
        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        let outcome = boot.waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert!(outcome.recovered_regions > 0);

        let st = boot.handle.status().unwrap();
        assert_eq!(st.metadata_mode, MetadataMode::ParityMeta);
        assert_eq!(st.parity_scheme, ParityScheme::Native);
        assert!(!st.read_only);
        assert!(st.intent_degraded_members.is_empty());
        assert_eq!(st.config_redundancy_warning, None);
        assert_eq!(st.state, ArrayState::Healthy);

        assert_eq!(write_vdev(&boot.handle, 0, 0, 0xA5, 8192), 8192);
        assert_eq!(write_vdev(&boot.handle, 1, 4096, 0x5A, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        assert_eq!(flush_vdev(&boot.handle, 1), 0);

        let (r0, b0) = read_vdev(&boot.handle, 0, 0, 8192);
        assert_eq!(r0, 8192);
        assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
        let (r1, b1) = read_vdev(&boot.handle, 1, 4096, 8192);
        assert_eq!(r1, 8192);
        assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
        stop_clean(boot);

        // Zero ferraid bytes touched outside Partition 1 on both data disks.
        assert_eq!(
            read_file_range(&fx.d0, 0, fx.p1_start as usize),
            d0_head_before
        );
        assert_eq!(
            read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize),
            d0_tail_before
        );
        assert_eq!(
            read_file_range(&fx.d1, 0, fx.p1_start as usize),
            d1_head_before
        );
        assert_eq!(
            read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize),
            d1_tail_before
        );

        // 2. Restart cleanly: 0 regions recovered, data persists, test ReplaceJob on d1 & p0.
        let boot2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        let outcome2 = boot2.waiter.wait().unwrap();
        assert!(outcome2.was_clean);
        assert_eq!(outcome2.recovered_regions, 0);

        // Fail d1 and verify degraded read reconstructs 0x5A via parity.
        boot2.handle.fail("d1".into()).unwrap();
        let (rd, bd) = read_vdev(&boot2.handle, 1, 4096, 8192);
        assert_eq!(rd, 8192);
        assert_eq!(bd.unwrap(), vec![0x5A; 8192]);

        // Preflight rejects non-blank spare (e.g. XFS magic at offset 0).
        let dirty_spare = fx._dir.join("dirty_spare.img");
        make_sparse(&dirty_spare, file_len);
        {
            let f = OpenOptions::new().write(true).open(&dirty_spare).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let err = boot2.handle.replace("d1".into(), dirty_spare).unwrap_err();
        assert!(
            format!("{err:#}").contains("not blank"),
            "preflight must reject non-blank spare: {err:#}"
        );

        // Blank data spare succeeds: gets GPT P1 + zero ferraid anchors + rebuilt data.
        let d1_spare = fx._dir.join("d1_spare.img");
        make_sparse(&d1_spare, file_len);
        boot2.handle.replace("d1".into(), d1_spare.clone()).unwrap();
        let d1_rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(d1_rep.error, None, "d1 rebuild failed: {d1_rep:?}");

        // Verify d1_spare has GPT P1 and ZERO ferraid anchor anywhere.
        let spare_fdev = FileDev::open(&d1_spare, false).unwrap();
        assert!(smol::block_on(probe_anchor(&spare_fdev)).unwrap().is_none());
        let spare_file = File::open(&d1_spare).unwrap();
        let spare_gpt = read_gpt(&spare_file, file_len, 512)
            .unwrap()
            .expect("GPT on data spare");
        assert_eq!(spare_gpt.partitions.len(), 1);

        // Fail p0 and replace onto a blank ParityMeta parity spare (gets GPT P1+P2 + Anchor::v2).
        boot2.handle.fail("p0".into()).unwrap();
        let p0_spare = fx._dir.join("p0_spare.img");
        make_sparse(&p0_spare, file_len);
        boot2.handle.replace("p0".into(), p0_spare.clone()).unwrap();
        let p0_rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(p0_rep.error, None, "p0 rebuild failed: {p0_rep:?}");
        stop_clean(boot2);

        // 3. Reboot with replaced d1_spare + p0_spare and verify both data & parity!
        let boot3 = spawn_with_options(vec![fx.d0.clone(), d1_spare, p0_spare], opts).unwrap();
        let outcome3 = boot3.waiter.wait().unwrap();
        assert!(outcome3.was_clean);
        assert_eq!(outcome3.recovered_regions, 0);
        let (_, b0) = read_vdev(&boot3.handle, 0, 0, 8192);
        assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
        let (_, b1) = read_vdev(&boot3.handle, 1, 4096, 8192);
        assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
        stop_clean(boot3);
    }

    #[test]
    fn parity_meta_foreign_pool_refused_unless_allow_foreign() {
        let fx = create_parity_meta_fixture("pm_foreign", "traveler");
        let empty_host_dir = fx._dir.join("empty_pools");
        fs::create_dir_all(&empty_host_dir).unwrap();

        let err = match spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(empty_host_dir.clone()),
                allow_foreign: false,
                ..Default::default()
            },
        ) {
            Ok(_) => panic!("foreign pool must be refused without allow_foreign"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("FOREIGN") && msg.contains("ferraidd import traveler"),
            "unexpected foreign refusal error: {msg}"
        );
        // Refusal must NOT create local config.json.
        assert!(
            !empty_host_dir
                .join(fx.array_guid.to_hex())
                .join("config.json")
                .exists()
        );

        // Explicit allow_foreign permits boot.
        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(empty_host_dir),
                allow_foreign: true,
                ..Default::default()
            },
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        stop_clean(boot);
    }

    #[test]
    fn p1_degraded_rw_parity_epoch_fence_vs_read_only() {
        let fx = create_parity_meta_fixture("pm_fence", "fencepool");
        let base_opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("fencepool".into()),
            ..Default::default()
        };

        // Initial clean setup: write 0x11 on d0, settle & stop cleanly (seqno=1, epoch=0).
        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x11, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        stop_clean(boot);

        // ---- Part A: --read-only degraded boot with sole parity p0 ABSENT ----
        let ro_boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone()],
            StartOptions {
                allow_degraded: true,
                read_only: true,
                ..base_opts.clone()
            },
        )
        .unwrap();
        assert!(ro_boot.read_only);
        let ro_outcome = ro_boot.waiter.wait().unwrap();
        assert_eq!(ro_outcome.recovered_regions, 0);

        let ro_st = ro_boot.handle.status().unwrap();
        assert!(ro_st.read_only);
        assert_eq!(ro_st.config_seqno, 1, "read-only must NOT commit config");
        let p0_st = ro_st.members.iter().find(|m| m.name == "p0").unwrap();
        assert_eq!(p0_st.state, MemberState::Ok);
        assert_eq!(p0_st.health, DiskHealth::Absent);

        // Reads succeed; writes fail with -EROFS; mutating RPCs are rejected.
        let (r, bytes) = read_vdev(&ro_boot.handle, 0, 0, 8192);
        assert_eq!(r, 8192);
        assert_eq!(bytes.unwrap(), vec![0x11; 8192]);
        assert_eq!(write_vdev(&ro_boot.handle, 0, 0, 0x99, 8192), -libc::EROFS);
        assert!(ro_boot.handle.fail("d0".into()).is_err());
        assert!(ro_boot.handle.scrub().is_err());
        assert!(ro_boot.handle.reattach("p0".into()).is_err());
        assert!(ro_boot.handle.replace("p0".into(), fx.p0.clone()).is_err());
        stop_clean(ro_boot);

        // Verify host config.json was completely untouched (seqno=1, p0 Ok, epoch=0).
        let host_cfg = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert_eq!(host_cfg.seqno, 1);
        let host_p0 = host_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(host_p0.state, MemberState::Ok);
        assert_eq!(host_p0.parity_epoch, 0);

        // Replug p0 after --read-only degraded boot -> 0 fence, 0 resync!
        let rejoin_boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        let rejoin_out = rejoin_boot.waiter.wait().unwrap();
        assert!(
            rejoin_out.was_clean,
            "replug after --read-only must stay clean"
        );
        assert_eq!(rejoin_out.recovered_regions, 0);
        stop_clean(rejoin_boot);

        // ---- Part B: Degraded R/W boot with p0 ABSENT -> pre-write fence ----
        let rw_deg = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone()],
            StartOptions {
                allow_degraded: true,
                read_only: false,
                ..base_opts.clone()
            },
        )
        .unwrap();
        rw_deg.waiter.wait().unwrap();

        // Pre-write fence MUST already be durable on host config.json BEFORE any write!
        let fenced_cfg = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert_eq!(fenced_cfg.seqno, 2);
        let fenced_p0 = fenced_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(fenced_p0.state, MemberState::Failed);
        assert_eq!(fenced_p0.parity_epoch, 1);

        // Land guest write 0x22 on d0 while p0 is absent (making stale p0 obsolete).
        assert_eq!(write_vdev(&rw_deg.handle, 0, 0, 0x22, 8192), 8192);
        assert_eq!(flush_vdev(&rw_deg.handle, 0), 0);
        stop_clean(rw_deg);

        // Layer 2 check: stale p0's intent log at epoch 0 is rejected when expecting epoch 1.
        {
            let p0_fdev = FileDev::open(&fx.p0, false).unwrap();
            let p2_geom = parity_meta_geometry(fx.p2_len, fx.p1_len, fx.region_size).unwrap();
            let intent_win =
                WindowedDev::new(p0_fdev, fx.p2_start, p2_geom.intent_window_len()).unwrap();
            let exp1 =
                intent_params_with_epoch(fx.array_guid.uuid16(), fx.region_size, fx.p1_len, 1);
            let opened = smol::block_on(open_parity_intent(
                intent_win,
                fx.array_guid.uuid16(),
                Some(&exp1),
            ))
            .unwrap();
            assert!(
                opened.is_none(),
                "stale epoch 0 intent log must be fenced when expecting epoch 1"
            );
        }

        // Replug stale p0: assembly adopts seqno=2 and holds p0 Failed (NEVER trusts stale p0).
        let stale_return = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        stale_return.waiter.wait().unwrap();
        let st_ret = stale_return.handle.status().unwrap();
        assert_eq!(st_ret.config_seqno, 2);
        let p0_ret = st_ret.members.iter().find(|m| m.name == "p0").unwrap();
        assert_eq!(p0_ret.state, MemberState::Failed);
        assert_eq!(p0_ret.health, DiskHealth::Failed);

        // Reattach p0 -> rebuilds p0 in full at parity_epoch=1 -> verifies reconstruction of 0x22.
        stale_return.handle.reattach("p0".into()).unwrap();
        let reattach_rep = wait_rebuild_done(&stale_return.handle);
        assert_eq!(
            reattach_rep.error, None,
            "reattach p0 failed: {reattach_rep:?}"
        );
        stop_clean(stale_return);

        // Reboot cleanly, fail d0, verify degraded read reconstructs NEW 0x22 (not stale 0x11)!
        let verify_boot =
            spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], base_opts)
                .unwrap();
        let verify_out = verify_boot.waiter.wait().unwrap();
        assert!(verify_out.was_clean);
        assert_eq!(verify_out.recovered_regions, 0);
        verify_boot.handle.fail("d0".into()).unwrap();
        let (rr, rbytes) = read_vdev(&verify_boot.handle, 0, 0, 8192);
        assert_eq!(rr, 8192);
        assert_eq!(rbytes.unwrap(), vec![0x22; 8192]);
        stop_clean(verify_boot);
    }

    struct OffArrayFixture {
        _dir: TmpDir,
        pools_dir: PathBuf,
        d0: PathBuf,
        d1: PathBuf,
        p0: PathBuf,
        array_guid: Guid,
        disk_len: u64,
    }

    fn create_offarray_fixture(tag: &str, name: &str) -> OffArrayFixture {
        let dir = TmpDir::new(tag);
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let disk_len: u64 = 1 << 20; // 1 MiB raw files, 0 ferraid bytes on all disks
        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }
        let d0 = fs::canonicalize(&d0).unwrap();
        let d1 = fs::canonicalize(&d1).unwrap();
        let p0 = fs::canonicalize(&p0).unwrap();

        let array_guid = generate_guid().unwrap();
        let make_member = |mname: &str, role: MemberRole, path: &Path| MemberMeta {
            guid: generate_guid().unwrap(),
            name: mname.into(),
            role,
            state: MemberState::Ok,
            usable_bytes: disk_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity {
                dev_len_bytes: disk_len,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                fs_sig: None,
                file_hint: Some(path.display().to_string()),
            }),
        };

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::OffArray,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: 4096,
            region_size: 64 << 10,
            members: vec![
                make_member("d0", MemberRole::Data, &d0),
                make_member("d1", MemberRole::Data, &d1),
                make_member("p0", MemberRole::Parity, &p0),
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format_with_host(
            Vec::<(FileDev, ferraid_common::meta_region::MetaGeometry)>::new(),
            store,
            meta,
        ))
        .unwrap();

        OffArrayFixture {
            _dir: dir,
            pools_dir,
            d0,
            d1,
            p0,
            array_guid,
            disk_len,
        }
    }

    fn create_sealable_memfd(name: &str) -> OwnedFd {
        let cname = std::ffi::CString::new(name).unwrap();
        // Safety: standard Linux memfd_create with valid NUL-terminated name.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                cname.as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(
            fd >= 0,
            "memfd_create failed: {}",
            std::io::Error::last_os_error()
        );
        // Safety: newly created valid owned fd.
        unsafe { OwnedFd::from_raw_fd(fd as i32) }
    }

    #[test]
    fn offarray_boot_single_copy_warning_intent_degraded_and_clean_flag_only() {
        let fx = create_offarray_fixture("offarray_all", "offpool");
        let meta_dir = fx.pools_dir.join(fx.array_guid.to_hex());

        // ---- Part A: SingleOffArrayCopy warning, intent_p0.img, mirror suppression, replace ----
        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(fx.pools_dir.clone()),
                pool_hint: Some("offpool".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let out = boot.waiter.wait().unwrap();
        assert!(!out.was_clean);
        assert!(out.recovered_regions > 0);
        assert!(offarray_intent_path(&meta_dir, 0).is_file());

        let st = boot.handle.status().unwrap();
        assert_eq!(st.metadata_mode, MetadataMode::OffArray);
        assert!(
            st.config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleOffArrayCopy")),
            "expected SingleOffArrayCopy warning, got {:?}",
            st.config_redundancy_warning
        );
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0xCC, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        stop_clean(boot);

        // Zero ferraid anchors on all 3 disks.
        for p in [&fx.d0, &fx.d1, &fx.p0] {
            let fdev = FileDev::open(p, false).unwrap();
            assert!(smol::block_on(probe_anchor(&fdev)).unwrap().is_none());
        }

        // Reboot with a reachable secondary mirror -> SingleOffArrayCopy clears, clean restart!
        let mirror_dir = fx._dir.join("secondary_mirror");
        fs::create_dir_all(&mirror_dir).unwrap();
        let boot2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(fx.pools_dir.clone()),
                pool_hint: Some("offpool".into()),
                extra_config_mirrors: vec![mirror_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let out2 = boot2.waiter.wait().unwrap();
        assert!(out2.was_clean);
        assert_eq!(out2.recovered_regions, 0);
        assert_eq!(
            boot2.handle.status().unwrap().config_redundancy_warning,
            None
        );

        // Test OffArray parity ReplaceJob: zero metadata bytes written to spare.
        boot2.handle.fail("p0".into()).unwrap();
        let p0_new = fx._dir.join("p0_new.img");
        make_sparse(&p0_new, fx.disk_len);
        boot2.handle.replace("p0".into(), p0_new.clone()).unwrap();
        let rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(rep.error, None, "OffArray p0 replace failed: {rep:?}");
        stop_clean(boot2);
        let p0_new_fdev = FileDev::open(&p0_new, false).unwrap();
        assert!(
            smol::block_on(probe_anchor(&p0_new_fdev))
                .unwrap()
                .is_none()
        );

        // ---- Part B: intent_degraded on off-array EPERM (DegradeIntent & FailClosed) ----
        for policy in [
            OffArrayIntentErrorPolicy::DegradeIntent,
            OffArrayIntentErrorPolicy::FailClosed,
        ] {
            let memfd = create_sealable_memfd("offarray_intent");
            let intent_dir = fx._dir.path.join(format!("intent_memfd_{policy:?}"));
            fs::create_dir_all(&intent_dir).unwrap();
            let intent_link = offarray_intent_path(&intent_dir, 0);
            use std::os::unix::io::AsRawFd;
            symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &intent_link).unwrap();

            let b = spawn_with_options(
                vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
                StartOptions {
                    host_config_dir: Some(fx.pools_dir.clone()),
                    pool_hint: Some("offpool".into()),
                    offarray_meta_dir: Some(intent_dir.clone()),
                    offarray_policy: policy,
                    extra_config_mirrors: vec![mirror_dir.clone()],
                    ..Default::default()
                },
            )
            .unwrap();
            b.waiter.wait().unwrap();
            assert!(
                b.handle
                    .status()
                    .unwrap()
                    .intent_degraded_members
                    .is_empty()
            );

            // Seal the off-array intent memfd read-only so the next mark_dirty
            // hits a real kernel -EPERM through io_uring!
            let rc =
                unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_WRITE) };
            assert_eq!(rc, 0, "F_ADD_SEALS(F_SEAL_WRITE) failed");

            // Write into an untouched region (offset 128 KiB = region 2) so mark_dirty writes to intent.
            let wres = write_vdev(&b.handle, 0, 128 << 10, 0x77, 4096);
            match policy {
                OffArrayIntentErrorPolicy::DegradeIntent => assert_eq!(wres, 4096),
                OffArrayIntentErrorPolicy::FailClosed => {
                    assert!(wres < 0, "FailClosed must fail write")
                }
            }
            let st_deg = b.handle.status().unwrap();
            assert_eq!(st_deg.intent_degraded_members, vec!["p0".to_string()]);
            let p0_h = st_deg
                .members
                .iter()
                .find(|m| m.name == "p0")
                .unwrap()
                .health;
            assert_eq!(
                p0_h,
                DiskHealth::Healthy,
                "OffArray intent IO error must NEVER fail the healthy parity disk"
            );
            stop_unclean(b);
        }

        // ---- Part C: OffArray --clean-flag-only (clean_state.json, no intent_p0.img) ----
        let cf_meta_dir = fx._dir.join("clean_flag_meta");
        fs::create_dir_all(&cf_meta_dir).unwrap();
        let cf_opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("offpool".into()),
            offarray_meta_dir: Some(cf_meta_dir.clone()),
            clean_flag_only: true,
            extra_config_mirrors: vec![mirror_dir],
            ..Default::default()
        };

        // Boot 1: missing clean_state.json -> dirty -> full recovery; marks dirty before serving.
        let cf1 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
            cf_opts.clone(),
        )
        .unwrap();
        let cf1_out = cf1.waiter.wait().unwrap();
        assert!(!cf1_out.was_clean);
        assert!(cf1_out.recovered_regions > 0);
        assert!(
            !offarray_intent_path(&cf_meta_dir, 0).exists(),
            "clean_flag_only must NOT create intent_p0.img"
        );
        let mid_state = read_clean_state(&cf_meta_dir).unwrap().unwrap();
        assert_eq!(
            mid_state,
            CleanState {
                seqno: cf1.seqno,
                clean: false,
            }
        );
        assert_eq!(write_vdev(&cf1.handle, 1, 0, 0x33, 4096), 4096);
        assert_eq!(flush_vdev(&cf1.handle, 1), 0);
        stop_clean(cf1);

        // Clean stop flipped clean_state.json -> clean: true.
        assert!(cf_meta_dir.join(CLEAN_STATE_FILENAME).is_file());
        let clean_st = read_clean_state(&cf_meta_dir).unwrap().unwrap();
        assert!(clean_st.clean);

        // Boot 2: clean restart (0 regions recovered), then UNCLEAN crash (no settle).
        let cf2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
            cf_opts.clone(),
        )
        .unwrap();
        let cf2_out = cf2.waiter.wait().unwrap();
        assert!(
            cf2_out.was_clean,
            "clean_flag_only must restart cleanly after clean stop"
        );
        assert_eq!(cf2_out.recovered_regions, 0);
        assert!(!read_clean_state(&cf_meta_dir).unwrap().unwrap().clean);
        stop_unclean(cf2);

        // After unclean crash, clean_state.json stays clean=false -> Boot 3 forces ALL-DIRTY resync!
        assert!(!read_clean_state(&cf_meta_dir).unwrap().unwrap().clean);
        let cf3 = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), p0_new], cf_opts).unwrap();
        let cf3_out = cf3.waiter.wait().unwrap();
        assert!(
            !cf3_out.was_clean,
            "unclean crash in clean_flag_only must force full resync"
        );
        assert!(cf3_out.recovered_regions > 0);
        stop_clean(cf3);
    }
}
