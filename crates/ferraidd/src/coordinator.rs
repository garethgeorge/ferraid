//! The array coordinator: one thread owning the `ArrayCore` and everything
//! stateful — all member-disk IO (via its own io_uring), the per-parity-disk
//! write-intent logs (tail metadata windows of the same disks), the mirrored
//! on-disk config, stripe locks, and stats.
//!
//! ublk queue threads forward every guest op here through a mailbox +
//! eventfd doorbell (the pattern validated by `coordinator_spike`);
//! completions travel back through per-queue [`QueueBridge`]s that wake the
//! queue's own ring. The loop:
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
//! or idleness (the armed doorbell resumes us). A background ticker thread
//! feeds `CoordMsg::Tick` through the ordinary mailbox for dwell-based lazy
//! intent clearing; wall-clock time exists only in that thread, never in
//! the core.
//!
//! Identity now lives on the disks: [`spawn`] takes the member device PATHS
//! (assembly must happen on the coordinator thread — `UringDev` is
//! `Rc`-based and `!Send`), runs [`crate::discovery::assemble`], and owns
//! the resulting [`ConfigMirror`]. Admin verbs that change membership
//! (`Fail`, `Replace`) commit through the mirror.

use std::cell::Cell;
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use ferraid_common::array::{ArrayCore, ArrayError, ArrayStats, DiskHealth, ScrubReport};
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::config_store::ConfigMirror;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::IntentLog;
use ferraid_common::meta::{ArrayMeta, Guid, MemberRole, MemberState, ReplacementMeta};
use ferraid_common::meta_region::{Anchor, DATA_META_BYTES, MetaGeometry, MetaParams};
use ferraid_common::rpc::ScrubSummary;

use crate::create_cmd::config_slot_bytes;
use crate::uring_dev::{UringDev, UringReactor};

type Dev = WindowedDev<UringDev>;
type Core = ArrayCore<Dev>;

/// The config mirror over the live member disks, plus the coordinator-local
/// state that keeps admin updates single-flight without holding a `RefCell`
/// borrow across an await: an updater TAKES the mirror out of the cell,
/// awaits the commit, and puts it back (concurrent updates get a retryable
/// error — admin verbs are rare).
type Mirror = ConfigMirror<UringDev>;
type MirrorCell = Rc<RefCell<Option<Mirror>>>;
/// The committed document + seqno, cached for lock-free `Status` reads.
type DocCache = Rc<RefCell<(ArrayMeta, u64)>>;
/// The live mirror fan-out set, keyed by member GUID. Handlers edit this
/// (drop a failed disk, adopt a spare); every commit re-syncs the mirror's
/// disk list from it.
type MirrorSet = Rc<RefCell<BTreeMap<Guid, (UringDev, MetaGeometry)>>>;

/// Dwell before an idle dirty region is durably cleared, and the tick cadence
/// that drives it.
const DWELL_MS: u64 = 10_000;
const TICK_MS: u64 = 2_000;

/// Latest rebuild progress `(cursor_granule, total_granules)`, tracked by the
/// coordinator because `ArrayCore` exposes no getter for in-flight progress.
/// The rebuild driver updates it; `Status` reads it; it is cleared to `None`
/// when the rebuild finishes (or fails).
type RebuildProgress = Rc<Cell<Option<(u64, u64)>>>;

pub enum VdevOp {
    Read { off: u64, len: u32 },
    Write { off: u64, data: AlignedBuf },
    Flush,
}

pub struct IoReply {
    pub tag: u16,
    /// ublk result convention: bytes transferred, or negative errno.
    pub result: i32,
    /// Filled for successful reads.
    pub data: Option<AlignedBuf>,
}

/// Coordinator→queue completion channel. Owned jointly (Arc) so replies
/// arriving after a queue thread exits still have a live eventfd to hit.
pub struct QueueBridge {
    incoming: Mutex<VecDeque<IoReply>>,
    eventfd: OwnedFd,
}

impl QueueBridge {
    pub fn new() -> Result<Arc<Self>> {
        // Safety: fresh eventfd, checked before wrapping.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        anyhow::ensure!(fd >= 0, "eventfd failed");
        Ok(Arc::new(Self {
            incoming: Mutex::new(VecDeque::new()),
            // Safety: we own the fd we just created.
            eventfd: unsafe { OwnedFd::from_raw_fd(fd) },
        }))
    }

    pub fn eventfd_raw(&self) -> i32 {
        self.eventfd.as_raw_fd()
    }

    pub fn drain(&self) -> Vec<IoReply> {
        self.incoming.lock().unwrap().drain(..).collect()
    }

    fn complete(&self, reply: IoReply) {
        self.incoming.lock().unwrap().push_back(reply);
        let one: u64 = 1;
        // Safety: 8-byte write to our own eventfd.
        let rc = unsafe {
            libc::write(
                self.eventfd.as_raw_fd(),
                &one as *const u64 as *const libc::c_void,
                8,
            )
        };
        debug_assert_eq!(rc, 8);
    }
}

pub enum CoordMsg {
    /// The guest data path: one forwarded ublk op (read/write/flush) against
    /// data vdev `vdev`. Runs through `ArrayCore`; the result travels back to
    /// the originating queue via `reply` (its `QueueBridge`), tagged with
    /// `tag` so the queue can match it to the in-flight ublk request.
    Io {
        vdev: usize,
        tag: u16,
        op: VdevOp,
        reply: Arc<QueueBridge>,
    },
    /// Durably quiesce the array to a clean point (`core.settle()`): flush
    /// in-flight IO and settle pending intent state. `done` fires once the
    /// array is quiescent.
    Settle {
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Sample current array state for the admin/CLI: core stats, dirty-region
    /// count, per-member health, rebuild progress, and the cached committed
    /// config document. A lock-free read that never blocks the loop; `done`
    /// carries the snapshot.
    Status { done: mpsc::Sender<StatusSnapshot> },
    /// Administratively fail a member disk (`disk` is a config member name
    /// or a >= 8-hex-char GUID prefix). Flips the core state AND durably
    /// records `state: failed` in the mirrored config; `done` fires after
    /// the config commit.
    Fail {
        disk: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Swap a fresh backing device in for a failed member (`disk` is a
    /// config member name or a >= 8-hex-char GUID prefix) and drive the
    /// background rebuild. The spare gets an anchor +
    /// (for parity) a fresh all-dirty intent log, and the config records the
    /// in-flight replacement before the core swap. `done` fires once the
    /// swap is accepted; the rebuild then proceeds asynchronously (poll
    /// `Status` for progress) and its completion commits the member swap.
    Replace {
        disk: String,
        path: PathBuf,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Run a full scrub pass. `done` fires only when the scrub COMPLETES,
    /// carrying its summary.
    Scrub {
        done: mpsc::Sender<Result<ScrubSummary, String>>,
    },
    /// Periodic heartbeat from the ticker thread: drive dwell-based lazy
    /// intent clearing. `now_ms` is the ticker's monotonic clock.
    Tick { now_ms: u64 },
    /// Request a graceful shutdown: stop accepting new work and exit the
    /// service loop once all in-flight tasks and ring IO have drained (and the
    /// ticker thread is stopped). Fire-and-forget; no reply.
    Shutdown,
}

/// One config member as reported by `Status` (from the committed document).
#[derive(Debug, Clone)]
pub struct MemberStatus {
    pub name: String,
    pub guid: Guid,
    pub role: MemberRole,
    pub state: MemberState,
    /// Device path the member was opened from (empty when unknown — e.g. a
    /// missing failed disk served by a stand-in).
    pub dev_path: String,
}

#[derive(Debug, Clone)]
pub struct StatusSnapshot {
    pub stats: ArrayStats,
    pub dirty_regions: u64,
    pub vdev_sizes: Vec<u64>,
    /// Per-member RAM health, data disks then parity disks.
    pub health: Vec<(DiskRef, DiskHealth)>,
    /// In-flight rebuild progress `(cursor_granule, total_granules)`.
    pub rebuild: Option<(u64, u64)>,
    pub array_name: String,
    pub array_guid: Guid,
    /// Committed config seqno.
    pub seqno: u64,
    /// Members of the committed config document (canonical order).
    pub members: Vec<MemberStatus>,
}

#[derive(Clone)]
pub struct CoordHandle {
    mailbox: Arc<Mutex<VecDeque<CoordMsg>>>,
    doorbell: Arc<OwnedFd>,
}

impl CoordHandle {
    pub fn send(&self, msg: CoordMsg) {
        self.mailbox.lock().unwrap().push_back(msg);
        let one: u64 = 1;
        // Safety: 8-byte write to our own eventfd.
        let rc = unsafe {
            libc::write(
                self.doorbell.as_raw_fd(),
                &one as *const u64 as *const libc::c_void,
                8,
            )
        };
        debug_assert_eq!(rc, 8);
    }

    pub fn settle(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Settle { done: tx });
        rx.recv()
            .context("coordinator gone")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    pub fn status(&self) -> Result<StatusSnapshot> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Status { done: tx });
        rx.recv().context("coordinator gone")
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Fail { disk, done: tx });
        rx.recv()
            .context("coordinator gone")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// Replace the failed member named `disk` with a fresh backing device at
    /// `path` and start a background rebuild. Returns once the swap is
    /// accepted (rebuild runs on).
    pub fn replace(&self, disk: String, path: PathBuf) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Replace {
            disk,
            path,
            done: tx,
        });
        rx.recv()
            .context("coordinator gone")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// Run a scrub, blocking until it completes; returns its summary.
    pub fn scrub(&self) -> Result<ScrubSummary> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Scrub { done: tx });
        rx.recv()
            .context("coordinator gone")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    pub fn shutdown(&self) {
        self.send(CoordMsg::Shutdown);
    }
}

pub struct CoordinatorBoot {
    pub handle: CoordHandle,
    pub join: std::thread::JoinHandle<Result<()>>,
    /// vdev sizes = each data member's USABLE length (below its tail
    /// metadata reserve), in `DiskRef::Data` order.
    pub vdev_sizes: Vec<u64>,
    /// Data member names from the config, matching `vdev_sizes`.
    pub vdev_names: Vec<String>,
    /// The adopted config document.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    pub recovered_regions: u64,
    pub was_clean: bool,
}

/// What the coordinator thread reports back once recovery finished.
struct BootInfo {
    vdev_sizes: Vec<u64>,
    vdev_names: Vec<String>,
    meta: ArrayMeta,
    seqno: u64,
    recovered_regions: u64,
    was_clean: bool,
}

/// Spawn the coordinator: assembles the pool from the given member device
/// paths (anchors + mirrored config), opens the metadata stores, runs crash
/// recovery, then serves the mailbox until Shutdown. Returns once recovery
/// is complete and the array is ready for IO.
///
/// Assembly happens ON the coordinator thread: `UringDev` handles are
/// `Rc`-based and cannot cross threads, so only the paths do.
pub fn spawn(devices: Vec<PathBuf>) -> Result<CoordinatorBoot> {
    // Safety: fresh eventfd, checked below.
    let doorbell_fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    anyhow::ensure!(doorbell_fd >= 0, "eventfd failed");
    // Safety: we own the fd we just created.
    let doorbell = Arc::new(unsafe { OwnedFd::from_raw_fd(doorbell_fd) });

    let handle = CoordHandle {
        mailbox: Arc::new(Mutex::new(VecDeque::new())),
        doorbell,
    };

    let (ready_tx, ready_rx) = mpsc::channel::<Result<BootInfo, String>>();
    let thread_handle = handle.clone();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(devices, thread_handle, ready_tx.clone());
            if let Err(e) = &res {
                // If boot already succeeded this send is ignored.
                let _ = ready_tx.send(Err(format!("{e:#}")));
            }
            res
        })
        .context("spawn coordinator thread")?;

    match ready_rx.recv() {
        Ok(Ok(info)) => Ok(CoordinatorBoot {
            handle,
            join,
            vdev_sizes: info.vdev_sizes,
            vdev_names: info.vdev_names,
            meta: info.meta,
            seqno: info.seqno,
            recovered_regions: info.recovered_regions,
            was_clean: info.was_clean,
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

/// Resolve a `disk` spec (config member NAME first, then an unambiguous
/// member-GUID hex prefix of >= 8 characters) to its `DiskRef` (role-local
/// position), GUID and role.
fn resolve_member(meta: &ArrayMeta, spec: &str) -> Result<(DiskRef, Guid, MemberRole), String> {
    let target = crate::cli::resolve_member_spec(meta, spec)?;
    let (mut di, mut pi) = (0u32, 0u32);
    for m in &meta.members {
        let dref = match m.role {
            MemberRole::Data => {
                let r = DiskRef::Data(di);
                di += 1;
                r
            }
            MemberRole::Parity => {
                let r = DiskRef::Parity(pi);
                pi += 1;
                r
            }
        };
        if m.guid == target.guid {
            return Ok((dref, m.guid, m.role));
        }
    }
    Err(format!("no such member: {spec}"))
}

/// Commit one config edit through the mirror: take the mirror out of its
/// cell (single-flight), re-sync its disk fan-out from the live set, write
/// seqno+1 to every disk, refresh the doc cache, and put the mirror back.
async fn commit_update(
    mirror_cell: &MirrorCell,
    doc_cache: &DocCache,
    mirror_set: &MirrorSet,
    edit: impl FnOnce(&mut ArrayMeta),
) -> Result<u64, String> {
    let Some(mut mirror) = mirror_cell.borrow_mut().take() else {
        return Err("another config update is in flight; retry".into());
    };
    let disks: Vec<(UringDev, MetaGeometry)> = mirror_set.borrow().values().cloned().collect();
    mirror.set_disks(disks);
    let res = mirror.update(edit).await;
    let out = match res {
        Ok(seqno) => {
            *doc_cache.borrow_mut() = (mirror.current(), seqno);
            Ok(seqno)
        }
        Err(e) => Err(format!("config update failed: {e}")),
    };
    *mirror_cell.borrow_mut() = Some(mirror);
    out
}

fn run(
    devices: Vec<PathBuf>,
    handle: CoordHandle,
    ready_tx: mpsc::Sender<Result<BootInfo, String>>,
) -> Result<()> {
    let reactor = UringReactor::new(256)?;
    let mut doorbell_buf = Box::new(0u64);

    // Assemble the pool from the disks themselves: anchors give geometry,
    // the mirrored config gives membership/roles/state (the authority).
    let assembly = crate::discovery::assemble(&devices, &reactor)?;
    let meta = assembly.meta.clone();
    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let array_guid = meta.array_guid;
    let uuid = array_guid.uuid16();

    // Data members: the vdev exposes the USABLE prefix (below the 64 MiB
    // tail metadata reserve) through a zero-based window.
    let mut data: Vec<Dev> = Vec::with_capacity(assembly.data.len());
    let mut vdev_names: Vec<String> = Vec::with_capacity(assembly.data.len());
    for md in &assembly.data {
        data.push(
            WindowedDev::new(md.dev.clone(), 0, md.geom.usable())
                .map_err(|e| anyhow::anyhow!("window {}: {e}", md.member.name))?,
        );
        vdev_names.push(md.member.name.clone());
    }
    let vdev_sizes: Vec<u64> = data.iter().map(BlockDev::len_bytes).collect();

    // Parity members: the usable prefix is the parity member; the tail
    // window carries that disk's own write-intent log. Same UringDev handle
    // (cheap clone) — every byte of IO goes through the one ring.
    let parity_cover = layout.required_parity_len(vdev_sizes.iter().copied());
    let iparams = crate::create_cmd::intent_params(uuid, layout.region_size(), parity_cover);
    let mut parity: Vec<Dev> = Vec::with_capacity(assembly.parity.len());
    let mut parity_meta: Vec<(UringDev, MetaGeometry, String)> =
        Vec::with_capacity(assembly.parity.len());
    for md in &assembly.parity {
        parity.push(
            md.geom
                .parity_data(md.dev.clone())
                .map_err(|e| anyhow::anyhow!("parity window {}: {e}", md.member.name))?,
        );
        parity_meta.push((md.dev.clone(), md.geom, md.member.name.clone()));
    }

    let exe = Rc::new(smol::LocalExecutor::new());

    // Open each parity disk's own intent log. A window with no valid log
    // (never formatted / damaged beyond both header slots / a stand-in) is
    // recreated ALL-DIRTY: that disk's parity is recovery-suspect in full,
    // and the recover() below rebuilds it. This IO parks on the ring.
    let intents: Vec<IntentLog<Dev>> = drive_to_completion(&exe, &reactor, {
        let iparams = iparams.clone();
        async move {
            let mut intents = Vec::with_capacity(parity_meta.len());
            for (dev, geom, name) in parity_meta {
                let window = geom
                    .intent_window(dev.clone())
                    .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))?;
                // An intent log whose geometry disagrees with the config
                // (region size/count changed — e.g. an offline `add`/`remove`
                // was torn before its config commit) is as unusable as a
                // missing one: recreate it all-dirty.
                let opened = crate::create_cmd::open_parity_intent(window, uuid)
                    .await?
                    .filter(|log| {
                        let p = log.params();
                        let ok = p.region_size() == iparams.region_size()
                            && p.region_count() == iparams.region_count();
                        if !ok {
                            log::warn!(
                                "parity disk {name}: intent log geometry ({} regions of {}) \
                                 disagrees with the config ({} regions of {})",
                                p.region_count(),
                                p.region_size(),
                                iparams.region_count(),
                                iparams.region_size()
                            );
                        }
                        ok
                    });
                let log = match opened {
                    Some(log) => log,
                    None => {
                        log::warn!(
                            "parity disk {name}: no valid intent log; recreating all-dirty \
                             (full parity recovery for this disk)"
                        );
                        let window = geom
                            .intent_window(dev)
                            .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))?;
                        let log = IntentLog::create(window, iparams.clone())
                            .await
                            .map_err(|e| anyhow::anyhow!("recreate intent log {name}: {e}"))?;
                        log.mark_dirty(0..iparams.region_count())
                            .await
                            .map_err(|e| anyhow::anyhow!("mark all dirty {name}: {e}"))?;
                        log
                    }
                };
                intents.push(log);
            }
            Ok::<_, anyhow::Error>(intents)
        }
    })??;

    let core: Rc<Core> = ArrayCore::new(layout, data, parity, intents)
        .map_err(|e| anyhow::anyhow!("array assembly failed: {e}"))?;

    // Apply the config's durable Failed states BEFORE recovery so the core
    // never trusts (or writes) those members. Discovery guarantees no data
    // member is Failed (recover() must read every data disk), so only
    // parity members can arrive Failed here — including stand-ins.
    for (j, md) in assembly.parity.iter().enumerate() {
        if md.member.state == MemberState::Failed {
            log::warn!(
                "holding parity member {} failed per the config{}",
                md.member.name,
                if md.standin { " (inert stand-in)" } else { "" }
            );
            core.fail_disk(DiskRef::Parity(j as u32));
        }
    }

    // Crash recovery before serving any IO.
    let report = drive_to_completion(&exe, &reactor, {
        let core = core.clone();
        async move { core.recover().await }
    })?
    .map_err(|e| anyhow::anyhow!("recovery failed: {e}"))?;
    log::info!(
        "recovery: clean={} regions={} granules={}",
        report.was_clean,
        report.regions_recovered,
        report.granules_rewritten
    );

    let _ = ready_tx.send(Ok(BootInfo {
        vdev_sizes: vdev_sizes.clone(),
        vdev_names,
        meta: meta.clone(),
        seqno: assembly.seqno,
        recovered_regions: report.regions_recovered,
        was_clean: report.was_clean,
    }));

    // Admin state: the mirror (single-flight cell), the committed-doc cache
    // for Status, and the live fan-out set keyed by member GUID.
    let mirror_cell: MirrorCell = Rc::new(RefCell::new(Some(assembly.mirror)));
    let doc_cache: DocCache = Rc::new(RefCell::new((meta, assembly.seqno)));
    let mirror_set: MirrorSet = Rc::new(RefCell::new(
        assembly
            .data
            .iter()
            .chain(assembly.parity.iter())
            .filter(|md| md.member.state == MemberState::Ok && !md.standin)
            .map(|md| (md.member.guid, (md.dev.clone(), md.geom)))
            .collect(),
    ));
    // Member GUID -> the device path it was opened from, for `Status`
    // reporting (stand-ins map to "" — the real disk is absent).
    let dev_paths: Rc<RefCell<BTreeMap<Guid, String>>> = Rc::new(RefCell::new(
        assembly
            .data
            .iter()
            .chain(assembly.parity.iter())
            .map(|md| (md.member.guid, md.path.display().to_string()))
            .collect(),
    ));

    // Main service loop.
    reactor.arm_doorbell(
        handle.doorbell.as_raw_fd(),
        &mut *doorbell_buf as *mut u64 as *mut u8,
    )?;
    let inflight = Rc::new(std::cell::Cell::new(0usize));
    let rebuild_progress: RebuildProgress = Rc::new(Cell::new(None));
    let clear_running = Rc::new(Cell::new(false));
    let mut shutting_down = false;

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
        let msgs: Vec<CoordMsg> = handle.mailbox.lock().unwrap().drain(..).collect();
        for msg in msgs {
            match msg {
                CoordMsg::Io {
                    vdev,
                    tag,
                    op,
                    reply,
                } => {
                    inflight.set(inflight.get() + 1);
                    let core = core.clone();
                    let inflight = inflight.clone();
                    exe.spawn(async move {
                        let (result, data) = handle_io(&core, vdev, op).await;
                        reply.complete(IoReply { tag, result, data });
                        inflight.set(inflight.get() - 1);
                    })
                    .detach();
                }
                CoordMsg::Settle { done } => {
                    inflight.set(inflight.get() + 1);
                    let core = core.clone();
                    let inflight = inflight.clone();
                    exe.spawn(async move {
                        let res = core.settle().await.map_err(|e| e.to_string());
                        let _ = done.send(res);
                        inflight.set(inflight.get() - 1);
                    })
                    .detach();
                }
                CoordMsg::Status { done } => {
                    let (doc, seqno) = doc_cache.borrow().clone();
                    let paths = dev_paths.borrow();
                    let members = doc
                        .members
                        .iter()
                        .map(|m| MemberStatus {
                            name: m.name.clone(),
                            guid: m.guid,
                            role: m.role,
                            state: m.state,
                            dev_path: paths.get(&m.guid).cloned().unwrap_or_default(),
                        })
                        .collect();
                    drop(paths);
                    let _ = done.send(StatusSnapshot {
                        stats: core.stats(),
                        dirty_regions: core.dirty_region_union().len() as u64,
                        vdev_sizes: vdev_sizes.clone(),
                        health: core.health(),
                        rebuild: rebuild_progress.get(),
                        array_name: doc.array_name.clone(),
                        array_guid: doc.array_guid,
                        seqno,
                        members,
                    });
                }
                CoordMsg::Fail { disk, done } => {
                    let resolved = {
                        let doc = &doc_cache.borrow().0;
                        resolve_member(doc, &disk)
                    };
                    match resolved {
                        Err(e) => {
                            let _ = done.send(Err(e));
                        }
                        Ok((dref, guid, _role)) => {
                            // Failing a disk is a synchronous state flip in
                            // the core; the durable state flip (and dropping
                            // the disk from the config fan-out — a failed
                            // disk is never written again) commits async.
                            core.fail_disk(dref);
                            mirror_set.borrow_mut().remove(&guid);
                            inflight.set(inflight.get() + 1);
                            let inflight = inflight.clone();
                            let mirror_cell = mirror_cell.clone();
                            let doc_cache = doc_cache.clone();
                            let mirror_set = mirror_set.clone();
                            exe.spawn(async move {
                                let res =
                                    commit_update(&mirror_cell, &doc_cache, &mirror_set, |m| {
                                        if let Some(mm) =
                                            m.members.iter_mut().find(|mm| mm.guid == guid)
                                        {
                                            mm.state = MemberState::Failed;
                                        }
                                    })
                                    .await
                                    .map(|_| ());
                                let _ = done.send(res);
                                inflight.set(inflight.get() - 1);
                            })
                            .detach();
                        }
                    }
                }
                CoordMsg::Replace { disk, path, done } => {
                    let resolved = {
                        let doc = &doc_cache.borrow().0;
                        resolve_member(doc, &disk)
                    };
                    let (dref, old_guid, role) = match resolved {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = done.send(Err(e));
                            continue;
                        }
                    };
                    // Open the spare on the coordinator's reactor; everything
                    // else (anchor, intent format, config commit, swap,
                    // rebuild) runs as a task whose IO parks on the ring.
                    let dev = match UringDev::open(&path, reactor.clone()) {
                        Err(e) => {
                            let _ = done.send(Err(format!("{e:#}")));
                            continue;
                        }
                        Ok(dev) => dev,
                    };
                    let spare_guid = match crate::create_cmd::generate_guid() {
                        Err(e) => {
                            let _ = done.send(Err(format!("{e:#}")));
                            continue;
                        }
                        Ok(g) => g,
                    };
                    inflight.set(inflight.get() + 1);
                    let core = core.clone();
                    let inflight = inflight.clone();
                    let progress = rebuild_progress.clone();
                    let iparams = iparams.clone();
                    let region_size = core.layout().region_size();
                    let mirror_cell = mirror_cell.clone();
                    let doc_cache = doc_cache.clone();
                    let mirror_set = mirror_set.clone();
                    let dev_paths = dev_paths.clone();
                    let spare_path = path.display().to_string();
                    exe.spawn(async move {
                        let swap = prep_and_swap_spare(
                            &core,
                            dref,
                            role,
                            old_guid,
                            spare_guid,
                            array_guid,
                            dev.clone(),
                            region_size,
                            &iparams,
                            &mirror_cell,
                            &doc_cache,
                            &mirror_set,
                        )
                        .await;
                        let geom = match swap {
                            Err(e) => {
                                let _ = done.send(Err(e));
                                inflight.set(inflight.get() - 1);
                                return;
                            }
                            Ok(geom) => {
                                let _ = done.send(Ok(()));
                                geom
                            }
                        };
                        let res = run_rebuild(&core, &progress).await;
                        progress.set(None);
                        match res {
                            Ok(()) => {
                                // The completing config update IS the atomic
                                // "rebuild done" commit: swap the spare into
                                // the member slot (keep the name), drop the
                                // replacement record, and adopt the spare
                                // into the mirror fan-out (the old disk is
                                // already gone from it).
                                mirror_set.borrow_mut().insert(spare_guid, (dev, geom));
                                let commit =
                                    commit_update(&mirror_cell, &doc_cache, &mirror_set, |m| {
                                        if let Some(mm) =
                                            m.members.iter_mut().find(|mm| mm.guid == old_guid)
                                        {
                                            mm.guid = spare_guid;
                                            mm.state = MemberState::Ok;
                                        }
                                        m.replacements.retain(|r| r.new != spare_guid);
                                    })
                                    .await;
                                match commit {
                                    Ok(seqno) => {
                                        let mut paths = dev_paths.borrow_mut();
                                        paths.remove(&old_guid);
                                        paths.insert(spare_guid, spare_path);
                                        drop(paths);
                                        log::info!(
                                            "rebuild of {disk} complete (config seqno {seqno})"
                                        )
                                    }
                                    Err(e) => log::error!(
                                        "rebuild of {disk} complete but the config commit \
                                         failed: {e} (the replacement record remains; the \
                                         next assembly will report it)"
                                    ),
                                }
                            }
                            Err(e) => {
                                // The replacement record stays in the config;
                                // the next assembly logs it and the operator
                                // re-runs replace.
                                log::error!("rebuild of {disk} failed: {e}");
                            }
                        }
                        inflight.set(inflight.get() - 1);
                    })
                    .detach();
                }
                CoordMsg::Tick { now_ms } => {
                    // Dwell-based lazy clearing; at most one driver in flight.
                    if !clear_running.get() {
                        clear_running.set(true);
                        inflight.set(inflight.get() + 1);
                        let core = core.clone();
                        let inflight = inflight.clone();
                        let clear_running = clear_running.clone();
                        exe.spawn(async move {
                            match core.clear_idle(now_ms, DWELL_MS).await {
                                Ok(0) => {}
                                Ok(n) => log::debug!("cleared {n} idle intent region(s)"),
                                Err(e) => log::warn!("clear_idle failed: {e}"),
                            }
                            clear_running.set(false);
                            inflight.set(inflight.get() - 1);
                        })
                        .detach();
                    }
                }
                CoordMsg::Scrub { done } => {
                    // Count the scrub driver in `inflight` so a clean Shutdown
                    // waits for it; scrub/rebuild are resumable, so an operator
                    // may also SIGKILL and re-run.
                    inflight.set(inflight.get() + 1);
                    let core = core.clone();
                    let inflight = inflight.clone();
                    exe.spawn(async move {
                        match run_scrub(&core).await {
                            Ok(report) => {
                                log::info!("scrub complete: {report:?}");
                                let _ = done.send(Ok(scrub_summary(&report)));
                            }
                            Err(e) => {
                                log::error!("scrub failed: {e}");
                                let _ = done.send(Err(e.to_string()));
                            }
                        }
                        inflight.set(inflight.get() - 1);
                    })
                    .detach();
                }
                CoordMsg::Shutdown => shutting_down = true,
            }
        }

        while exe.try_tick() {}

        if shutting_down && inflight.get() == 0 && !reactor.has_inflight() {
            log::info!("coordinator shutting down");
            ticker_stop.store(true, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }

        if reactor.submit_and_drain()? {
            reactor.arm_doorbell(
                handle.doorbell.as_raw_fd(),
                &mut *doorbell_buf as *mut u64 as *mut u8,
            )?;
        }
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
        VdevOp::Write { off, data } => match core.write(vdev, off, &data).await {
            Ok(()) => (data.len() as i32, None),
            Err(e) => {
                log::warn!("write vdev {vdev} off {off}: {e}");
                (err_to_result(&e), None)
            }
        },
        VdevOp::Flush => match core.flush(vdev).await {
            Ok(()) => (0, None),
            Err(e) => {
                log::warn!("flush vdev {vdev}: {e}");
                (err_to_result(&e), None)
            }
        },
    }
}

/// Prepare a spare and swap it in for the failed member `dref`:
///
/// 1. Lay out the spare's tail geometry (data: the fixed 64 MiB reserve;
///    parity: sized for the array's region size) and, for parity, format a
///    fresh ALL-DIRTY intent log there (the old log died with the old disk;
///    all-dirty keeps the new disk recovery-suspect until settle/dwell
///    clearing certifies it).
/// 2. Write the spare's identity anchor (write-once).
/// 3. Durably record the in-flight replacement in the mirrored config —
///    BEFORE the core swap, so a crash mid-rebuild is visible to the next
///    assembly.
/// 4. Swap the spare into the core (`replace_disk`), which starts the
///    rebuild state machine.
///
/// Returns the spare's geometry (needed to adopt it into the mirror on
/// rebuild completion).
#[allow(clippy::too_many_arguments)]
async fn prep_and_swap_spare(
    core: &Core,
    dref: DiskRef,
    role: MemberRole,
    old_guid: Guid,
    spare_guid: Guid,
    array_guid: Guid,
    dev: UringDev,
    region_size: u64,
    iparams: &ferraid_common::intent::IntentParams,
    mirror_cell: &MirrorCell,
    doc_cache: &DocCache,
    mirror_set: &MirrorSet,
) -> Result<MetaGeometry, String> {
    let (geom, member_dev, intent) = match role {
        MemberRole::Data => {
            let geom = MetaGeometry::data(dev.len_bytes(), DATA_META_BYTES, config_slot_bytes())
                .map_err(|e| format!("spare too small for the data tail reserve: {e}"))?;
            let wdev =
                WindowedDev::new(dev.clone(), 0, geom.usable()).map_err(|e| e.to_string())?;
            (geom, wdev, None)
        }
        MemberRole::Parity => {
            let geom = MetaGeometry::parity(dev.len_bytes(), region_size, MetaParams::default())
                .map_err(|e| e.to_string())?;
            let window = geom.intent_window(dev.clone()).map_err(|e| e.to_string())?;
            let log = IntentLog::create(window, iparams.clone())
                .await
                .map_err(|e| format!("format spare intent log: {e}"))?;
            log.mark_dirty(0..iparams.region_count())
                .await
                .map_err(|e| format!("mark spare all-dirty: {e}"))?;
            let pdev = geom.parity_data(dev.clone()).map_err(|e| e.to_string())?;
            (geom, pdev, Some(log))
        }
    };
    geom.write_anchor(
        &dev,
        &Anchor {
            array_guid,
            disk_guid: spare_guid,
            meta_len: geom.meta_len(),
            role,
        },
    )
    .await
    .map_err(|e| format!("write spare anchor: {e}"))?;

    // The old disk is dead (core-failed); config commits must not depend on
    // it. (If it was admin-failed it is already out of the fan-out set.)
    mirror_set.borrow_mut().remove(&old_guid);
    commit_update(mirror_cell, doc_cache, mirror_set, |m| {
        m.replacements.push(ReplacementMeta {
            old: old_guid,
            new: spare_guid,
            role,
        });
    })
    .await?;

    core.replace_disk(dref, member_dev, intent)
        .map_err(|e| e.to_string())?;
    Ok(geom)
}

/// Background rebuild driver: step until the rebuild reports done, recording
/// the latest progress for `Status` after each step. IO parks on the ring, so
/// the coordinator loop stays live.
async fn run_rebuild(core: &Core, progress: &RebuildProgress) -> Result<(), ArrayError> {
    loop {
        let p = core.rebuild_step(16).await?;
        progress.set(Some((p.cursor_granule, p.total_granules)));
        if p.done {
            return Ok(());
        }
    }
}

/// Background scrub driver: step until the scrub reports done, returning the
/// final report.
async fn run_scrub(core: &Core) -> Result<ScrubReport, ArrayError> {
    loop {
        let r = core.scrub_step(32).await?;
        if r.done {
            return Ok(r);
        }
    }
}

/// Project a core `ScrubReport` onto the wire `ScrubSummary`.
fn scrub_summary(r: &ScrubReport) -> ScrubSummary {
    ScrubSummary {
        total_granules: r.total_granules,
        clean: r.clean,
        repaired_parity: r.repaired_parity,
    }
}

/// Drive one future to completion on the (otherwise idle) executor+reactor.
/// Shared with pre-serving discovery/assembly, which runs on the same
/// thread and reactor.
pub(crate) fn drive_to_completion<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let slot: Rc<std::cell::RefCell<Option<T>>> = Rc::new(std::cell::RefCell::new(None));
    {
        let slot = slot.clone();
        exe.spawn(async move {
            *slot.borrow_mut() = Some(fut.await);
        })
        .detach();
    }
    loop {
        while exe.try_tick() {}
        if let Some(v) = slot.borrow_mut().take() {
            return Ok(v);
        }
        // Stalled: must be waiting on ring IO (ALL IO, intent-log metadata
        // included, goes through UringDev on this ring).
        anyhow::ensure!(reactor.has_inflight(), "stalled with no in-flight IO");
        reactor.submit_and_drain()?;
    }
}
