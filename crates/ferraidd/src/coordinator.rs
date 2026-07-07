//! The array coordinator: one thread owning the `ArrayCore` and everything
//! stateful — parity/data disk IO (via its own io_uring), the SSD metadata
//! stores (sync `FileDev`), stripe locks, and stats.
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
//! Liveness: a stalled executor always implies either an in-flight ring op
//! (its CQE resumes us) or idleness (the armed doorbell resumes us) —
//! metadata IO is synchronous and never parks a task.

use std::cell::Cell;
use std::collections::VecDeque;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use ferraid_common::array::{
    ArrayCore, ArrayError, ArrayStats, DiskHealth, ScrubReport, VerifyMode,
};
use ferraid_common::blockdev::AlignedBuf;
use ferraid_common::blocksum::DiskRef;
use ferraid_common::config::{ArrayConfig, VerifyModeCfg};
use ferraid_common::file_dev::FileDev;
use ferraid_common::rpc::ScrubSummary;

use crate::uring_dev::{UringDev, UringReactor};

type Core = ArrayCore<UringDev, FileDev>;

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
    Io {
        vdev: usize,
        tag: u16,
        op: VdevOp,
        reply: Arc<QueueBridge>,
    },
    Settle {
        done: mpsc::Sender<Result<(), String>>,
    },
    Status {
        done: mpsc::Sender<StatusSnapshot>,
    },
    /// Administratively fail a member disk.
    Fail {
        disk: DiskRef,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Swap a fresh backing device in for a failed member and drive the
    /// background rebuild. `done` fires once the swap is accepted; the rebuild
    /// then proceeds asynchronously (poll `Status` for progress).
    Replace {
        disk: DiskRef,
        path: PathBuf,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Run a full scrub pass. `done` fires only when the scrub COMPLETES,
    /// carrying its summary.
    Scrub {
        done: mpsc::Sender<Result<ScrubSummary, String>>,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub struct StatusSnapshot {
    pub stats: ArrayStats,
    pub dirty_regions: u64,
    pub vdev_sizes: Vec<u64>,
    /// Per-member health, data disks then parity disks.
    pub health: Vec<(DiskRef, DiskHealth)>,
    /// In-flight rebuild progress `(cursor_granule, total_granules)`.
    pub rebuild: Option<(u64, u64)>,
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

    /// Administratively fail `disk`.
    pub fn fail(&self, disk: DiskRef) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Fail { disk, done: tx });
        rx.recv()
            .context("coordinator gone")?
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// Replace `disk` with a fresh backing device at `path` and start a
    /// background rebuild. Returns once the swap is accepted (rebuild runs on).
    pub fn replace(&self, disk: DiskRef, path: PathBuf) -> Result<()> {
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
    pub vdev_sizes: Vec<u64>,
    pub recovered_regions: u64,
    pub was_clean: bool,
}

/// Spawn the coordinator: opens the member devices and metadata stores,
/// runs crash recovery, then serves the mailbox until Shutdown. Returns
/// once recovery is complete and the array is ready for IO.
pub fn spawn(cfg: ArrayConfig) -> Result<CoordinatorBoot> {
    // Safety: fresh eventfd, checked below.
    let doorbell_fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    anyhow::ensure!(doorbell_fd >= 0, "eventfd failed");
    // Safety: we own the fd we just created.
    let doorbell = Arc::new(unsafe { OwnedFd::from_raw_fd(doorbell_fd) });

    let handle = CoordHandle {
        mailbox: Arc::new(Mutex::new(VecDeque::new())),
        doorbell,
    };

    type Ready = Result<(Vec<u64>, u64, bool), String>;
    let (ready_tx, ready_rx) = mpsc::channel::<Ready>();
    let thread_handle = handle.clone();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(cfg, thread_handle, ready_tx.clone());
            if let Err(e) = &res {
                // If boot already succeeded this send is ignored.
                let _ = ready_tx.send(Err(format!("{e:#}")));
            }
            res
        })
        .context("spawn coordinator thread")?;

    match ready_rx.recv() {
        Ok(Ok((vdev_sizes, recovered_regions, was_clean))) => Ok(CoordinatorBoot {
            handle,
            join,
            vdev_sizes,
            recovered_regions,
            was_clean,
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

#[allow(clippy::type_complexity)]
fn run(
    cfg: ArrayConfig,
    handle: CoordHandle,
    ready_tx: mpsc::Sender<Result<(Vec<u64>, u64, bool), String>>,
) -> Result<()> {
    let reactor = UringReactor::new(256)?;
    let mut doorbell_buf = Box::new(0u64);

    let data: Vec<UringDev> = cfg
        .data_disks
        .iter()
        .map(|d| UringDev::open(&d.path, reactor.clone()))
        .collect::<Result<_>>()?;
    let parity: Vec<UringDev> = cfg
        .parity_disks
        .iter()
        .map(|d| UringDev::open(&d.path, reactor.clone()))
        .collect::<Result<_>>()?;
    let vdev_sizes: Vec<u64> = data
        .iter()
        .map(ferraid_common::blockdev::BlockDev::len_bytes)
        .collect();

    let (sums, intent) = crate::create_cmd::open_stores(&cfg)?;
    let verify = match cfg.verify {
        VerifyModeCfg::Off => VerifyMode::Off,
        VerifyModeCfg::Aligned => VerifyMode::Aligned,
    };
    let core: Rc<Core> = ArrayCore::new(cfg.to_layout()?, data, parity, sums, intent, verify)
        .map_err(|e| anyhow::anyhow!("array assembly failed: {e}"))?;

    let exe = Rc::new(smol::LocalExecutor::new());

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

    let _ = ready_tx.send(Ok((
        vdev_sizes.clone(),
        report.regions_recovered,
        report.was_clean,
    )));

    // Main service loop.
    reactor.arm_doorbell(
        handle.doorbell.as_raw_fd(),
        &mut *doorbell_buf as *mut u64 as *mut u8,
    )?;
    let inflight = Rc::new(std::cell::Cell::new(0usize));
    let rebuild_progress: RebuildProgress = Rc::new(Cell::new(None));
    let mut shutting_down = false;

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
                    let _ = done.send(StatusSnapshot {
                        stats: core.stats(),
                        dirty_regions: core.intent().dirty_regions().len() as u64,
                        vdev_sizes: vdev_sizes.clone(),
                        health: core.health(),
                        rebuild: rebuild_progress.get(),
                    });
                }
                CoordMsg::Fail { disk, done } => {
                    // Failing a disk is a synchronous state flip in the core.
                    core.fail_disk(disk);
                    let _ = done.send(Ok(()));
                }
                CoordMsg::Replace { disk, path, done } => {
                    // Open the spare on the coordinator's reactor and swap it
                    // in synchronously; only then start the background rebuild.
                    let swap = UringDev::open(&path, reactor.clone())
                        .map_err(|e| format!("{e:#}"))
                        .and_then(|dev| core.replace_disk(disk, dev).map_err(|e| e.to_string()));
                    match swap {
                        Err(e) => {
                            let _ = done.send(Err(e));
                        }
                        Ok(()) => {
                            let _ = done.send(Ok(()));
                            // Count the rebuild driver in `inflight` so a clean
                            // Shutdown waits for it. Its UringDev IO parks on
                            // the ring, so the main loop's liveness holds.
                            inflight.set(inflight.get() + 1);
                            let core = core.clone();
                            let inflight = inflight.clone();
                            let progress = rebuild_progress.clone();
                            exe.spawn(async move {
                                let res = run_rebuild(&core, &progress).await;
                                progress.set(None);
                                match res {
                                    Ok(()) => log::info!("rebuild of {disk:?} complete"),
                                    Err(e) => log::error!("rebuild of {disk:?} failed: {e}"),
                                }
                                inflight.set(inflight.get() - 1);
                            })
                            .detach();
                        }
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
        adopted: r.adopted,
        repaired_data: r.repaired_data,
        repaired_parity: r.repaired_parity,
        unrecoverable: r.unrecoverable,
    }
}

/// Drive one future to completion on the (otherwise idle) executor+reactor.
fn drive_to_completion<T: 'static>(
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
        // Stalled: must be waiting on ring IO (metadata IO is sync).
        anyhow::ensure!(reactor.has_inflight(), "stalled with no in-flight IO");
        reactor.submit_and_drain()?;
    }
}
