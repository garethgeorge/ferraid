//! The queue↔coordinator transport: the mailbox, its doorbell eventfd, the
//! per-queue completion bridges, and the message/wire types that travel over
//! them.
//!
//! ublk queue threads forward every guest op to the coordinator through the
//! mailbox ([`CoordHandle`]) + eventfd doorbell; completions travel back
//! through per-queue [`QueueBridge`]s that wake the queue's own ring. Both
//! directions ring an [`EventfdDoorbell`] — a fresh eventfd whose only two
//! `unsafe` uses (create it, fire it) live in that one wrapper.
//!
//! No array logic lives here: this module is purely the wire. The
//! service-loop, liveness, and identity/assembly story stays on the
//! coordinator module header.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use ferraid_common::array::{ArrayStats, DiskHealth};
use ferraid_common::blockdev::AlignedBuf;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::{Guid, MemberRole, MemberState};
use ferraid_common::rpc::{RebuildSummary, RecoverySummary, ScrubSummary};

// Bounded round-trip waits for the `CoordHandle` verbs. Every verb is a sync
// mpsc round-trip into the coordinator mailbox; if the coordinator thread is
// dead or wedged, an unbounded `recv()` would block the caller forever —
// `ferraidd stop` would hang inside `ArrayHandle::stop` at `settle()`, and
// the IPC accept loop would wedge on any admin verb. The mailbox is
// Arc-owned, so an unserviced message never drops its reply sender: a
// timeout genuinely means "coordinator not responding", never a racing
// channel teardown.

/// `Status` is computed inline in the service loop (no IO, never spawned);
/// the timeout only covers mailbox/scheduling slack on a loaded machine.
const STATUS_TIMEOUT: Duration = Duration::from_secs(10);
/// `Fail`/`Replace`/`Reattach`/`Scrub` replies each cost at most a bounded
/// amount of metadata IO (a mirrored-config commit; for `Replace`/`Reattach`
/// also formatting the spare's intent log and writing its anchor) — never
/// data-sized work.
const ADMIN_TIMEOUT: Duration = Duration::from_secs(60);
/// `Settle` flushes every member disk and settles all intent logs behind
/// whatever guest IO is still draining; on busy spinning disks that is real
/// work, so it gets a deliberately generous bound.
const SETTLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Wait (bounded) for a coordinator round-trip reply; a timeout or a dead
/// coordinator yields a clear error instead of wedging the caller.
fn recv_reply<T>(
    rx: &mpsc::Receiver<Result<T, String>>,
    timeout: Duration,
    verb: &str,
) -> Result<T> {
    match rx.recv_timeout(timeout) {
        Ok(res) => res.map_err(|e| anyhow::anyhow!(e)),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(anyhow::anyhow!(
            "coordinator did not answer {verb} within {timeout:?}"
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(anyhow::anyhow!("coordinator gone (no reply to {verb})"))
        }
    }
}

/// A single-count wakeup eventfd, wrapping the only `unsafe` this transport
/// needs: creating the fd and firing it with an 8-byte write. Used both for
/// the queue→coordinator doorbell ([`CoordHandle`]) and for each
/// coordinator→queue completion signal ([`QueueBridge`]).
pub(crate) struct EventfdDoorbell(OwnedFd);

impl EventfdDoorbell {
    pub(crate) fn new() -> Result<Self> {
        // Safety: fresh eventfd, checked before wrapping.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        anyhow::ensure!(fd >= 0, "eventfd failed");
        // Safety: we own the fd we just created.
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    /// Fire the doorbell: an 8-byte write that makes the fd readable so a
    /// blocked reader (the coordinator ring, or a queue's own ring) wakes.
    pub(crate) fn ring(&self) {
        let one: u64 = 1;
        // Safety: 8-byte write to our own eventfd.
        let rc = unsafe {
            libc::write(
                self.0.as_raw_fd(),
                &one as *const u64 as *const libc::c_void,
                8,
            )
        };
        debug_assert_eq!(rc, 8);
    }

    pub(crate) fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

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
    doorbell: EventfdDoorbell,
}

impl QueueBridge {
    pub fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            incoming: Mutex::new(VecDeque::new()),
            doorbell: EventfdDoorbell::new()?,
        }))
    }

    pub fn eventfd_raw(&self) -> i32 {
        self.doorbell.as_raw_fd()
    }

    pub fn drain(&self) -> Vec<IoReply> {
        self.incoming.lock().unwrap().drain(..).collect()
    }

    pub(crate) fn complete(&self, reply: IoReply) {
        // Edge-triggered doorbell — same argument as `CoordHandle::send`
        // below: the queue pump (`drain`) empties the whole `VecDeque` to
        // empty under this lock on every wakeup, so a reply pushed while the
        // queue is already non-empty is covered by the wake the
        // empty->non-empty push already scheduled. Ring only on that
        // transition, decided UNDER THE SAME LOCK as the push so it cannot
        // race the pump's drain.
        let was_empty = {
            let mut incoming = self.incoming.lock().unwrap();
            let was_empty = incoming.is_empty();
            incoming.push_back(reply);
            was_empty
        };
        if was_empty {
            self.doorbell.ring();
        }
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
    /// background rebuild. Rejected up front — before any durable side
    /// effect touches the spare or the config — while recovering, while
    /// another replace/rebuild runs, when the target member is not Failed,
    /// or when the spare is too small. Once accepted, the spare gets an
    /// anchor + (for parity) a fresh all-dirty intent log, and the config
    /// records the in-flight replacement before the core swap. `done` fires
    /// once the swap is accepted; the rebuild then proceeds asynchronously
    /// (poll `Status` for progress and `last_rebuild` for the outcome) and
    /// its completion commits the member swap.
    Replace {
        disk: String,
        path: PathBuf,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Rebuild a failed member onto its OWN recorded device — a self-replace
    /// for a disk that dropped at runtime (e.g. a cable pull) and is available
    /// again at the same path. The coordinator resolves the member's recorded
    /// device path and funnels into the exact `Replace` machinery (fresh
    /// device open, fresh GUID, all-dirty intent log for parity,
    /// `ReplacementMeta` crash-visibility, full rebuild, completing config
    /// commit). Rejected like `Replace` — while recovering, while another
    /// replace/rebuild runs, or when the member is not Failed — and
    /// additionally when the member has no recorded device path (it was
    /// assembled with a stand-in for a missing disk; use `Replace` with an
    /// explicit device). `done` fires once the swap is accepted.
    Reattach {
        disk: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Start a background scrub pass. `done` fires as soon as the scrub is
    /// ACCEPTED (rejected while recovering, while another scrub runs, or on
    /// an unhealthy array); progress and outcome are then served by `Status`
    /// (`scrub` / `last_scrub`).
    Scrub {
        done: mpsc::Sender<Result<(), String>>,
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
    /// The member's array-wide position (role-local index), derived from the
    /// document's canonical order via `ArrayMeta::members_with_refs` — the
    /// key for joining against the core's RAM `health` list.
    pub dref: DiskRef,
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
    /// In-flight crash-recovery progress `(regions_done, regions_total)`;
    /// `Some` from boot until the recovery driver finishes.
    pub recovery: Option<(u64, u64)>,
    /// In-flight scrub progress `(cursor_granule, total_granules)`.
    pub scrub: Option<(u64, u64)>,
    /// Outcome of the most recently completed scrub (cleared if a later
    /// scrub fails).
    pub last_scrub: Option<ScrubSummary>,
    /// Outcome of the most recently completed rebuild (success or failure;
    /// `None` until one completes).
    pub last_rebuild: Option<RebuildSummary>,
    /// Outcome of this boot's recovery, once it completes.
    pub last_recovery: Option<RecoverySummary>,
    pub array_name: String,
    pub array_guid: Guid,
    /// Committed config seqno.
    pub seqno: u64,
    /// Members of the committed config document (canonical order).
    pub members: Vec<MemberStatus>,
    /// Stripe-lock / background-step granule size in bytes.
    pub granule_size: u64,
    /// Write-intent dirty-region size in bytes.
    pub region_size: u64,
    /// Bytes of each parity disk covering data (the parity extent).
    pub parity_cover: u64,
}

#[derive(Clone)]
pub struct CoordHandle {
    mailbox: Arc<Mutex<VecDeque<CoordMsg>>>,
    doorbell: Arc<EventfdDoorbell>,
}

impl CoordHandle {
    /// Create an empty mailbox and its doorbell eventfd. The coordinator
    /// thread arms the doorbell fd ([`Self::doorbell_raw`]) and drains the
    /// mailbox ([`Self::take_all`]); every other thread only [`Self::send`]s.
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            mailbox: Arc::new(Mutex::new(VecDeque::new())),
            doorbell: Arc::new(EventfdDoorbell::new()?),
        })
    }

    /// Drain every queued message (the coordinator loop's per-iteration
    /// mailbox pickup). The lock is held only for the drain.
    pub(crate) fn take_all(&self) -> Vec<CoordMsg> {
        self.mailbox.lock().unwrap().drain(..).collect()
    }

    /// The raw doorbell fd, for the coordinator to arm on its ring.
    pub(crate) fn doorbell_raw(&self) -> i32 {
        self.doorbell.as_raw_fd()
    }

    pub fn send(&self, msg: CoordMsg) {
        // Edge-triggered doorbell: ring only when this push takes the mailbox
        // from empty to non-empty. The reader (coordinator loop) drains the
        // WHOLE mailbox to empty under this same lock (`take_all`) on every
        // wakeup, so a message pushed while the mailbox is already non-empty
        // is already covered by the wake the empty->non-empty push scheduled.
        //
        // The empty-check is made UNDER THE SAME LOCK as the push so it cannot
        // race the reader's drain: relative to `take_all`'s locked drain this
        // push is atomic — either it lands first (then `take_all` drains it and
        // its wake is still pending/consumed by the reader before it blocks) or
        // it observes the post-drain empty mailbox and rings. Deciding
        // `was_empty` OUTSIDE the lock would let a drain slip between the push
        // and the check and consume the only wake, stranding the message —
        // violating the liveness rule that every non-empty queue has a pending
        // doorbell wake (docs/02 §4, docs/03 §ring/liveness).
        let was_empty = {
            let mut mailbox = self.mailbox.lock().unwrap();
            let was_empty = mailbox.is_empty();
            mailbox.push_back(msg);
            was_empty
        };
        if was_empty {
            self.doorbell.ring();
        }
    }

    pub fn settle(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Settle { done: tx });
        recv_reply(&rx, SETTLE_TIMEOUT, "settle")
    }

    pub fn status(&self) -> Result<StatusSnapshot> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Status { done: tx });
        // Infallible reply payload, so this one skips `recv_reply`; the
        // bounded wait serves the same liveness contract (see the timeout
        // constants above).
        rx.recv_timeout(STATUS_TIMEOUT)
            .context("coordinator not responding")
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Fail { disk, done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "fail")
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
        recv_reply(&rx, ADMIN_TIMEOUT, "replace")
    }

    /// Rebuild the failed member named `disk` onto its own recorded device
    /// (a self-replace; see [`CoordMsg::Reattach`]). Returns once the swap is
    /// accepted (the full rebuild runs on).
    pub fn reattach(&self, disk: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Reattach { disk, done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "reattach")
    }

    /// Start a background scrub; returns once it is accepted. Poll
    /// [`Self::status`] for progress (`scrub`) and the outcome
    /// (`last_scrub`).
    pub fn scrub(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Scrub { done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "scrub")
    }

    pub fn shutdown(&self) {
        self.send(CoordMsg::Shutdown);
    }
}
