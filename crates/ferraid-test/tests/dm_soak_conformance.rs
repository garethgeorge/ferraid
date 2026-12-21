//! Nightly-tier SOAK FUZZER: a seeded random walk of admin operations and
//! fault injections against a REAL `ferraid` daemon serving real ublk
//! vdevs, with CONTINUOUS background block IO hammering the vdevs the whole
//! time. Admin operations and failures are injected INTO live traffic:
//! IO is in flight while rebuilds run, while scrubs run, while a member
//! dies via a dm `error` table swap, while `kill -9` lands, and across
//! every degraded window. The ONLY operations that pause the IO workers are
//! the offline `add`/`remove` verbs (offline by design: the daemon must be
//! stopped to run them at all).
//!
//! Run (root + ublk_drv + device-mapper; timing-dependent, so `dm_` nightly):
//!
//! ```text
//! just conformance-faults            # the whole dm_ nightly set
//! just conformance dm_soak           # just this test
//! ```
//!
//! Knobs (environment):
//! - `FERRAID_SOAK_SECS` — wall-clock budget for the op walk (default 120).
//! - `FERRAID_SOAK_OPS`  — max ops to execute (default unlimited).
//! - `FERRAID_SOAK_SEED` — the walk seed (hex `0x...` or decimal); fresh
//!   entropy when unset. ALWAYS printed at start and in any failure dump.
//! - `FERRAID_SOAK_OPS_FILTER` — comma-separated op names to restrict the
//!   deck (debugging / falsifiability runs), e.g. `kill9,scrub`.
//!
//! # Reproducibility stance
//!
//! Like the rest of `ferraid-test` (see `workload.rs`), this
//! harness uses `SmallRng` and needs only RUN-LOCAL reproducibility: the
//! seed pins the op sequence, victims, and dwell times, but real kernel
//! scheduling, ublk timing, and dm up/down windows make exact replay
//! impossible (that is the deterministic sim fuzzer's job).
//! The diagnosis artifact for a failure is therefore the SEED plus the full
//! op/event TRACE, which is dumped verbatim on any failure.
//!
//! # Geometry
//!
//! One throwaway pool (`soakpool`) in a private scratch dir: 3 data members
//! (d0..d2, 128 MiB usable each) + 1 parity member (p0) whose backing sits
//! behind a device-mapper device that can be swapped `linear` <-> `error`
//! at runtime (the runtime-failure fault). A 4th data member (d3) is
//! toggled in and out by the offline add/remove op. Region size is 64 MiB
//! (2 intent regions per member), granule 64 KiB. The demo daemon (pool
//! "tank", /var/tmp/ferraid-demo) is never touched: everything here lives
//! in its own scratch dir on an explicit control socket.
//!
//! # Shadow model and oracles
//!
//! Guest IO is raw 64 KiB lane writes (one lane == one granule, so live
//! reads/writes of a lane are atomic under the array's stripe lock) at
//! granule-aligned, mutually disjoint offsets, via O_DIRECT so every
//! request genuinely traverses ublk -> daemon -> array (no page cache).
//! Every 512-byte sector of a payload is SELF-DESCRIBING: a magic header
//! naming (member, lane, sector, seq) plus a deterministic fill derived
//! from those values. That makes per-sector legality O(1) with no history:
//! a read-back sector must be baseline zeros (seq 0) or a bit-exact payload
//! this test wrote to exactly that sector, with
//!
//! ```text
//!   floor <= seq <= max_issued
//! ```
//!
//! Per lane the shadow tracks:
//! - `max_seq`: highest sequence number ever issued (legality upper bound);
//! - `floor`: highest seq known DURABLE — advanced only when an fsync of
//!   that vdev (issuing a real ublk FLUSH -> array flush) returns Ok after
//!   the write was acked, per the block-layer flush-watermark contract
//!   (writes acked before the flush was issued are covered; later ones are
//!   not) — the same committed-set semantics as the sim fuzzer's oracle,
//!   simplified to per-writer program order (each lane has one writer);
//! - `exact`: `Some(S)` when the live array content is provably exactly
//!   payload S (last write acked Ok, nothing since, no crash since — a
//!   completed write is fully applied in the live view; only a crash can
//!   tear, and a crash clears `exact`).
//!
//! A write may legitimately EIO while a member is failing or the daemon is
//! dying; an errored write leaves `exact = None` and never advances
//! `floor`, so errored lanes are EXCLUDED from must-read-back-exactly and
//! only checked for per-lane legality ("baseline or some payload this test
//! wrote there, within the floor/max bounds") — never a torn third value.
//!
//! Two check regimes, matching the block contract:
//! - **Live racing reads** (the roving reader, post-rebuild verifies with
//!   writers running): content is judged only when NO write was in flight
//!   during the read (`exact` known and lane version unchanged across it),
//!   and then it must match bit-exactly. A read overlapping an in-flight
//!   write is skipped: overlapping read/write content is undefined at any
//!   granularity (healthy-path guest reads are deliberately lockless).
//! - **Quiescent verifies** (workers parked, at every settle point):
//!   every lane is checked; lanes without exact knowledge are held to
//!   per-sector legality over `[floor, max]` — post-crash torn states are
//!   legal at 512-byte sector granularity, lost durable data
//!   or third values never are.
//!
//! The invariants:
//! 1. **Durability**: at every recovery point (post `kill -9` restart +
//!    recovery, post clean restart, post rebuild) every sector of every
//!    lane reads back `>= floor` — every lane flushed before the last
//!    watermark reads back, exactly if untouched since.
//! 2. **Write hole**: at every settle point, a full scrub must report
//!    `repaired_parity == 0` — INCLUDING the first scrub after a `kill -9`
//!    and INCLUDING scrubs run with live guest writes racing. The argument
//!    The invariant: a durable dirty bit precedes the first data/parity
//!    write into any region, so every stripe a crash could have torn lies
//!    in a durably-dirty region; recovery recomputes parity for every
//!    dirty region from data before serving IO; hence post-recovery parity
//!    is consistent EVERYWHERE and a scrub that still finds repairs after
//!    recovery completed is a write hole that survived recovery — a FAIL,
//!    never tolerated. Clean stops settle (flush all, then clear dirty
//!    bits), so post-clean-stop scrubs are likewise exactly 0. Concurrent
//!    guest writes preserve codeword consistency under the stripe lock and
//!    scrub inspects under that same lock (the sim's workload+scrub phase
//!    pins this), so live IO never excuses a repair.
//! 3. **Degraded exactness**: while a data member is failed, reads of its
//!    lanes are served by reconstruction and must equal the frozen shadow
//!    EXACTLY (for lanes with `exact` knowledge) even while writers hammer
//!    the surviving vdevs on shared parity stripes.
//! 4. **Post-rebuild**: after every rebuild/reattach completes, a full lane
//!    verification passes (racing-tolerant: lanes touched mid-verify fall
//!    back to legality bounds).
//!
//! # Falsifiability
//!
//! Proven before trusting green (see the soak report): a `ferraid` built
//! with `--features ferraid-core/canary-skip-intent` (the deliberate
//! write-hole bug the sim canary uses) makes a short
//! kill9-biased soak (`FERRAID_SOAK_OPS_FILTER=kill9`) trip invariant 2.
//!
//! # Scope
//!
//! Ops are atomic: each restores the all-healthy state before returning, so
//! the walk never exceeds the parity tolerance (P=1) and never targets an
//! already-failed member. Crash-mid-rebuild choreography is pinned by the
//! `array_kill9_mid_*` conformance tests and is out of scope here.
//!
//! # Hygiene
//!
//! Every resource is RAII-owned (daemon child kills + removes its socket on
//! drop, dm/loop guards tear down with retries, the scratch dir drops
//! last); IO workers exit via a shutdown guard on every path including
//! panics; every wait is bounded.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use ferraid_control::control::ipc;
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::layout::DEFAULT_GRANULE_SIZE;
use ferraid_proto::rpc::{RpcRequest, RpcResponse, StatusInfo};
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{
    RIG_REGION_SIZE, create_sized_file, data_backing_len, parity_backing_len,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

const POOL: &str = "soakpool";
/// Usable bytes per data member (128 MiB = 2 intent regions at 64 MiB).
const DATA_USABLE: u64 = 128 << 20;
/// One lane = one 64 KiB granule, so live lane IO is atomic under the
/// array's stripe lock (a racing read sees a whole old or new payload).
const LANE_LEN: usize = DEFAULT_GRANULE_SIZE as usize;
/// Lanes sit 1 MiB apart: disjoint, granule-aligned, spread over the disk.
const LANE_STRIDE: u64 = DEFAULT_GRANULE_SIZE * 16;
/// Lanes per data vdev (96 x 1 MiB stride spans 96 of the 128 MiB).
const LANES_PER_VDEV: u32 = 96;
const SECTOR: usize = 512;
const MAGIC: [u8; 8] = *b"FERSOAK1";
/// IO worker threads: 2 writers (disjoint lane ownership by parity of the
/// lane index) + 1 roving verifying reader.
const NWRITERS: usize = 2;
const NWORKERS: u64 = (NWRITERS as u64) + 1;

fn lane_off(lane: u32) -> u64 {
    lane as u64 * LANE_STRIDE
}

// ---------------------------------------------------------------------------
// Self-describing payloads
// ---------------------------------------------------------------------------

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Render the expected bytes of sector `sector` of lane `lane` on payload
/// member `pid` at sequence `seq` into `out` (`seq == 0` is the baseline:
/// all zeros — a freshly-added disk reads back zeros).
fn expected_sector(pid: u32, lane: u32, sector: u32, seq: u64, out: &mut [u8]) {
    debug_assert_eq!(out.len(), SECTOR);
    if seq == 0 {
        out.fill(0);
        return;
    }
    out[0..8].copy_from_slice(&MAGIC);
    out[8..16].copy_from_slice(&seq.to_le_bytes());
    out[16..20].copy_from_slice(&pid.to_le_bytes());
    out[20..24].copy_from_slice(&lane.to_le_bytes());
    out[24..28].copy_from_slice(&sector.to_le_bytes());
    out[28..32].copy_from_slice(&[0u8; 4]);
    let mut x = seq
        ^ ((pid as u64) << 32)
        ^ ((lane as u64) << 40)
        ^ ((sector as u64) << 52)
        ^ 0xFEE1_D00D_5EED_CAFE;
    for chunk in out[32..].chunks_mut(8) {
        let v = splitmix64(&mut x).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
}

/// Render a whole lane payload for sequence `seq`.
fn build_lane(buf: &mut [u8], pid: u32, lane: u32, seq: u64) {
    for (s, sec) in buf.chunks_mut(SECTOR).enumerate() {
        expected_sector(pid, lane, s as u32, seq, sec);
    }
}

/// The per-lane legality oracle: every 512-byte sector of `buf` must be a
/// bit-exact payload sector of THIS (member, lane, sector) with a sequence
/// in `[lo, hi]` (seq 0 = baseline zeros). `lo == hi == S` is the
/// exact-read-back check. Anything else is a torn third value: FAIL.
fn check_lane(buf: &[u8], pid: u32, lane: u32, lo: u64, hi: u64) -> Result<(), String> {
    let mut scratch = [0u8; SECTOR];
    for (s, sec) in buf.chunks(SECTOR).enumerate() {
        if sec.iter().all(|&b| b == 0) {
            if lo == 0 {
                continue;
            }
            return Err(format!(
                "sector {s}: baseline zeros below the durability floor (floor {lo})"
            ));
        }
        if sec[0..8] != MAGIC {
            return Err(format!(
                "sector {s}: garbage (no payload header); first bytes {:02x?}",
                &sec[..24.min(sec.len())]
            ));
        }
        let seq = u64::from_le_bytes(sec[8..16].try_into().unwrap());
        let got_pid = u32::from_le_bytes(sec[16..20].try_into().unwrap());
        let got_lane = u32::from_le_bytes(sec[20..24].try_into().unwrap());
        let got_sec = u32::from_le_bytes(sec[24..28].try_into().unwrap());
        if got_pid != pid || got_lane != lane || got_sec != s as u32 {
            return Err(format!(
                "sector {s}: payload header names (member {got_pid}, lane {got_lane}, \
                 sector {got_sec}) — misdirected bytes (expected member {pid}, lane {lane})"
            ));
        }
        if !(lo..=hi).contains(&seq) {
            return Err(format!(
                "sector {s}: seq {seq} outside the legal window [{lo}, {hi}] \
                 (below floor = lost durable data; above max = impossible)"
            ));
        }
        expected_sector(pid, lane, s as u32, seq, &mut scratch);
        if sec != &scratch[..] {
            return Err(format!(
                "sector {s}: header says seq {seq} but the fill diverges (torn sector)"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shadow model
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct LaneState {
    /// Highest sequence ever issued to this lane (legality upper bound).
    max_seq: u64,
    /// Highest sequence known durable (flush-watermark contract).
    floor: u64,
    /// `Some(S)`: live content is provably exactly payload S.
    exact: Option<u64>,
    /// Bumped on every mutation; readers use it to detect races.
    version: u64,
}

impl LaneState {
    fn fresh() -> Self {
        // A fresh (zeroed) disk is exactly baseline.
        Self {
            max_seq: 0,
            floor: 0,
            exact: Some(0),
            version: 0,
        }
    }
}

struct DataMember {
    /// Config member name ("d0".."d3").
    name: String,
    /// Payload member id embedded in sector headers (stable per name).
    pid: u32,
    /// Current backing device path (moves to the spare after a replace).
    backing: PathBuf,
    /// Current /dev/ublkbN path (re-derived after every daemon start).
    vdev: PathBuf,
    /// Writers skip this member when false (quiesced around admin fails).
    write_enabled: bool,
    lanes: Vec<LaneState>,
}

impl DataMember {
    fn new(name: &str, pid: u32, backing: PathBuf) -> Self {
        Self {
            name: name.to_string(),
            pid,
            backing,
            vdev: PathBuf::new(),
            write_enabled: true,
            lanes: (0..LANES_PER_VDEV).map(|_| LaneState::fresh()).collect(),
        }
    }
}

struct Model {
    members: Vec<DataMember>,
    /// Bumped on every daemon restart / topology change; workers key their
    /// cached fds on it so they reopen on the new device nodes.
    generation: u64,
    daemon_up: bool,
}

#[derive(Default)]
struct Stats {
    writes_ok: AtomicU64,
    writes_err: AtomicU64,
    fsyncs_ok: AtomicU64,
    fsyncs_err: AtomicU64,
    reads_ok: AtomicU64,
    reads_err: AtomicU64,
    exact_checks: AtomicU64,
    range_checks: AtomicU64,
    /// Reads that overlapped an in-flight write and were skipped (their
    /// content is undefined by the block contract).
    raced_skips: AtomicU64,
    degraded_exact_reads: AtomicU64,
    lanes_verified: AtomicU64,
}

struct Shared {
    model: Mutex<Model>,
    trace: Mutex<Vec<String>>,
    /// First worker-detected invariant violation (readers stop on it; the
    /// driver folds it into the failing result at the next op boundary).
    failure: Mutex<Option<String>>,
    shutdown: AtomicBool,
    pause: AtomicBool,
    parked: AtomicU64,
    alive_workers: AtomicU64,
    stats: Stats,
    t0: Instant,
}

impl Shared {
    fn tr(&self, msg: String) {
        let line = format!("[+{:7.1}s] {msg}", self.t0.elapsed().as_secs_f64());
        log::info!("{line}");
        self.trace.lock().unwrap().push(line);
    }

    fn fail_worker(&self, msg: String) {
        self.tr(format!("WORKER FAILURE: {msg}"));
        let mut slot = self.failure.lock().unwrap();
        if slot.is_none() {
            *slot = Some(msg);
        }
    }

    fn check_failure(&self) -> Result<(), String> {
        match self.failure.lock().unwrap().as_ref() {
            Some(f) => Err(format!("worker-detected failure: {f}")),
            None => Ok(()),
        }
    }

    fn stats_line(&self) -> String {
        let s = &self.stats;
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "writes ok/err {}/{}; fsyncs ok/err {}/{}; reads ok/err {}/{}; \
             checks exact/range/raced-skip {}/{}/{}; degraded exact reads {}; \
             lanes verified {}",
            g(&s.writes_ok),
            g(&s.writes_err),
            g(&s.fsyncs_ok),
            g(&s.fsyncs_err),
            g(&s.reads_ok),
            g(&s.reads_err),
            g(&s.exact_checks),
            g(&s.range_checks),
            g(&s.raced_skips),
            g(&s.degraded_exact_reads),
            g(&s.lanes_verified),
        )
    }
}

/// Tracks a live worker thread so [`ShutdownGuard`] can wait briefly for
/// workers to drop their `/dev/ublkb*` fds before `DaemonChild::drop` runs.
struct WorkerAliveGuard<'a>(&'a AtomicU64);

impl<'a> WorkerAliveGuard<'a> {
    fn new(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for WorkerAliveGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Dropped at the end of the `thread::scope` closure on EVERY path
/// (including panics), stopping workers and giving them a chance to close
/// `/dev/ublkb*` fds BEFORE `Driver`/`DaemonChild::drop` tears down the daemon.
struct ShutdownGuard<'a>(&'a Shared);

impl Drop for ShutdownGuard<'_> {
    fn drop(&mut self) {
        match self.0.model.lock() {
            Ok(mut m) => m.daemon_up = false,
            Err(poisoned) => poisoned.into_inner().daemon_up = false,
        }
        self.0.shutdown.store(true, Ordering::SeqCst);
        self.0.pause.store(false, Ordering::SeqCst);
        // Bounded wait so live workers exit and close `/dev/ublkb*` fds before
        // `DaemonChild::drop` runs `cleanup_quiesced_in_run_dir`, without ever
        // deadlocking if a worker is already blocked on a dead daemon.
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.0.alive_workers.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

// ---------------------------------------------------------------------------
// Raw O_DIRECT lane IO
// ---------------------------------------------------------------------------

fn open_direct(path: &Path, write: bool) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new();
    if write {
        o.write(true);
    } else {
        o.read(true);
    }
    o.custom_flags(libc::O_DIRECT);
    o.open(path)
}

fn write_full_at(f: &File, buf: &[u8], mut off: u64) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        let n = f.write_at(&buf[done..], off)?;
        if n == 0 {
            return Err(std::io::Error::other("zero-length write"));
        }
        done += n;
        off += n as u64;
    }
    Ok(())
}

fn read_full_at(f: &File, buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], off)?;
        if n == 0 {
            return Err(std::io::Error::other("unexpected EOF"));
        }
        done += n;
        off += n as u64;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Workers
// ---------------------------------------------------------------------------

/// Cooperative park: called whenever `pause` is set; returns when resumed
/// (or shut down). The parked counter is what the driver's `pause()` waits
/// on.
fn park(sh: &Shared) {
    sh.parked.fetch_add(1, Ordering::SeqCst);
    while sh.pause.load(Ordering::SeqCst) && !sh.shutdown.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(10));
    }
    sh.parked.fetch_sub(1, Ordering::SeqCst);
}

/// Snapshot of one lane's shadow + addressing, taken under the model lock.
struct LaneSnap {
    name: String,
    pid: u32,
    vdev: PathBuf,
    generation: u64,
    lane: u32,
    floor: u64,
    exact: Option<u64>,
    version: u64,
}

fn snap_lane(m: &Model, mi: usize, lane: u32) -> LaneSnap {
    let mem = &m.members[mi];
    let l = &mem.lanes[lane as usize];
    LaneSnap {
        name: mem.name.clone(),
        pid: mem.pid,
        vdev: mem.vdev.clone(),
        generation: m.generation,
        lane,
        floor: l.floor,
        exact: l.exact,
        version: l.version,
    }
}

/// fsync one member's vdev fd and advance the durability floors of this
/// writer's own lanes. The snapshot of `exact` values is taken BEFORE the
/// fsync is issued: with a single writer per lane, every snapshotted ack
/// happened before the flush was issued, which is exactly the set the
/// block-layer flush contract covers. A failed fsync advances nothing.
fn fsync_member(sh: &Shared, name: &str, fd: &File, widx: usize) {
    let pre: Vec<(usize, u64)> = {
        let m = sh.model.lock().unwrap();
        match m.members.iter().find(|mm| mm.name == name) {
            Some(mem) => mem
                .lanes
                .iter()
                .enumerate()
                .filter(|(i, _)| i % NWRITERS == widx)
                .filter_map(|(i, l)| l.exact.map(|s| (i, s)))
                .collect(),
            None => return,
        }
    };
    match fd.sync_all() {
        Ok(()) => {
            sh.stats.fsyncs_ok.fetch_add(1, Ordering::Relaxed);
            let mut m = sh.model.lock().unwrap();
            if let Some(mem) = m.members.iter_mut().find(|mm| mm.name == name) {
                for (i, s) in pre {
                    let l = &mut mem.lanes[i];
                    l.floor = l.floor.max(s);
                }
            }
        }
        Err(_) => {
            sh.stats.fsyncs_err.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A writer thread: hammers its half of the lanes (lane index parity ==
/// `widx`) across every write-enabled data vdev with O_DIRECT payload
/// writes, fsyncing periodically to advance durability floors. Errors are
/// counted and tolerated (they are EXPECTED during fault windows and daemon
/// kills); correctness is judged by the read-back oracles.
fn writer_thread(sh: &Shared, widx: usize, seed: u64) {
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xA11C_E000_0000_0000 ^ (widx as u64 + 1));
    let mut buf = AlignedBuf::new(LANE_LEN);
    // member name -> (generation, fd)
    let mut fds: BTreeMap<String, (u64, File)> = BTreeMap::new();
    let mut since_sync = 0u32;
    let mut err_traced = 0u32;

    loop {
        if sh.shutdown.load(Ordering::SeqCst) {
            return;
        }
        if sh.pause.load(Ordering::SeqCst) {
            // Final fsync before parking so the driver's settle points see
            // maximally-advanced floors (only while the daemon is live — after
            // `op_kill9` sets `daemon_up = false`, skip fsync and drop the
            // `/dev/ublkb*` fds immediately).
            let daemon_up = sh.model.lock().unwrap().daemon_up;
            if daemon_up {
                for (name, (_, fd)) in fds.iter() {
                    fsync_member(sh, name, fd, widx);
                }
            }
            fds.clear();
            since_sync = 0;
            park(sh);
            continue;
        }

        // Pick a write-enabled member + one of this writer's lanes.
        let target = {
            let m = sh.model.lock().unwrap();
            if !m.daemon_up {
                None
            } else {
                let eligible: Vec<usize> = m
                    .members
                    .iter()
                    .enumerate()
                    .filter(|(_, mm)| mm.write_enabled && !mm.vdev.as_os_str().is_empty())
                    .map(|(i, _)| i)
                    .collect();
                if eligible.is_empty() {
                    None
                } else {
                    let mi = eligible[rng.random_range(0..eligible.len())];
                    let lane = {
                        let k = rng.random_range(0..(LANES_PER_VDEV as usize / NWRITERS));
                        (k * NWRITERS + widx) as u32
                    };
                    Some(snap_lane(&m, mi, lane))
                }
            }
        };
        let Some(t) = target else {
            std::thread::sleep(Duration::from_millis(25));
            continue;
        };

        // Issue: bump max/version, clear exact, then perform the write.
        let (seq, ver) = {
            let mut m = sh.model.lock().unwrap();
            let Some(mem) = m.members.iter_mut().find(|mm| mm.name == t.name) else {
                continue;
            };
            if !mem.write_enabled {
                continue;
            }
            let l = &mut mem.lanes[t.lane as usize];
            l.max_seq += 1;
            l.version += 1;
            l.exact = None;
            (l.max_seq, l.version)
        };
        build_lane(buf.as_mut_slice(), t.pid, t.lane, seq);

        // (Re)open the fd for this member at the current generation.
        let need_open = match fds.get(&t.name) {
            Some((g, _)) => *g != t.generation,
            None => true,
        };
        if need_open {
            match open_direct(&t.vdev, true) {
                Ok(f) => {
                    fds.insert(t.name.clone(), (t.generation, f));
                }
                Err(e) => {
                    sh.stats.writes_err.fetch_add(1, Ordering::Relaxed);
                    if err_traced < 5 {
                        err_traced += 1;
                        sh.tr(format!(
                            "writer{widx}: open {} failed (tolerated): {e}",
                            t.vdev.display()
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(25));
                    continue;
                }
            }
        }
        let fd_ok = {
            let (_, fd) = fds.get(&t.name).unwrap();
            write_full_at(fd, buf.as_slice(), lane_off(t.lane)).is_ok()
        };
        if fd_ok {
            sh.stats.writes_ok.fetch_add(1, Ordering::Relaxed);
            // Record the ack — unless the driver invalidated the lane (or
            // the world changed) while the write was in flight.
            let mut m = sh.model.lock().unwrap();
            if m.generation == t.generation
                && let Some(mem) = m.members.iter_mut().find(|mm| mm.name == t.name)
            {
                let l = &mut mem.lanes[t.lane as usize];
                if l.version == ver {
                    l.exact = Some(seq);
                }
            }
        } else {
            sh.stats.writes_err.fetch_add(1, Ordering::Relaxed);
            fds.remove(&t.name);
            if err_traced < 5 {
                err_traced += 1;
                sh.tr(format!(
                    "writer{widx}: write {} lane {} seq {seq} errored (tolerated)",
                    t.name, t.lane
                ));
            }
            if !sh.pause.load(Ordering::SeqCst) && !sh.shutdown.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(25));
            }
            continue;
        }

        since_sync += 1;
        if since_sync >= 12
            && !sh.pause.load(Ordering::SeqCst)
            && !sh.shutdown.load(Ordering::SeqCst)
        {
            since_sync = 0;
            for (name, (_, fd)) in fds.iter() {
                fsync_member(sh, name, fd, widx);
            }
        }
    }
}

/// The roving verifying reader: continuously reads random lanes through the
/// vdevs (O_DIRECT — every read genuinely exercises the array, including
/// reconstruction when a member is failed/rebuilding) and judges them with
/// the lane oracle. Read errors are tolerated (fault windows); WRONG BYTES
/// never are.
fn reader_thread(sh: &Shared, seed: u64) {
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x4EAD_E45E_ED00_0001);
    let mut buf = AlignedBuf::new(LANE_LEN);
    let mut fds: BTreeMap<String, (u64, File)> = BTreeMap::new();

    loop {
        if sh.shutdown.load(Ordering::SeqCst) {
            return;
        }
        if sh.pause.load(Ordering::SeqCst) {
            fds.clear();
            park(sh);
            continue;
        }

        let snap = {
            let m = sh.model.lock().unwrap();
            if !m.daemon_up || m.members.is_empty() {
                None
            } else {
                let mi = rng.random_range(0..m.members.len());
                if m.members[mi].vdev.as_os_str().is_empty() {
                    None
                } else {
                    Some(snap_lane(&m, mi, rng.random_range(0..LANES_PER_VDEV)))
                }
            }
        };
        let Some(t) = snap else {
            std::thread::sleep(Duration::from_millis(25));
            continue;
        };

        let need_open = match fds.get(&t.name) {
            Some((g, _)) => *g != t.generation,
            None => true,
        };
        if need_open {
            match open_direct(&t.vdev, false) {
                Ok(f) => {
                    fds.insert(t.name.clone(), (t.generation, f));
                }
                Err(_) => {
                    sh.stats.reads_err.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_millis(25));
                    continue;
                }
            }
        }
        let read_ok = {
            let (_, fd) = fds.get(&t.name).unwrap();
            read_full_at(fd, buf.as_mut_slice(), lane_off(t.lane)).is_ok()
        };
        if !read_ok {
            sh.stats.reads_err.fetch_add(1, Ordering::Relaxed);
            fds.remove(&t.name);
            if !sh.pause.load(Ordering::SeqCst) && !sh.shutdown.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(25));
            }
            continue;
        }
        sh.stats.reads_ok.fetch_add(1, Ordering::Relaxed);

        // Re-snapshot. Content is judged ONLY when no write was in flight
        // at any point during the read: `exact` was Some at the first
        // snapshot (the last write had completed) and the version did not
        // change during the read (no new write was issued). A read that
        // overlaps an in-flight write may legally observe mixed bytes at
        // ANY granularity — healthy-path guest reads are deliberately
        // lockless and the block contract makes overlapping
        // read/write content undefined — so those reads are counted and
        // skipped. Quiescent per-sector legality is enforced by the paused
        // full verifications at every settle point instead.
        let post = {
            let m = sh.model.lock().unwrap();
            m.members
                .iter()
                .find(|mm| mm.name == t.name)
                .map(|mem| mem.lanes[t.lane as usize].version)
        };
        let Some(ver2) = post else {
            continue; // member removed mid-read (offline remove)
        };
        let (lo, hi) = match t.exact {
            Some(s) if ver2 == t.version => {
                sh.stats.exact_checks.fetch_add(1, Ordering::Relaxed);
                (s, s)
            }
            _ => {
                sh.stats.raced_skips.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
        };
        if let Err(e) = check_lane(buf.as_slice(), t.pid, t.lane, lo, hi) {
            sh.fail_worker(format!(
                "read-back oracle violated on {} ({}) lane {} (window [{lo}, {hi}]): {e}",
                t.name,
                t.vdev.display(),
                t.lane
            ));
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

// ---------------------------------------------------------------------------
// RPC / wait helpers (Result-flavored so the driver can dump the trace)
// ---------------------------------------------------------------------------

fn rpc(sock: &Path, req: &RpcRequest) -> Result<RpcResponse, String> {
    ipc::request(sock, req).map_err(|e| format!("{req:?} rpc failed: {e:#}"))
}

fn rpc_plan_exec_ok(sock: &Path, action: ferraid_proto::rpc::PlanAction) -> Result<(), String> {
    match ipc::plan_and_execute(
        sock,
        action.clone(),
        ferraid_proto::rpc::ConfirmFlags::default(),
    )
    .map_err(|e| format!("{action:?} plan+exec failed: {e:#}"))?
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => Ok(()),
        RpcResponse::Error { message, .. } => Err(format!("{action:?} rejected: {message}")),
        RpcResponse::Conflict(reason) => Err(format!("{action:?} conflict: {reason:?}")),
        other => Err(format!("unexpected reply to {action:?}: {other:?}")),
    }
}

fn rpc_stop_clean(sock: &Path) -> Result<(), String> {
    let mut cursor = match rpc(
        sock,
        &RpcRequest::Events {
            since_seq: None,
            limit: Some(0),
            wait_ms: None,
        },
    ) {
        Ok(RpcResponse::Events { latest_seq, .. }) => Some(latest_seq),
        _ => None,
    };

    match rpc(
        sock,
        &RpcRequest::Stop {
            force: false,
            timeout_ms: 60_000,
        },
    )? {
        RpcResponse::Accepted { .. } | RpcResponse::Ok => {}
        other => return Err(format!("stop must be accepted, got {other:?}")),
    }

    let client = ipc::IpcClient::new(sock);
    let deadline = Instant::now() + Duration::from_secs(65);
    loop {
        if Instant::now() >= deadline {
            return Err("timed out waiting for StopPhaseKind::Complete".to_string());
        }
        match client.events(cursor, None, Some(250)) {
            Ok(reply) => {
                for ev in &reply.events {
                    match &ev.kind {
                        ferraid_proto::status::EventKind::StopPhase {
                            phase: ferraid_proto::status::StopPhaseKind::Complete,
                            ..
                        } => return Ok(()),
                        ferraid_proto::status::EventKind::StopFailed { error } => {
                            return Err(format!("stop failed: {error}"));
                        }
                        _ => {}
                    }
                }
                let max_seq = reply.events.last().map_or(0, |e| e.seq);
                cursor = Some(cursor.unwrap_or(0).max(reply.latest_seq).max(max_seq));
            }
            Err(e)
                if e.chain().any(|c| {
                    c.downcast_ref::<std::io::Error>().is_some_and(|ioe| {
                        matches!(
                            ioe.kind(),
                            std::io::ErrorKind::ConnectionRefused
                                | std::io::ErrorKind::NotFound
                                | std::io::ErrorKind::BrokenPipe
                                | std::io::ErrorKind::UnexpectedEof
                                | std::io::ErrorKind::ConnectionReset
                        )
                    })
                }) =>
            {
                return Ok(());
            }
            Err(e) => return Err(format!("events poll during stop failed: {e:#}")),
        }
    }
}

fn rpc_status(sock: &Path) -> Result<StatusInfo, String> {
    match rpc(sock, &RpcRequest::Status)? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Error { message, .. } => Err(format!("status error: {message}")),
        other => Err(format!("unexpected status reply: {other:?}")),
    }
}

fn wait_for_ping(sock: &Path, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => return Ok(()),
            Ok(other) => return Err(format!("unexpected ping reply: {other:?}")),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(format!("daemon never answered ping: {e:#}"));
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

/// Poll `Status` until `pred` holds (bounded). Status errors fail fast.
fn wait_status(
    sock: &Path,
    what: &str,
    timeout: Duration,
    pred: impl Fn(&StatusInfo) -> bool,
) -> Result<StatusInfo, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let info = rpc_status(sock)?;
        if pred(&info) {
            return Ok(info);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for {what} (state {:?}, ops {:?})",
                info.status.state, info.status.ops
            ));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn member_health(info: &StatusInfo, label: &str) -> Option<ferraid_core::array::DiskHealth> {
    info.status
        .members
        .iter()
        .find(|m| m.label() == label)
        .map(|m| m.health)
}

// ---------------------------------------------------------------------------
// Child daemon (kill-safe; socket unlinked on drop) — the pool_cli variant
// ---------------------------------------------------------------------------

struct DaemonChild {
    child: Child,
    online_line: String,
    vdev_paths: Vec<String>,
    run_dir: PathBuf,
    socket_path: PathBuf,
}

fn cleanup_quiesced_in_run_dir(run_dir: &Path) {
    if let Ok(entries) = ferraid_datapath::disk::pool_lock::scan_runtime_pools(run_dir) {
        for (dir, _) in entries {
            let upath = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
            if let Ok(Some(table)) = ferraid_datapath::disk::pool_lock::read_ublk_table(&upath) {
                let _ = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(&table);
                let _ = ferraid_datapath::disk::pool_lock::remove_ublk_table(&upath);
            }
        }
    }
}

impl DaemonChild {
    fn spawn(
        binary: &Path,
        devices: &[PathBuf],
        run_dir: &Path,
        var_dir: &Path,
        num_vdevs: usize,
    ) -> Result<Self, String> {
        let host_config_dir = var_dir.join("pools");
        let mut cmd = Command::new(binary);
        cmd.arg("up")
            .arg(POOL)
            .arg("--foreground")
            .arg("--run-dir")
            .arg(run_dir)
            .arg("--host-config-dir")
            .arg(&host_config_dir);
        for d in devices {
            cmd.arg("--device").arg(d);
        }
        let mut child = cmd
            .env("FERRAID_VAR_DIR", var_dir)
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn ferraid up --foreground: {e}"))?;

        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    log::info!("[daemon stderr] {line}");
                }
            });
        }
        let stdout = match child.stdout.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("child stdout missing".into());
            }
        };
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                log::info!("[daemon stdout] {line}");
                let _ = tx.send(line);
            }
        });

        let mut me = Self {
            child,
            online_line: String::new(),
            vdev_paths: Vec::with_capacity(num_vdevs),
            run_dir: run_dir.to_path_buf(),
            socket_path: PathBuf::new(),
        };
        let deadline = Instant::now() + Duration::from_secs(300);
        while me.vdev_paths.len() < num_vdevs
            || me.online_line.is_empty()
            || me.socket_path.as_os_str().is_empty()
        {
            let remaining = match deadline.checked_duration_since(Instant::now()) {
                Some(r) => r,
                None => {
                    return Err(format!(
                        "daemon did not report {num_vdevs} vdevs + online line + socket in time (got {})",
                        me.vdev_paths.len()
                    ));
                }
            };
            match rx.recv_timeout(remaining) {
                Ok(line) => {
                    if line.contains("' online (") {
                        me.online_line = line;
                    } else if let Some(p) = line.strip_prefix("control socket: ") {
                        me.socket_path = PathBuf::from(p.trim());
                    } else if let Some(idx) = line.find("/dev/ublkb") {
                        let rest = &line[idx..];
                        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                        me.vdev_paths.push(rest[..end].to_string());
                    }
                }
                Err(_) => {
                    return Err(format!(
                        "daemon stdout closed before reporting {num_vdevs} vdevs (got {})",
                        me.vdev_paths.len()
                    ));
                }
            }
        }
        Ok(me)
    }

    /// SIGKILL and reap — the mid-IO crash primitive.
    fn kill9(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }

    fn wait_exit(mut self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return Ok(()),
                Ok(None) => {}
                Err(e) => return Err(format!("try_wait daemon: {e}")),
            }
            if Instant::now() >= deadline {
                return Err("daemon did not exit after stop".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn dev_id_from_path(path: &Path) -> Option<i32> {
    path.to_str()?.strip_prefix("/dev/ublkb")?.parse().ok()
}

/// Best-effort wait for killed vdev nodes to vanish (kernel auto-delete; no
/// USER_RECOVERY). Lingering nodes are logged, not fatal.
fn wait_devices_gone(dev_ids: &[i32], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let lingering: Vec<i32> = dev_ids
            .iter()
            .copied()
            .filter(|id| Path::new(&format!("/dev/ublkb{id}")).exists())
            .collect();
        if lingering.is_empty() {
            return;
        }
        if Instant::now() >= deadline {
            log::warn!("ublk devices still present after daemon exit: {lingering:?}");
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

// ---------------------------------------------------------------------------
// dm / loop plumbing (RAII; same shape as dm_faults_conformance)
// ---------------------------------------------------------------------------

fn run_stdout(cmd: &mut Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("spawn {cmd:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{cmd:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    fn attach(backing: &Path) -> Result<Self, String> {
        let path = run_stdout(
            Command::new("losetup")
                .arg("--find")
                .arg("--show")
                .arg(backing),
        )?;
        if path.is_empty() {
            return Err("losetup returned no device".into());
        }
        Ok(Self {
            path: PathBuf::from(path),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for LoopDev {
    fn drop(&mut self) {
        for _ in 0..15 {
            let ok = Command::new("losetup")
                .arg("-d")
                .arg(&self.path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to detach loop device {}", self.path.display());
    }
}

struct DmDevice {
    name: String,
}

impl DmDevice {
    fn create(name: &str, table: &str) -> Result<Self, String> {
        let out = Command::new("dmsetup")
            .arg("create")
            .arg(name)
            .arg("--table")
            .arg(table)
            .output()
            .map_err(|e| format!("spawn dmsetup create: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "dmsetup create {name} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let dev = Self {
            name: name.to_string(),
        };
        let node = dev.path();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !node.exists() {
            if Instant::now() >= deadline {
                return Err(format!("dm node {} did not appear", node.display()));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(dev)
    }

    fn path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/mapper/{}", self.name))
    }

    /// Replace the live table (suspend -> reload -> resume). Works while the
    /// daemon holds the device open — that is the whole point: the member
    /// dies (or heals) under live IO.
    ///
    /// Retried: `dmsetup suspend`'s flush can consume a ONE-SHOT stale
    /// writeback error latched on the bdev mapping during a previous
    /// error-table window ("lost async page write" sets AS_EIO, and the
    /// first flusher to sample it eats an EIO once). A failed attempt is
    /// unfrozen with a best-effort `resume` before retrying.
    fn reload(&self, table: &str) -> Result<(), String> {
        let mut last = String::new();
        for attempt in 0..5 {
            if attempt > 0 {
                let _ = Command::new("dmsetup")
                    .args(["resume", self.name.as_str()])
                    .status();
                std::thread::sleep(Duration::from_millis(300));
            }
            match self.reload_once(table) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    log::warn!("dm reload attempt {} failed: {e}", attempt + 1);
                    last = e;
                }
            }
        }
        Err(format!("dm reload failed after retries: {last}"))
    }

    fn reload_once(&self, table: &str) -> Result<(), String> {
        for args in [
            vec!["suspend", self.name.as_str()],
            vec!["reload", self.name.as_str(), "--table", table],
            vec!["resume", self.name.as_str()],
        ] {
            let out = Command::new("dmsetup")
                .args(&args)
                .output()
                .map_err(|e| format!("spawn dmsetup {args:?}: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "dmsetup {args:?} failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        Ok(())
    }
}

impl Drop for DmDevice {
    fn drop(&mut self) {
        for _ in 0..20 {
            let ok = Command::new("dmsetup")
                .arg("remove")
                .arg("--retry")
                .arg(&self.name)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to remove dm device {}", self.name);
    }
}

fn unique_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}-{}-{nanos}", std::process::id())
}

/// Run the `ferraid` CLI binary (offline verbs), returning combined output;
/// `Err` carries the output on a non-zero exit.
fn cli(binary: &Path, var_dir: &Path, args: &[&std::ffi::OsStr]) -> Result<String, String> {
    let host_config_dir = var_dir.join("pools");
    let out = Command::new(binary)
        .arg("--host-config-dir")
        .arg(&host_config_dir)
        .args(args)
        .env("FERRAID_VAR_DIR", var_dir)
        .env("RUST_LOG", "info")
        .output()
        .map_err(|e| format!("run ferraid {args:?}: {e}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if out.status.success() {
        Ok(text)
    } else {
        Err(format!("ferraid {args:?} failed ({}):\n{text}", out.status))
    }
}

fn os(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}

/// Locate the built `ferraid` binary (same strategy as array_conformance):
/// prefer `FERRAID_BIN` or the sibling of the test executable, else build into
/// an isolated target dir.
fn ferraid_binary() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("FERRAID_BIN")
        && !p.is_empty()
    {
        let path = PathBuf::from(p);
        if !path.is_file() {
            return Err(format!(
                "FERRAID_BIN points to missing binary: {}",
                path.display()
            ));
        }
        return Ok(path);
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraid"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }
    if let Some(parent) = exe.parent() {
        for anc in parent.ancestors() {
            if anc.file_name().and_then(|n| n.to_str()) == Some("build") {
                if let Some(target_bin) = anc.parent().map(|d| d.join("ferraid"))
                    && target_bin.exists()
                {
                    return Ok(target_bin);
                }
                break;
            }
        }
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::env::temp_dir().join("ferraid_test_ferraid_target");
    log::info!(
        "ferraid binary not prebuilt; building into {}",
        out.display()
    );
    let status = Command::new(&cargo)
        .args(["build", "-p", "ferraid-cli", "--bin", "ferraid"])
        .env("CARGO_TARGET_DIR", &out)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .map_err(|e| format!("run cargo build -p ferraid-cli --bin ferraid: {e}"))?;
    if !status.success() {
        return Err("cargo build -p ferraid-cli --bin ferraid failed".into());
    }
    let bin = out.join("debug").join("ferraid");
    if !bin.exists() {
        return Err(format!("ferraid missing after build: {}", bin.display()));
    }
    Ok(bin)
}

// ---------------------------------------------------------------------------
// The driver (op deck + settle-point verification)
// ---------------------------------------------------------------------------

struct Driver<'a> {
    sh: &'a Shared,
    rng: SmallRng,
    binary: PathBuf,
    run_dir: PathBuf,
    var_dir: PathBuf,
    socket: PathBuf,
    scratch: PathBuf,
    parity_dev: PathBuf,
    dm: &'a DmDevice,
    linear_table: String,
    error_table: String,
    daemon: Option<DaemonChild>,
    spare_counter: u32,
    d3_counter: u32,
    op_counts: BTreeMap<&'static str, u64>,
}

impl Driver<'_> {
    fn tr(&self, msg: String) {
        self.sh.tr(msg);
    }

    /// Current `--device` list: data member backings in member order + p0.
    fn device_list(&self) -> Vec<PathBuf> {
        let m = self.sh.model.lock().unwrap();
        let mut v: Vec<PathBuf> = m.members.iter().map(|mm| mm.backing.clone()).collect();
        v.push(self.parity_dev.clone());
        v
    }

    fn data_member_count(&self) -> usize {
        self.sh.model.lock().unwrap().members.len()
    }

    /// Spawn the daemon on the current device list, wait for ping, and
    /// re-derive every member's vdev path from the daemon's stdout.
    fn start_daemon(&mut self) -> Result<String, String> {
        let devices = self.device_list();
        let n = self.data_member_count();
        let d = DaemonChild::spawn(&self.binary, &devices, &self.run_dir, &self.var_dir, n)?;
        let online = d.online_line.clone();
        self.socket = d.socket_path.clone();
        wait_for_ping(&self.socket, Duration::from_secs(60))?;
        {
            let mut m = self.sh.model.lock().unwrap();
            if d.vdev_paths.len() != m.members.len() {
                return Err(format!(
                    "daemon reported {} vdevs for {} data members",
                    d.vdev_paths.len(),
                    m.members.len()
                ));
            }
            for (mem, p) in m.members.iter_mut().zip(&d.vdev_paths) {
                mem.vdev = PathBuf::from(p);
            }
            m.generation += 1;
            m.daemon_up = true;
        }
        self.daemon = Some(d);
        self.tr(format!("daemon online: {online}"));
        Ok(online)
    }

    /// Park all IO workers (their park path fsyncs first, advancing floors).
    fn pause_workers(&self) -> Result<(), String> {
        self.sh.pause.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(120);
        while self.sh.parked.load(Ordering::SeqCst) < NWORKERS {
            if self.sh.shutdown.load(Ordering::SeqCst) {
                return Err("shutdown while pausing workers".into());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "IO workers did not park in time ({}/{NWORKERS})",
                    self.sh.parked.load(Ordering::SeqCst)
                ));
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        Ok(())
    }

    fn resume_workers(&self) {
        self.sh.pause.store(false, Ordering::SeqCst);
    }

    /// Bounded wait for the fully-settled healthy state (no in-flight ops).
    fn wait_healthy(&self, timeout: Duration) -> Result<(), String> {
        wait_status(&self.socket, "healthy/idle", timeout, |i| {
            i.status.state == ArrayState::Healthy && i.status.ops.is_empty()
        })
        .map(|_| ())
    }

    /// INVARIANT 2: kick a scrub and require `repaired_parity == 0`.
    /// A `recovering` rejection is retried (the array may still be finishing
    /// a boot-time resync).
    fn scrub_assert_zero(&self, why: &str) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            match rpc(&self.socket, &RpcRequest::Scrub { verify_only: false })? {
                RpcResponse::Ok | RpcResponse::Accepted { .. } => break,
                RpcResponse::Error { message, .. } if message.contains("recover") => {
                    if Instant::now() >= deadline {
                        return Err(format!(
                            "scrub never accepted (still recovering): {message}"
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                other => {
                    return Err(format!(
                        "scrub kick-off must reply Accepted/Ok, got {other:?}"
                    ));
                }
            }
        }
        wait_status(
            &self.socket,
            "scrub completion",
            Duration::from_secs(300),
            |i| i.status.op(OpKind::Scrub).is_none(),
        )?;
        let info = wait_status(
            &self.socket,
            "scrub summary",
            Duration::from_secs(15),
            |i| i.status.last_job(OpKind::Scrub).is_some(),
        )?;
        let last = info.status.last_job(OpKind::Scrub).unwrap();
        let report = last.scrub_report().unwrap();
        self.tr(format!(
            "scrub ({why}): {} granules, {} clean, {} repaired, {} ms",
            report.progress.total, report.clean, report.repaired_parity, last.duration_ms
        ));
        if report.repaired_parity != 0 {
            return Err(format!(
                "INVARIANT 2 (write hole) violated: scrub ({why}) repaired {} parity \
                 granules — recovery/settlement left an open write hole: {last:?}",
                report.repaired_parity
            ));
        }
        Ok(())
    }

    /// Read every lane of every member and judge it with the lane oracle.
    /// `racing == false` requires the workers to be parked: every lane with
    /// `exact` knowledge must read back bit-exactly. `racing == true`
    /// tolerates concurrent writers (lanes touched mid-read fall back to
    /// the floor/max legality window).
    fn verify_all_lanes(&self, racing: bool, why: &str) -> Result<(), String> {
        let member_count = self.data_member_count();
        let mut buf = AlignedBuf::new(LANE_LEN);
        let mut checked = 0u64;
        for mi in 0..member_count {
            let (name, vdev) = {
                let m = self.sh.model.lock().unwrap();
                match m.members.get(mi) {
                    Some(mem) => (mem.name.clone(), mem.vdev.clone()),
                    None => continue,
                }
            };
            let fd = open_direct(&vdev, false)
                .map_err(|e| format!("verify ({why}): open {} for {name}: {e}", vdev.display()))?;
            for lane in 0..LANES_PER_VDEV {
                let t = {
                    let m = self.sh.model.lock().unwrap();
                    if m.members.len() <= mi {
                        break;
                    }
                    snap_lane(&m, mi, lane)
                };
                read_full_at(&fd, buf.as_mut_slice(), lane_off(lane))
                    .map_err(|e| format!("verify ({why}): read {name} lane {lane}: {e}"))?;
                let (ver2, max2) = {
                    let m = self.sh.model.lock().unwrap();
                    match m.members.iter().find(|mm| mm.name == name) {
                        Some(mem) => {
                            let l = &mem.lanes[lane as usize];
                            (l.version, l.max_seq)
                        }
                        None => break,
                    }
                };
                let (lo, hi) = match t.exact {
                    Some(s) if !racing || ver2 == t.version => (s, s),
                    _ if racing => {
                        // A write raced (or was in flight during) this read:
                        // overlapping read/write content is undefined at any
                        // granularity (healthy-path guest reads are
                        // deliberately lockless), so skip it — the paused
                        // verifies at settle points carry the quiescent
                        // legality checks.
                        self.sh.stats.raced_skips.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Quiescent (workers parked): per-sector legality over
                    // the durability window — post-crash torn states are
                    // legal at 512-byte sector granularity,
                    // never below the floor, never a third value.
                    _ => {
                        self.sh.stats.range_checks.fetch_add(1, Ordering::Relaxed);
                        (t.floor, max2)
                    }
                };
                check_lane(buf.as_slice(), t.pid, t.lane, lo, hi).map_err(|e| {
                    format!(
                        "lane verification ({why}) failed on {name} lane {lane} \
                         (window [{lo}, {hi}]): {e}"
                    )
                })?;
                checked += 1;
            }
        }
        self.sh
            .stats
            .lanes_verified
            .fetch_add(checked, Ordering::Relaxed);
        self.tr(format!(
            "full lane verification ({why}): {checked} lanes ok"
        ));
        self.sh.check_failure()
    }

    /// Wait until member `name` is healthy again with no rebuild in flight,
    /// then require the recorded rebuild outcome to be a success.
    fn wait_rebuild_settled(&self, name: &str, timeout: Duration) -> Result<(), String> {
        let info = wait_status(&self.socket, &format!("rebuild of {name}"), timeout, |i| {
            member_health(i, name) == Some(ferraid_core::array::DiskHealth::Healthy)
                && i.status.op(OpKind::Rebuild).is_none()
        })?;
        if let Some(last) = info.status.last_job(OpKind::Rebuild)
            && !last.ok()
        {
            return Err(format!(
                "rebuild of {name} recorded non-success terminal state: {}",
                last.terminal
            ));
        }
        Ok(())
    }

    /// Quiesce writers on `name` (so its lanes keep `exact` knowledge and
    /// invariant 3 stays decidable) and let in-flight writes drain.
    fn quiesce_member(&self, name: &str) {
        {
            let mut m = self.sh.model.lock().unwrap();
            if let Some(mem) = m.members.iter_mut().find(|mm| mm.name == name) {
                mem.write_enabled = false;
            }
        }
        std::thread::sleep(Duration::from_millis(400));
    }

    fn unquiesce_member(&self, name: &str) {
        let mut m = self.sh.model.lock().unwrap();
        if let Some(mem) = m.members.iter_mut().find(|mm| mm.name == name) {
            mem.write_enabled = true;
        }
    }

    /// INVARIANT 3: while `name` is failed, its lanes with exact knowledge
    /// must read back bit-exactly through the vdev (reconstruction-served),
    /// racing the writers still hammering the surviving vdevs at the same
    /// granule positions (shared parity stripes -> shared stripe locks).
    fn degraded_exact_burst(&mut self, name: &str, dur: Duration) -> Result<u64, String> {
        let (pid, vdev, lanes): (u32, PathBuf, Vec<(u32, u64)>) = {
            let m = self.sh.model.lock().unwrap();
            let mem = m
                .members
                .iter()
                .find(|mm| mm.name == name)
                .ok_or_else(|| format!("degraded burst: member {name} missing"))?;
            (
                mem.pid,
                mem.vdev.clone(),
                mem.lanes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, l)| l.exact.map(|s| (i as u32, s)))
                    .collect(),
            )
        };
        if lanes.is_empty() {
            return Err(format!(
                "degraded burst: no exactly-known lanes on {name} (quiesce failed?)"
            ));
        }
        let fd = open_direct(&vdev, false)
            .map_err(|e| format!("degraded burst: open {}: {e}", vdev.display()))?;
        let mut buf = AlignedBuf::new(LANE_LEN);
        let deadline = Instant::now() + dur;
        let mut count = 0u64;
        'outer: loop {
            for &(lane, s) in &lanes {
                if Instant::now() >= deadline {
                    break 'outer;
                }
                read_full_at(&fd, buf.as_mut_slice(), lane_off(lane)).map_err(|e| {
                    format!(
                        "INVARIANT 3: degraded read of failed member {name} lane {lane} \
                         errored (reconstruction must serve it): {e}"
                    )
                })?;
                check_lane(buf.as_slice(), pid, lane, s, s).map_err(|e| {
                    format!(
                        "INVARIANT 3 (degraded exactness) violated on failed member {name} \
                         lane {lane} (expected exactly seq {s}): {e}"
                    )
                })?;
                count += 1;
            }
        }
        self.sh
            .stats
            .degraded_exact_reads
            .fetch_add(count, Ordering::Relaxed);
        Ok(count)
    }

    /// Reattach `name`, retrying a rejected attempt whose cause is an IO
    /// error: the daemon keeps the member's original fd, and the FIRST
    /// fdatasync after a healed error window can consume the fd's one-shot
    /// latched writeback error (POSIX errseq semantics) — the reattach is
    /// rejected once, then succeeds. Safe direction (reattach full-rebuilds
    /// regardless), so the walk retries like an operator would.
    fn reattach_with_retry(&self, name: &str) -> Result<(), String> {
        let mut last = String::new();
        for attempt in 0..4 {
            match rpc_plan_exec_ok(
                &self.socket,
                ferraid_proto::rpc::PlanAction::DiskReattach {
                    disk: name.to_string(),
                },
            ) {
                Ok(()) => return Ok(()),
                // Two transient rejections: (a) the latched-io-error case
                // documented above; (b) "another config update is in
                // flight; retry" — the tick reconciler racing us to commit
                // the runtime failure we are healing; the daemon's own
                // message marks it retryable.
                Err(e) if e.contains("io error") || e.contains("retry") => {
                    self.tr(format!(
                        "reattach {name} attempt {} transiently rejected; retrying: {e}",
                        attempt + 1
                    ));
                    last = e;
                    std::thread::sleep(Duration::from_millis(500));
                }
                Err(e) => return Err(e),
            }
        }
        Err(format!("reattach {name} kept failing: {last}"))
    }

    // -- ops ----------------------------------------------------------------

    /// Scrub under live IO; must find nothing to repair (invariant 2).
    fn op_scrub(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        self.scrub_assert_zero("live-IO scrub op")
    }

    /// Admin-fail a data member into live traffic, prove degraded exactness,
    /// then heal via replace-with-fresh-spare or reattach, and fully verify.
    fn op_fail_data(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        let name = {
            let m = self.sh.model.lock().unwrap();
            let i = self.rng.random_range(0..m.members.len());
            m.members[i].name.clone()
        };
        self.quiesce_member(&name);
        rpc_plan_exec_ok(
            &self.socket,
            ferraid_proto::rpc::PlanAction::DiskFail { disk: name.clone() },
        )?;
        self.tr(format!(
            "admin fail {name} (writes quiesced on it; survivors hammering)"
        ));

        let reads = self.degraded_exact_burst(&name, Duration::from_secs(2))?;
        self.tr(format!(
            "degraded window: {reads} reconstruction-served exact reads on {name} ok"
        ));

        let reattach = self.rng.random_bool(0.5);
        if reattach {
            self.reattach_with_retry(&name)?;
            self.tr(format!("reattach {name} (rebuild onto its own device)"));
        } else {
            self.spare_counter += 1;
            let spare = self
                .scratch
                .join(format!("spare_{}_{}.img", name, self.spare_counter));
            create_sized_file(&spare, data_backing_len(DATA_USABLE))
                .map_err(|e| format!("create spare: {e:#}"))?;
            rpc_plan_exec_ok(
                &self.socket,
                ferraid_proto::rpc::PlanAction::DiskReplace {
                    disk: name.clone(),
                    new_dev: spare.to_string_lossy().into_owned(),
                },
            )?;
            {
                let mut m = self.sh.model.lock().unwrap();
                if let Some(mem) = m.members.iter_mut().find(|mm| mm.name == name) {
                    mem.backing = spare.clone();
                }
            }
            self.tr(format!(
                "replace {name} onto fresh spare {}",
                spare.display()
            ));
        }
        self.wait_rebuild_settled(&name, Duration::from_secs(300))?;
        self.unquiesce_member(&name);
        self.tr(format!("{name} rebuilt healthy"));
        // INVARIANT 4: full verification (racing: writers are live).
        self.verify_all_lanes(true, "post-rebuild")
    }

    /// Kill the parity member at RUNTIME under live IO by swapping its dm
    /// table to `error`; wait for the self-fail, heal the table, reattach,
    /// and fully verify.
    fn op_dm_error(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        self.dm.reload(&self.error_table)?;
        self.tr("dm table -> error on p0's backing (live IO keeps hitting parity)".into());
        // Every guest write touches parity, so the member self-fails fast.
        let res = wait_status(
            &self.socket,
            "runtime self-fail of parity-0",
            Duration::from_secs(90),
            |i| member_health(i, "parity-0") == Some(ferraid_core::array::DiskHealth::Failed),
        );
        // Heal the table on EVERY path — leaving it in error state would
        // poison the rest of the walk.
        let heal = self.dm.reload(&self.linear_table);
        res?;
        heal?;
        self.tr("parity-0 self-failed on runtime EIO; table healed -> linear".into());
        self.reattach_with_retry("parity-0")?;
        self.wait_rebuild_settled("parity-0", Duration::from_secs(300))?;
        self.tr("parity-0 reattached + parity rebuilt".into());
        self.verify_all_lanes(true, "post-parity-reattach")
    }

    /// `kill -9` the daemon MID-IO, restart, and prove durability (invariant
    /// 1: floors) plus write-hole closure (invariant 2: post-recovery scrub
    /// finds nothing, judged with IO already resumed).
    fn op_kill9(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        let dev_ids: Vec<i32> = {
            let m = self.sh.model.lock().unwrap();
            m.members
                .iter()
                .filter_map(|mm| dev_id_from_path(&mm.vdev))
                .collect()
        };
        let mut d = self
            .daemon
            .take()
            .ok_or_else(|| "kill9: no daemon".to_string())?;
        self.tr("kill -9 the daemon (writers mid-flight)".into());
        // Mark the daemon down and signal workers to park BEFORE `kill9()` so
        // no worker starts new IO or re-opens `/dev/ublkb*` fds while quiesced
        // devices are torn down; once `kill_dev()` unblocks any in-flight IO,
        // workers skip fsync (`!daemon_up`), drop their fds, and park cleanly.
        {
            let mut m = self.sh.model.lock().unwrap();
            m.daemon_up = false;
        }
        self.sh.pause.store(true, Ordering::SeqCst);
        d.kill9();
        drop(d);
        self.pause_workers()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
        {
            // A crash invalidates every exactness claim: acked-not-flushed
            // sectors may legally revert or tear; floors (durability) hold.
            // Cleared AFTER workers are parked so no late-completing pre-kill
            // write can race and restore `exact`.
            let mut m = self.sh.model.lock().unwrap();
            for mem in m.members.iter_mut() {
                for l in mem.lanes.iter_mut() {
                    l.exact = None;
                    l.version += 1;
                }
            }
        }
        let online = self.start_daemon()?;
        // INVARIANT 2 (write hole), the deterministic half: the writers
        // were mid-flight when the SIGKILL landed, so the regions they
        // were writing were durably marked dirty BEFORE any data/parity
        // write (the write-intent ordering invariant) and nothing cleared
        // them (dwell-based clearing needs 10 s of write-idle; the
        // hammering workers never give it that). A post-kill-9 boot that
        // reports clean therefore means the dirty marks never became
        // durable — the write hole is open. This is what deterministically
        // catches the `canary-skip-intent` daemon: the timing half below
        // (scrub finding an actually-torn stripe) needs the kill to land
        // in the microseconds between a data and its parity write, which
        // real (non-sim) timing rarely does.
        if !online.contains("clean=false") {
            return Err(format!(
                "INVARIANT 2 violated: kill -9 landed on live writes but the restart \
                 recovered clean — the write-intent dirty marks were not durable \
                 before the writes (open write hole): {online}"
            ));
        }
        self.wait_healthy(Duration::from_secs(300))?;
        // INVARIANT 1: durability floors, checked quiescently.
        self.verify_all_lanes(false, "post-kill9-recovery")?;
        self.resume_workers();
        // INVARIANT 2: recovery must have closed every write hole; live IO
        // racing the scrub never excuses a repair.
        self.scrub_assert_zero("first scrub after kill -9 recovery")
    }

    /// Clean stop + start; the strongest settle point: exactness survives,
    /// the boot must be clean, and the post-restart scrub finds nothing.
    fn op_clean_restart(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        self.pause_workers()?; // park path fsyncs -> floors = exact
        rpc_stop_clean(&self.socket)?;
        let d = self
            .daemon
            .take()
            .ok_or_else(|| "clean restart: no daemon".to_string())?;
        let dev_ids: Vec<i32> = {
            let m = self.sh.model.lock().unwrap();
            m.members
                .iter()
                .filter_map(|mm| dev_id_from_path(&mm.vdev))
                .collect()
        };
        d.wait_exit(Duration::from_secs(60))?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
        {
            let mut m = self.sh.model.lock().unwrap();
            m.daemon_up = false;
        }
        self.tr("clean stop complete; restarting".into());
        let online = self.start_daemon()?;
        if !online.contains("clean=true") {
            return Err(format!(
                "a clean stop must recover clean on restart, got: {online}"
            ));
        }
        self.wait_healthy(Duration::from_secs(300))?;
        // Exactness is preserved across a clean stop (settle flushed the
        // live view; nothing tore), so this is the bit-exact full pass.
        self.verify_all_lanes(false, "post-clean-restart")?;
        self.resume_workers();
        self.scrub_assert_zero("first scrub after clean restart")
    }

    /// Offline topology change (the one op class that pauses IO, because the
    /// verbs are offline by design): add a 4th data member when absent;
    /// fail+remove it when present. Either direction ends with the full
    /// resync restart and a quiescent verification.
    fn op_toggle_add_remove(&mut self) -> Result<(), String> {
        self.wait_healthy(Duration::from_secs(180))?;
        let have_d3 = {
            let m = self.sh.model.lock().unwrap();
            m.members.iter().any(|mm| mm.name == "data-3")
        };
        if !have_d3 {
            // ---- offline ADD -------------------------------------------
            self.pause_workers()?;
            rpc_stop_clean(&self.socket)?;
            let d = self
                .daemon
                .take()
                .ok_or_else(|| "add: no daemon".to_string())?;
            d.wait_exit(Duration::from_secs(60))?;
            {
                let mut m = self.sh.model.lock().unwrap();
                m.daemon_up = false;
            }
            // A FRESH file every time: a re-added previous d3 backing would
            // carry a stale member config and be (rightly) refused.
            self.d3_counter += 1;
            let d3 = self.scratch.join(format!("d3_{}.img", self.d3_counter));
            create_sized_file(&d3, data_backing_len(DATA_USABLE))
                .map_err(|e| format!("create d3 backing: {e:#}"))?;
            let devices = self.device_list();
            let mut args: Vec<&std::ffi::OsStr> = vec![
                os("disk"),
                os("add"),
                os(POOL),
                os("--data"),
                d3.as_os_str(),
                os("--run-dir"),
                self.run_dir.as_os_str(),
                os("--yes"),
            ];
            for dev in &devices {
                args.push(os("--device"));
                args.push(dev.as_os_str());
            }
            let out = cli(&self.binary, &self.var_dir, &args)?;
            if !out.contains("added data disk data-3") {
                return Err(format!("offline add output unexpected:\n{out}"));
            }
            {
                let mut m = self.sh.model.lock().unwrap();
                m.members.push(DataMember::new("data-3", 3, d3));
            }
            self.tr("offline add d3 committed (full parity resync on next start)".into());
            let online = self.start_daemon()?;
            if !online.contains("clean=false") {
                return Err(format!(
                    "post-add start must run the full parity resync, got: {online}"
                ));
            }
            self.wait_healthy(Duration::from_secs(300))?;
            self.verify_all_lanes(false, "post-offline-add")?;
            self.resume_workers();
            Ok(())
        } else {
            // ---- offline REMOVE (a data member must be failed first) ----
            self.quiesce_member("data-3");
            rpc_plan_exec_ok(
                &self.socket,
                ferraid_proto::rpc::PlanAction::DiskFail {
                    disk: "data-3".into(),
                },
            )?;
            self.tr("admin fail data-3 (prerequisite for offline remove)".into());
            self.pause_workers()?;
            rpc_stop_clean(&self.socket)?;
            let d = self
                .daemon
                .take()
                .ok_or_else(|| "remove: no daemon".to_string())?;
            d.wait_exit(Duration::from_secs(60))?;
            {
                let mut m = self.sh.model.lock().unwrap();
                m.daemon_up = false;
            }
            let devices = self.device_list();
            let mut args: Vec<&std::ffi::OsStr> = vec![
                os("disk"),
                os("remove"),
                os(POOL),
                os("data-3"),
                os("--run-dir"),
                self.run_dir.as_os_str(),
                os("--yes"),
            ];
            for dev in &devices {
                args.push(os("--device"));
                args.push(dev.as_os_str());
            }
            let out = cli(&self.binary, &self.var_dir, &args)?;
            if !out.contains("removed data member data-3") {
                return Err(format!("offline remove output unexpected:\n{out}"));
            }
            {
                let mut m = self.sh.model.lock().unwrap();
                m.members.retain(|mm| mm.name != "data-3");
            }
            self.tr("offline remove d3 committed (full parity resync on next start)".into());
            let online = self.start_daemon()?;
            if !online.contains("clean=false") {
                return Err(format!(
                    "post-remove start must run the full parity resync, got: {online}"
                ));
            }
            self.wait_healthy(Duration::from_secs(300))?;
            self.verify_all_lanes(false, "post-offline-remove")?;
            self.resume_workers();
            Ok(())
        }
    }

    // -- the walk -----------------------------------------------------------

    fn run_walk(&mut self, seed: u64, secs: u64, max_ops: u64) -> Result<String, String> {
        // The weighted op deck. Filterable via FERRAID_SOAK_OPS_FILTER for
        // debugging / falsifiability runs.
        let full_deck: &[(&'static str, u32)] = &[
            ("scrub", 6),
            ("fail_data", 5),
            ("dm_error", 4),
            ("kill9", 3),
            ("clean_restart", 3),
            ("toggle_add_remove", 2),
        ];
        let filter = std::env::var("FERRAID_SOAK_OPS_FILTER").ok();
        let deck: Vec<(&'static str, u32)> = match &filter {
            Some(f) => {
                let names: Vec<&str> = f.split(',').map(|s| s.trim()).collect();
                full_deck
                    .iter()
                    .copied()
                    .filter(|(n, _)| names.contains(n))
                    .collect()
            }
            None => full_deck.to_vec(),
        };
        if deck.is_empty() {
            return Err(format!(
                "FERRAID_SOAK_OPS_FILTER matched no ops: {filter:?}"
            ));
        }
        let total_weight: u32 = deck.iter().map(|(_, w)| w).sum();
        self.tr(format!(
            "op deck: {deck:?} (seed {seed:#018x}, budget {secs}s / {max_ops} ops)"
        ));

        let walk_start = Instant::now();
        let mut ops_done = 0u64;
        while walk_start.elapsed().as_secs() < secs && ops_done < max_ops {
            self.sh.check_failure()?;
            let mut pick = self.rng.random_range(0..total_weight);
            let mut op = deck[0].0;
            for &(name, w) in &deck {
                if pick < w {
                    op = name;
                    break;
                }
                pick -= w;
            }
            ops_done += 1;
            *self.op_counts.entry(op).or_insert(0) += 1;
            self.tr(format!("=== op #{ops_done}: {op}"));
            let t = Instant::now();
            let res = match op {
                "scrub" => self.op_scrub(),
                "fail_data" => self.op_fail_data(),
                "dm_error" => self.op_dm_error(),
                "kill9" => self.op_kill9(),
                "clean_restart" => self.op_clean_restart(),
                "toggle_add_remove" => self.op_toggle_add_remove(),
                _ => unreachable!(),
            };
            res.map_err(|e| format!("op #{ops_done} ({op}) failed: {e}"))?;
            self.tr(format!(
                "=== op #{ops_done}: {op} ok ({:.1}s)",
                t.elapsed().as_secs_f64()
            ));
            self.sh.check_failure()?;
            // Dwell: let the background IO hammer between ops.
            let dwell = self.rng.random_range(400..1800u64);
            std::thread::sleep(Duration::from_millis(dwell));
        }

        // Final settle: quiescent full verification, a last live scrub, and
        // a clean stop.
        self.tr("walk complete; final settle".into());
        self.sh.check_failure()?;
        self.wait_healthy(Duration::from_secs(300))?;
        self.scrub_assert_zero("final scrub")?;
        self.pause_workers()?;
        self.verify_all_lanes(false, "final")?;
        rpc_stop_clean(&self.socket)?;
        if let Some(d) = self.daemon.take() {
            d.wait_exit(Duration::from_secs(60))?;
        }

        let counts: Vec<String> = self
            .op_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        Ok(format!(
            "soak ok: {ops_done} ops in {:.0}s [{}]; {}",
            walk_start.elapsed().as_secs_f64(),
            counts.join(", "),
            self.sh.stats_line()
        ))
    }
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

fn env_u64(name: &str, default: u64) -> u64 {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            let parsed = if let Some(hex) = v.strip_prefix("0x") {
                u64::from_str_radix(hex, 16).ok()
            } else {
                v.parse().ok()
            };
            parsed.unwrap_or_else(|| panic!("bad {name}={v}"))
        }
        Err(_) => default,
    }
}

#[test]
#[ignore] // root + ublk_drv + dm; nightly tier: just conformance-faults
fn dm_soak_random_walk() {
    env_logger::try_init().ok();

    let secs = env_u64("FERRAID_SOAK_SECS", 120);
    let max_ops = env_u64("FERRAID_SOAK_OPS", u64::MAX);
    let seed = match std::env::var("FERRAID_SOAK_SEED") {
        Ok(_) => env_u64("FERRAID_SOAK_SEED", 0),
        Err(_) => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5eed),
    };
    // The seed is the run's identity: always printed, pass/fail alike.
    println!(
        "SOAK: FERRAID_SOAK_SEED={seed:#018x} FERRAID_SOAK_SECS={secs} \
         (run-local reproducibility only; kernel timing is not replayable — \
         the failure artifact is this seed plus the dumped op trace)"
    );

    // ---- pool assembly ------------------------------------------------
    // Scratch dir declared FIRST so it drops LAST (after loop/dm/daemon).
    let scratch_dir = tempfile::Builder::new()
        .prefix("ferraid-soak-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let dir = scratch_dir.path().to_path_buf();

    let d_backings: Vec<PathBuf> = (0..3).map(|i| dir.join(format!("d{i}.img"))).collect();
    for p in &d_backings {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE; // 128 MiB is already granule-aligned
    let p0_backing = dir.join("p0.img");
    create_sized_file(&p0_backing, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");

    // p0 sits behind loop + dm so its table can be swapped linear<->error
    // at runtime. Declared before the thread scope, after the scratch dir:
    // drop order is daemon (in scope) -> dm -> loop -> scratch.
    let loopdev = LoopDev::attach(&p0_backing).expect("losetup p0 backing");
    let sectors: u64 = run_stdout(Command::new("blockdev").arg("--getsz").arg(loopdev.path()))
        .expect("blockdev --getsz")
        .parse()
        .expect("parse sector count");
    let dm_name = unique_name("ferraid-soak");
    let linear_table = format!("0 {sectors} linear {} 0", loopdev.path().display());
    let error_table = format!("0 {sectors} error");
    let dmdev = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create linear");
    let parity_dev = dmdev.path();
    let _run_dir_guard = tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .expect("short run_dir under /tmp (fits SUN_LEN)");
    let run_dir = _run_dir_guard.path().to_path_buf();
    let var_dir = dir.join("var");
    std::fs::create_dir_all(var_dir.join("pools")).expect("create soak var_dir/pools");

    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();
    {
        let mut args: Vec<&std::ffi::OsStr> = vec![
            os("pool"),
            os("create"),
            os(POOL),
            os("--config-placement"),
            os("all"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--yes"),
        ];
        for d in &d_backings {
            args.push(os("--data"));
            args.push(d.as_os_str());
        }
        args.push(os("--parity"));
        args.push(parity_dev.as_os_str());
        args.push(os("--region-size"));
        args.push(os(&region));
        cli(&binary, &var_dir, &args).expect("create pool");
    }

    // ---- shared shadow model + workers ---------------------------------
    let shared = Shared {
        model: Mutex::new(Model {
            members: d_backings
                .iter()
                .enumerate()
                .map(|(i, p)| DataMember::new(&format!("data-{i}"), i as u32, p.clone()))
                .collect(),
            generation: 0,
            daemon_up: false,
        }),
        trace: Mutex::new(Vec::new()),
        failure: Mutex::new(None),
        shutdown: AtomicBool::new(false),
        pause: AtomicBool::new(false),
        parked: AtomicU64::new(0),
        alive_workers: AtomicU64::new(0),
        stats: Stats::default(),
        t0: Instant::now(),
    };
    shared.tr(format!(
        "soak start: seed {seed:#018x}, {secs}s budget, pool {POOL} \
         (3x{}MiB data + 1 parity behind dm '{dm_name}')",
        DATA_USABLE >> 20
    ));

    let result: Result<String, String> = std::thread::scope(|scope| {
        // Declared BEFORE `_guard` so on every exit path (normal, error, or
        // panic), `_guard` drops FIRST — signalling worker threads to exit and
        // close their `/dev/ublkb*` fds BEFORE `driver` (`DaemonChild::drop`)
        // kills the daemon and cleans up quiesced vdevs.
        let mut driver = Driver {
            sh: &shared,
            rng: SmallRng::seed_from_u64(seed),
            binary: binary.clone(),
            run_dir: run_dir.clone(),
            var_dir: var_dir.clone(),
            socket: PathBuf::new(),
            scratch: dir.clone(),
            parity_dev: parity_dev.clone(),
            dm: &dmdev,
            linear_table: linear_table.clone(),
            error_table: error_table.clone(),
            daemon: None,
            spare_counter: 0,
            d3_counter: 0,
            op_counts: BTreeMap::new(),
        };

        let _guard = ShutdownGuard(&shared);
        let sh = &shared;
        for w in 0..NWRITERS {
            let alive = WorkerAliveGuard::new(&shared.alive_workers);
            scope.spawn(move || {
                let _alive = alive;
                writer_thread(sh, w, seed);
            });
        }
        {
            let alive = WorkerAliveGuard::new(&shared.alive_workers);
            scope.spawn(move || {
                let _alive = alive;
                reader_thread(sh, seed);
            });
        }

        // First start performs the initial parity sync (create marks all
        // regions dirty) and must therefore report clean=false.
        let online = driver.start_daemon()?;
        if !online.contains("clean=false") {
            return Err(format!(
                "first start must perform the initial parity sync, got: {online}"
            ));
        }
        driver.wait_healthy(Duration::from_secs(300))?;
        driver.resume_workers(); // workers were never paused; harmless
        driver.run_walk(seed, secs, max_ops)
        // driver (and its DaemonChild) drop here, before dm/loop/scratch.
    });

    match result {
        Ok(summary) => {
            shared.tr(summary.clone());
            println!("{summary}");
        }
        Err(msg) => {
            let trace = shared.trace.lock().unwrap().join("\n");
            let stats = shared.stats_line();
            panic!(
                "SOAK FAILURE (seed {seed:#018x}; kernel timing makes exact replay \
                 impossible — this seed + the trace below are the diagnosis artifact)\n\
                 {msg}\n--- stats ---\n{stats}\n--- full op/event trace ---\n{trace}\n"
            );
        }
    }
}
