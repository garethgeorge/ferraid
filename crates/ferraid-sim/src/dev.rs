//! `SimDev`: a deterministic in-memory mock disk implementing
//! [`ferraid_common::blockdev::BlockDev`].
//!
//! The point of this module is the *physics*: it models a real drive's
//! volatile write cache so the oracle can reason about exactly which writes
//! survive a crash.
//!
//! - Durable image: what is truly on the platter (survives power loss).
//! - Volatile cache: acked-but-not-durable sectors, each tagged with an
//!   `ack_seq`. A completed `write_at` only reaches the cache — completion
//!   means *accepted*, not durable.
//! - `flush` moves cache entries acked *before the flush was issued* to the
//!   durable image (the kernel block-layer contract).
//! - `power_cut` keeps a random per-sector subset of the cache; torn
//!   multi-sector writes therefore emerge naturally.
//!
//! `SimDev` is a cheap-cloneable handle (`Rc<RefCell<State>>`); many tasks can
//! await operations on the same device concurrently. The one hard invariant:
//! **never hold a `RefCell` borrow across an `await`**. Every method borrows
//! only inside synchronous, await-free scopes.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use ferraid_common::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;

/// Default tear granularity (bytes). Writes are split into units of this size;
/// a power cut keeps or drops each unit independently.
pub const DEFAULT_ATOMIC_UNIT: u32 = 512;

/// errno reported for injected IO errors (`EIO`).
const EIO: i32 = 5;

/// Which class of operation a fault targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OpKind {
    Read,
    Write,
    Flush,
}

/// A single injected fault. One is consumed per matching operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultAction {
    /// Return an IO error instead of performing the op.
    ErrIo { transient: bool },
    /// Return correct-length but bit-flipped data; the durable image is
    /// untouched (models silent read-path corruption).
    SilentCorruptRead,
    /// Accept the write into the cache but mark it `drop_on_flush`: it is never
    /// made durable and is lost on power cut, even though `write`/`flush`
    /// report success (the lying write cache).
    DropWrite,
    /// Keep the operation's future pending for `n` extra polls before it
    /// completes normally (models latency / reordering pressure).
    DelaySteps(u32),
}

/// Per-op-kind fault schedule: a FIFO queue plus an optional sticky "all" fault
/// that applies to every op of a kind once the queue drains.
#[derive(Default)]
struct FaultPlan {
    queues: BTreeMap<OpKind, VecDeque<FaultAction>>,
    all: BTreeMap<OpKind, FaultAction>,
}

impl FaultPlan {
    fn push(&mut self, kind: OpKind, action: FaultAction) {
        self.queues.entry(kind).or_default().push_back(action);
    }

    fn set_all(&mut self, kind: OpKind, action: FaultAction) {
        self.all.insert(kind, action);
    }

    fn clear_all(&mut self, kind: OpKind) {
        self.all.remove(&kind);
    }

    /// Take the next fault for `kind` (queued first, else the sticky "all").
    fn take(&mut self, kind: OpKind) -> Option<FaultAction> {
        if let Some(q) = self.queues.get_mut(&kind)
            && let Some(f) = q.pop_front()
        {
            return Some(f);
        }
        self.all.get(&kind).copied()
    }
}

/// A record of a backdoor corruption applied to the durable image. "step-free":
/// it names only the byte range, not any executor step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CorruptionRecord {
    pub off: u64,
    pub len: u64,
}

/// Per-fault-kind fire tallies: how many operations actually *consumed* each
/// kind of injected fault over this device's lifetime. A fault that is armed
/// but never fires (no matching op reaches the device) leaves its tally at
/// zero — the liveness signal the fuzz harness asserts on so a fault arm that
/// silently stops firing is caught.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultFires {
    pub transient_eio: u64,
    pub fatal_eio: u64,
    pub drop_write: u64,
    pub delay: u64,
}

/// One acked-but-not-durable sector in the write cache.
struct VolatileSector {
    data: Box<[u8]>,
    ack_seq: u64,
    drop_on_flush: bool,
}

struct State {
    atomic_unit: u32,
    len_bytes: u64,
    /// Durable image, sparse by sector index; an absent sector reads as zeros.
    durable: BTreeMap<u64, Box<[u8]>>,
    /// Volatile write cache, keyed by sector index (latest write wins).
    volatile: BTreeMap<u64, VolatileSector>,
    next_ack_seq: u64,
    dead: bool,
    rng: ChaCha8Rng,
    faults: FaultPlan,
    fault_fires: FaultFires,
    ledger: Vec<CorruptionRecord>,
}

impl State {
    /// Tally a fault that was just consumed by an operation (i.e. actually
    /// fired). `SilentCorruptRead` is not tracked (the fuzz harness never arms
    /// it).
    fn note_fault(&mut self, action: &FaultAction) {
        match action {
            FaultAction::ErrIo { transient: true } => self.fault_fires.transient_eio += 1,
            FaultAction::ErrIo { transient: false } => self.fault_fires.fatal_eio += 1,
            FaultAction::DropWrite => self.fault_fires.drop_write += 1,
            FaultAction::DelaySteps(_) => self.fault_fires.delay += 1,
            FaultAction::SilentCorruptRead => {}
        }
    }

    /// Take the next fault for `kind` and, if one fires, tally it.
    fn take_fault(&mut self, kind: OpKind) -> Option<FaultAction> {
        let f = self.faults.take(kind);
        if let Some(a) = &f {
            self.note_fault(a);
        }
        f
    }

    /// Validate alignment and bounds for `[off, off+len)`.
    fn validate(&self, off: u64, len: usize) -> DevResult<()> {
        let au = self.atomic_unit as u64;
        if !off.is_multiple_of(au) || !(len as u64).is_multiple_of(au) {
            return Err(DevError::InvalidRange);
        }
        let end = off.checked_add(len as u64).ok_or(DevError::InvalidRange)?;
        if end > self.len_bytes {
            return Err(DevError::InvalidRange);
        }
        Ok(())
    }

    /// Read `[off, off+out.len())` into `out`: durable image overlaid by the
    /// volatile cache (cache wins). Caller has already validated the range.
    fn read_into(&self, off: u64, out: &mut [u8]) {
        let au = self.atomic_unit as usize;
        let start_sector = off / self.atomic_unit as u64;
        for (i, dst) in out.chunks_mut(au).enumerate() {
            let sector = start_sector + i as u64;
            if let Some(vs) = self.volatile.get(&sector) {
                dst.copy_from_slice(&vs.data[..]);
            } else if let Some(d) = self.durable.get(&sector) {
                dst.copy_from_slice(&d[..]);
            } else {
                dst.fill(0);
            }
        }
    }
}

/// Delay (extra pending polls) requested by a fault, if any.
fn delay_of(fault: &Option<FaultAction>) -> u32 {
    match fault {
        Some(FaultAction::DelaySteps(n)) => *n,
        _ => 0,
    }
}

/// Cheap-cloneable handle to a simulated block device.
#[derive(Clone)]
pub struct SimDev {
    state: Rc<RefCell<State>>,
}

impl SimDev {
    /// Create a zeroed device of `len_bytes` with the default 512-byte tear
    /// granularity.
    pub fn new(len_bytes: u64, rng: ChaCha8Rng) -> Self {
        Self::with_atomic_unit(len_bytes, DEFAULT_ATOMIC_UNIT, rng)
    }

    /// Create a zeroed device with an explicit tear granularity.
    ///
    /// Panics if `atomic_unit` is zero or `len_bytes` is not a multiple of it.
    pub fn with_atomic_unit(len_bytes: u64, atomic_unit: u32, rng: ChaCha8Rng) -> Self {
        assert!(atomic_unit > 0, "atomic_unit must be non-zero");
        assert!(
            len_bytes.is_multiple_of(atomic_unit as u64),
            "len_bytes {len_bytes} must be a multiple of atomic_unit {atomic_unit}"
        );
        let state = State {
            atomic_unit,
            len_bytes,
            durable: BTreeMap::new(),
            volatile: BTreeMap::new(),
            next_ack_seq: 0,
            dead: false,
            rng,
            faults: FaultPlan::default(),
            fault_fires: FaultFires::default(),
            ledger: Vec::new(),
        };
        Self {
            state: Rc::new(RefCell::new(state)),
        }
    }

    // --- fault configuration ------------------------------------------------

    /// Enqueue a one-shot fault consumed by the next op of `kind`.
    pub fn push_fault(&self, kind: OpKind, action: FaultAction) {
        self.state.borrow_mut().faults.push(kind, action);
    }

    /// Set a sticky fault applied to every op of `kind` (after any queued
    /// faults are consumed).
    pub fn set_fault_all(&self, kind: OpKind, action: FaultAction) {
        self.state.borrow_mut().faults.set_all(kind, action);
    }

    /// Remove the sticky fault for `kind`.
    pub fn clear_fault_all(&self, kind: OpKind) {
        self.state.borrow_mut().faults.clear_all(kind);
    }

    /// Clear every queued and sticky fault across all operation classes.
    pub fn clear_faults(&self) {
        let mut st = self.state.borrow_mut();
        st.faults.queues.clear();
        st.faults.all.clear();
    }

    // --- crash / cache dynamics --------------------------------------------

    /// Power loss: `drop_on_flush` sectors are always lost; every other
    /// volatile sector survives to durable or vanishes by an independent
    /// per-sector coin flip from the device RNG. The cache is then cleared.
    pub fn power_cut(&self) {
        let mut st = self.state.borrow_mut();
        let sectors: Vec<u64> = st.volatile.keys().copied().collect();
        for sector in sectors {
            if st.volatile[&sector].drop_on_flush {
                continue;
            }
            if st.rng.random_bool(0.5) {
                let data = st.volatile[&sector].data.clone();
                st.durable.insert(sector, data);
            }
        }
        st.volatile.clear();
    }

    /// Deterministic power loss for targeted tests: `keep(sector)` decides
    /// survival. `drop_on_flush` sectors are still always lost. Cache cleared.
    pub fn power_cut_deterministic(&self, mut keep: impl FnMut(u64) -> bool) {
        let mut st = self.state.borrow_mut();
        let sectors: Vec<u64> = st.volatile.keys().copied().collect();
        for sector in sectors {
            if st.volatile[&sector].drop_on_flush {
                continue;
            }
            if keep(sector) {
                let data = st.volatile[&sector].data.clone();
                st.durable.insert(sector, data);
            }
        }
        st.volatile.clear();
    }

    /// Process kill: the drive's cache outlives the daemon, so the volatile
    /// cache is kept untouched. (The harness drops in-flight futures via the
    /// executor's `clear_tasks`.)
    pub fn process_kill(&self) {
        // Intentionally a no-op on device state.
    }

    /// Models the drive draining its cache on its own: move a random subset of
    /// non-`drop_on_flush` volatile sectors to durable.
    pub fn spontaneous_destage(&self) {
        let mut st = self.state.borrow_mut();
        let sectors: Vec<u64> = st.volatile.keys().copied().collect();
        for sector in sectors {
            if st.volatile[&sector].drop_on_flush {
                continue;
            }
            if st.rng.random_bool(0.5) {
                let data = st.volatile[&sector].data.clone();
                st.durable.insert(sector, data);
                st.volatile.remove(&sector);
            }
        }
    }

    // --- oracle backdoors ---------------------------------------------------

    /// Full durable image, zero-filled for absent sectors. This is ground
    /// truth after a crash, for the oracle to compare against.
    pub fn durable_snapshot(&self) -> Vec<u8> {
        let st = self.state.borrow();
        let au = st.atomic_unit as usize;
        let mut out = vec![0u8; st.len_bytes as usize];
        for (&sector, data) in &st.durable {
            let start = sector as usize * au;
            let end = (start + au).min(out.len());
            if start < out.len() {
                out[start..end].copy_from_slice(&data[..end - start]);
            }
        }
        out
    }

    /// Backdoor: flip bits across `[off, off+len)` of the durable image and
    /// record the range in the ledger. Absent sectors are materialized.
    pub fn corrupt_durable(&self, off: u64, len: u64, rng: &mut ChaCha8Rng) {
        let mut st = self.state.borrow_mut();
        st.ledger.push(CorruptionRecord { off, len });
        let end = (off + len).min(st.len_bytes);
        if len == 0 || off >= end {
            return;
        }
        let au = st.atomic_unit as u64;
        for sector in (off / au)..=((end - 1) / au) {
            let sec_start = sector * au;
            let lo = off.max(sec_start);
            let hi = end.min(sec_start + au);
            let mut data = st
                .durable
                .get(&sector)
                .cloned()
                .unwrap_or_else(|| vec![0u8; au as usize].into_boxed_slice());
            for byte in lo..hi {
                let bit: u32 = rng.random_range(0..8);
                data[(byte - sec_start) as usize] ^= 1u8 << bit;
            }
            st.durable.insert(sector, data);
        }
    }

    /// Backdoor: mark the device permanently dead.
    pub fn kill(&self) {
        self.state.borrow_mut().dead = true;
    }

    /// Backdoor: replace with a fresh zeroed disk of `new_len`. The corruption
    /// ledger is preserved; durable/volatile images and the dead flag reset.
    pub fn replace(&self, new_len: u64) {
        let mut st = self.state.borrow_mut();
        assert!(
            new_len.is_multiple_of(st.atomic_unit as u64),
            "new_len must be a multiple of atomic_unit"
        );
        st.len_bytes = new_len;
        st.durable.clear();
        st.volatile.clear();
        st.dead = false;
    }

    /// Snapshot of the corruption ledger.
    pub fn ledger(&self) -> Vec<CorruptionRecord> {
        self.state.borrow().ledger.clone()
    }

    // --- inspection ---------------------------------------------------------

    /// Tear granularity in bytes (also the required IO alignment).
    pub fn atomic_unit(&self) -> u32 {
        self.state.borrow().atomic_unit
    }

    /// True once [`kill`](Self::kill) has been called.
    pub fn is_dead(&self) -> bool {
        self.state.borrow().dead
    }

    /// Number of sectors currently held in the volatile cache.
    pub fn volatile_sector_count(&self) -> usize {
        self.state.borrow().volatile.len()
    }

    /// Per-fault-kind fire tallies accumulated over this device's lifetime.
    /// Take a snapshot before arming and another after to get a per-phase
    /// delta (the counters are monotonic and survive a power cut).
    pub fn fault_fires(&self) -> FaultFires {
        self.state.borrow().fault_fires
    }
}

impl std::fmt::Debug for SimDev {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.state.borrow();
        f.debug_struct("SimDev")
            .field("len_bytes", &st.len_bytes)
            .field("atomic_unit", &st.atomic_unit)
            .field("dead", &st.dead)
            .field("durable_sectors", &st.durable.len())
            .field("volatile_sectors", &st.volatile.len())
            .finish()
    }
}

impl BlockDev for SimDev {
    fn len_bytes(&self) -> u64 {
        self.state.borrow().len_bytes
    }

    fn io_align(&self) -> u32 {
        self.state.borrow().atomic_unit
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        // Phase 1 (issue): validate and consume a fault under a short borrow.
        let fault = {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            st.validate(off, buf.len())?;
            st.take_fault(OpKind::Read)
        };

        // Await point(s): at least one, plus any injected delay.
        yield_now().await;
        for _ in 0..delay_of(&fault) {
            yield_now().await;
        }

        if let Some(FaultAction::ErrIo { transient }) = fault {
            return Err(DevError::Io {
                errno: EIO,
                transient,
            });
        }

        // Phase 2 (completion): fill the buffer under a short borrow.
        let mut st = self.state.borrow_mut();
        if st.dead {
            return Err(DevError::Dead);
        }
        st.read_into(off, buf.as_mut_slice());
        if matches!(fault, Some(FaultAction::SilentCorruptRead)) {
            let n = buf.len();
            if n > 0 {
                let idx = st.rng.random_range(0..n);
                let bit: u32 = st.rng.random_range(0..8);
                buf.as_mut_slice()[idx] ^= 1u8 << bit;
            }
        }
        Ok(())
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let fault = {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            st.validate(off, buf.len())?;
            st.take_fault(OpKind::Write)
        };

        yield_now().await;
        for _ in 0..delay_of(&fault) {
            yield_now().await;
        }

        if let Some(FaultAction::ErrIo { transient }) = fault {
            return Err(DevError::Io {
                errno: EIO,
                transient,
            });
        }
        let drop_on_flush = matches!(fault, Some(FaultAction::DropWrite));

        // Completion == accepted into the cache, NOT durable. Each sector gets
        // a fresh ack_seq so torn writes and flush watermarks work per sector.
        let mut st = self.state.borrow_mut();
        if st.dead {
            return Err(DevError::Dead);
        }
        let au = st.atomic_unit as u64;
        let start_sector = off / au;
        for (i, chunk) in buf.as_slice().chunks(au as usize).enumerate() {
            let sector = start_sector + i as u64;
            let ack_seq = st.next_ack_seq;
            st.next_ack_seq += 1;
            let data = chunk.to_vec().into_boxed_slice();
            st.volatile.insert(
                sector,
                VolatileSector {
                    data,
                    ack_seq,
                    drop_on_flush,
                },
            );
        }
        Ok(())
    }

    async fn flush(&self) -> DevResult<()> {
        // Capture the watermark at ISSUE: only acks strictly before this are
        // covered. Post-issue acks are explicitly not durable after this flush.
        let (watermark, fault) = {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            let fault = st.take_fault(OpKind::Flush);
            (st.next_ack_seq, fault)
        };

        yield_now().await;
        for _ in 0..delay_of(&fault) {
            yield_now().await;
        }

        if let Some(FaultAction::ErrIo { transient }) = fault {
            return Err(DevError::Io {
                errno: EIO,
                transient,
            });
        }

        let mut st = self.state.borrow_mut();
        if st.dead {
            return Err(DevError::Dead);
        }
        let to_move: Vec<u64> = st
            .volatile
            .iter()
            .filter(|(_, vs)| vs.ack_seq < watermark && !vs.drop_on_flush)
            .map(|(&s, _)| s)
            .collect();
        for sector in to_move {
            let vs = st.volatile.remove(&sector).expect("sector present");
            st.durable.insert(sector, vs.data);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seed::substream;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    // --- minimal manual pollers (no executor needed for the physics tests) --

    fn noop_waker() -> &'static Waker {
        Waker::noop()
    }

    /// Drive a future to completion by busy re-polling (yield_now re-wakes).
    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = Box::pin(fut);
        let w = noop_waker();
        let mut cx = Context::from_waker(w);
        loop {
            if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
                return v;
            }
        }
    }

    fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
        let w = noop_waker();
        let mut cx = Context::from_waker(w);
        fut.poll(&mut cx)
    }

    fn buf_of(byte: u8, len: usize) -> AlignedBuf {
        let mut b = AlignedBuf::new(len);
        b.as_mut_slice().fill(byte);
        b
    }

    /// True iff sector `sec` (512 bytes) of `snap` is entirely `val`.
    fn sector_is(snap: &[u8], sec: usize, val: u8) -> bool {
        snap[sec * 512..(sec + 1) * 512].iter().all(|&b| b == val)
    }

    // 1. Acked write, then power cut: CAN lose and CAN keep.
    #[test]
    fn acked_write_power_cut_loses_or_keeps() {
        let dev = SimDev::new(4096, substream(1, "dev"));
        block_on(dev.write_at(0, &buf_of(0x5A, 512))).unwrap();
        dev.power_cut_deterministic(|_| false);
        assert!(
            sector_is(&dev.durable_snapshot(), 0, 0),
            "must be able to lose it"
        );

        let dev = SimDev::new(4096, substream(1, "dev"));
        block_on(dev.write_at(0, &buf_of(0x5A, 512))).unwrap();
        dev.power_cut_deterministic(|_| true);
        assert!(
            sector_is(&dev.durable_snapshot(), 0, 0x5A),
            "must be able to keep it"
        );
    }

    // 2. Write -> flush (completed) -> power cut: always durable.
    #[test]
    fn write_then_flush_then_power_cut_is_durable() {
        let dev = SimDev::new(4096, substream(2, "dev"));
        block_on(dev.write_at(0, &buf_of(0x5A, 512))).unwrap();
        assert!(block_on(dev.flush()).is_ok());
        // Random power cut; the sector is already durable, so the coin is moot.
        dev.power_cut();
        assert!(sector_is(&dev.durable_snapshot(), 0, 0x5A));
    }

    // 3. Flush covers only pre-issue acks.
    #[test]
    fn flush_covers_only_pre_issue_acks() {
        let dev = SimDev::new(4096, substream(3, "dev"));
        // A completes: ack_seq 0, next_ack_seq -> 1.
        block_on(dev.write_at(0, &buf_of(0xAA, 512))).unwrap();

        // Issue flush; one poll captures watermark (=1) and yields.
        let mut fl = Box::pin(dev.flush());
        assert!(poll_once(fl.as_mut()).is_pending());

        // B acks AFTER the watermark: ack_seq 1 (>= 1) -> not covered.
        block_on(dev.write_at(512, &buf_of(0xBB, 512))).unwrap();

        // Complete the flush: only A moves to durable.
        loop {
            if poll_once(fl.as_mut()).is_ready() {
                break;
            }
        }

        // Power cut losing everything still volatile drops B.
        dev.power_cut_deterministic(|_| false);
        let snap = dev.durable_snapshot();
        assert!(
            sector_is(&snap, 0, 0xAA),
            "A was pre-issue, must be durable"
        );
        assert!(sector_is(&snap, 1, 0), "B was post-issue, may be lost");
    }

    // 4. Torn multi-sector write: keep only sectors 0, 3, 7.
    #[test]
    fn torn_multi_sector_write() {
        let dev = SimDev::new(4096, substream(4, "dev"));
        block_on(dev.write_at(0, &buf_of(0xEE, 4096))).unwrap(); // 8 sectors
        let keep = [0u64, 3, 7];
        dev.power_cut_deterministic(|s| keep.contains(&s));
        let snap = dev.durable_snapshot();
        for sec in 0..8usize {
            let expect = if keep.contains(&(sec as u64)) {
                0xEE
            } else {
                0
            };
            assert!(sector_is(&snap, sec, expect), "sector {sec}");
        }
    }

    // 5. DropWrite fault: write ok, flush lies ok, power cut loses the data.
    #[test]
    fn drop_write_is_lost_despite_flush() {
        let dev = SimDev::new(4096, substream(5, "dev"));
        dev.push_fault(OpKind::Write, FaultAction::DropWrite);
        assert!(block_on(dev.write_at(0, &buf_of(0x5A, 512))).is_ok());
        assert!(block_on(dev.flush()).is_ok(), "flush lies: reports success");
        dev.power_cut();
        assert!(
            sector_is(&dev.durable_snapshot(), 0, 0),
            "drop-write never persists"
        );
    }

    // 6. Spontaneous destage can persist an un-flushed write.
    #[test]
    fn spontaneous_destage_can_persist() {
        let dev = SimDev::new(4096, substream(6, "dev"));
        block_on(dev.write_at(0, &buf_of(0x5A, 512))).unwrap();
        // Bounded; the 0.5 coin persists it within a handful of calls.
        for _ in 0..128 {
            dev.spontaneous_destage();
            if sector_is(&dev.durable_snapshot(), 0, 0x5A) {
                break;
            }
        }
        assert!(sector_is(&dev.durable_snapshot(), 0, 0x5A));
        // Now durable; a power cut cannot lose it.
        dev.power_cut();
        assert!(sector_is(&dev.durable_snapshot(), 0, 0x5A));
    }

    // 7. Determinism: same seed identical snapshot; different seed diverges.
    #[test]
    fn same_seed_reproduces_snapshot() {
        fn run(master: u64) -> Vec<u8> {
            let mut wl = substream(master, "workload");
            let dev = SimDev::new(8192, substream(master, "dev0"));
            for _ in 0..20 {
                let sector: u64 = wl.random_range(0..16);
                let val: u8 = wl.random();
                block_on(dev.write_at(sector * 512, &buf_of(val, 512))).unwrap();
                if wl.random_bool(0.3) {
                    block_on(dev.flush()).unwrap();
                }
                if wl.random_bool(0.3) {
                    dev.spontaneous_destage();
                }
            }
            dev.power_cut();
            dev.durable_snapshot()
        }
        let a = run(123);
        assert_eq!(a, run(123), "same master seed must be byte-identical");
        assert_ne!(a, run(456), "different seed should diverge");
    }

    // 9. BlockDev contract: alignment, bounds, dead device.
    #[test]
    fn blockdev_contract_errors() {
        let dev = SimDev::new(4096, substream(9, "dev"));
        assert_eq!(dev.io_align(), 512);

        let mut buf = AlignedBuf::new(512);
        // Misaligned offset.
        assert_eq!(
            block_on(dev.read_at(100, &mut buf)),
            Err(DevError::InvalidRange)
        );
        // Read past end (off == len, any length overflows).
        assert_eq!(
            block_on(dev.read_at(4096, &mut buf)),
            Err(DevError::InvalidRange)
        );
        // Misaligned length.
        let mut odd = AlignedBuf::new(512);
        odd.set_len(500);
        assert_eq!(
            block_on(dev.read_at(0, &mut odd)),
            Err(DevError::InvalidRange)
        );
        // Write past end.
        assert_eq!(
            block_on(dev.write_at(3584, &buf_of(1, 1024))),
            Err(DevError::InvalidRange)
        );

        // Killed device.
        dev.kill();
        assert!(dev.is_dead());
        assert_eq!(block_on(dev.read_at(0, &mut buf)), Err(DevError::Dead));
        assert_eq!(
            block_on(dev.write_at(0, &buf_of(1, 512))),
            Err(DevError::Dead)
        );
        assert_eq!(block_on(dev.flush()), Err(DevError::Dead));
    }

    // Read overlays durable with the volatile cache (cache wins).
    #[test]
    fn read_sees_volatile_over_durable() {
        let dev = SimDev::new(4096, substream(10, "dev"));
        block_on(dev.write_at(0, &buf_of(0x11, 512))).unwrap();
        block_on(dev.flush()).unwrap(); // 0x11 now durable
        block_on(dev.write_at(0, &buf_of(0x22, 512))).unwrap(); // cache overrides

        let mut buf = AlignedBuf::new(512);
        block_on(dev.read_at(0, &mut buf)).unwrap();
        assert!(
            buf.as_slice().iter().all(|&b| b == 0x22),
            "cache wins over durable"
        );
    }

    // Injected read error and silent corruption behave as specified.
    #[test]
    fn read_faults() {
        let dev = SimDev::new(4096, substream(11, "dev"));
        block_on(dev.write_at(0, &buf_of(0x33, 512))).unwrap();
        block_on(dev.flush()).unwrap();

        dev.push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
        let mut buf = AlignedBuf::new(512);
        assert_eq!(
            block_on(dev.read_at(0, &mut buf)),
            Err(DevError::Io {
                errno: EIO,
                transient: true
            })
        );

        // Silent corruption: returned data differs, durable image untouched.
        dev.push_fault(OpKind::Read, FaultAction::SilentCorruptRead);
        let mut buf = AlignedBuf::new(512);
        block_on(dev.read_at(0, &mut buf)).unwrap();
        assert!(
            buf.as_slice().iter().any(|&b| b != 0x33),
            "read data was corrupted"
        );
        assert!(
            sector_is(&dev.durable_snapshot(), 0, 0x33),
            "durable image untouched"
        );
    }

    // corrupt_durable flips bits and records the range; ledger survives replace.
    #[test]
    fn corrupt_durable_and_ledger() {
        let dev = SimDev::new(4096, substream(12, "dev"));
        block_on(dev.write_at(0, &buf_of(0x00, 512))).unwrap();
        block_on(dev.flush()).unwrap();
        let mut rng = substream(12, "corrupt");
        dev.corrupt_durable(0, 512, &mut rng);
        assert!(
            !sector_is(&dev.durable_snapshot(), 0, 0),
            "bits were flipped"
        );
        assert_eq!(dev.ledger(), vec![CorruptionRecord { off: 0, len: 512 }]);

        dev.replace(2048);
        assert_eq!(dev.len_bytes(), 2048);
        assert!(
            sector_is(&dev.durable_snapshot(), 0, 0),
            "replaced disk is zeroed"
        );
        assert_eq!(dev.ledger().len(), 1, "ledger preserved across replace");
    }

    // DelaySteps keeps the op pending for extra polls, then completes normally.
    #[test]
    fn delay_steps_extends_pending() {
        let dev = SimDev::new(4096, substream(13, "dev"));
        dev.push_fault(OpKind::Write, FaultAction::DelaySteps(3));
        let src = buf_of(0x77, 512);
        let mut fut = Box::pin(dev.write_at(0, &src));
        // 1 baseline yield + 3 delay yields = 4 pending polls before ready.
        for _ in 0..4 {
            assert!(poll_once(fut.as_mut()).is_pending());
        }
        assert!(matches!(poll_once(fut.as_mut()), Poll::Ready(Ok(()))));
        dev.power_cut_deterministic(|_| true);
        assert!(sector_is(&dev.durable_snapshot(), 0, 0x77));
    }

    // fault_fires tallies each kind only when a matching op actually consumes
    // it; an armed-but-never-matched fault leaves its tally at zero.
    #[test]
    fn fault_fires_are_tallied_per_kind() {
        let dev = SimDev::new(4096, substream(14, "dev"));
        assert_eq!(dev.fault_fires(), FaultFires::default());

        // Two sticky writes: DropWrite fires on every write.
        dev.set_fault_all(OpKind::Write, FaultAction::DropWrite);
        block_on(dev.write_at(0, &buf_of(1, 512))).unwrap();
        block_on(dev.write_at(512, &buf_of(1, 512))).unwrap();
        assert_eq!(dev.fault_fires().drop_write, 2);

        // A transient read EIO fires once when a read is issued.
        dev.clear_fault_all(OpKind::Write);
        dev.push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
        let mut buf = AlignedBuf::new(512);
        assert!(block_on(dev.read_at(0, &mut buf)).is_err());
        assert_eq!(dev.fault_fires().transient_eio, 1);

        // A fatal flush EIO fires once. drop_write tally is unchanged (armed
        // faults never cross-contaminate kinds).
        dev.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        assert!(block_on(dev.flush()).is_err());
        let fires = dev.fault_fires();
        assert_eq!(fires.fatal_eio, 1);
        assert_eq!(fires.drop_write, 2);
        assert_eq!(fires.delay, 0);
    }
}
