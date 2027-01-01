//! The core block-device abstraction all ferraid logic is written against.
//!
//! Implementations: io_uring-backed real devices in `ferraid-datapath` (Linux)
//! and deterministic in-memory `SimDev` in `ferraid-sim` (any host). Core code
//! is generic over `BlockDev` — no trait objects.

use std::alloc::{self, Layout};
use std::cell::RefCell;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// Alignment for all IO buffers. Matches the largest common logical block
/// size so buffers are valid for O_DIRECT on any backing device.
pub const BLOCK_ALIGN: usize = 4096;

pub type DevResult<T> = Result<T, DevError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevError {
    /// The device returned an IO error. `transient` hints that a retry may
    /// succeed (e.g. EAGAIN) vs a hard media/device error.
    Io { errno: i32, transient: bool },
    /// The device is permanently gone (failed, removed, or killed).
    Dead,
    /// Offset/length out of bounds or misaligned for this device.
    InvalidRange,
}

impl fmt::Display for DevError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DevError::Io { errno, transient } => {
                write!(f, "io error (errno {errno}, transient: {transient})")
            }
            DevError::Dead => write!(f, "device is dead"),
            DevError::InvalidRange => write!(f, "invalid offset/length for device"),
        }
    }
}

impl DevError {
    /// Whether this error is grounds for failing the disk: a permanent
    /// media/device error (`Io { transient: false }`) or a dead device. A
    /// transient error (e.g. EAGAIN) is retryable and does not fail the disk.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            DevError::Dead
                | DevError::Io {
                    transient: false,
                    ..
                }
        )
    }
}

impl std::error::Error for DevError {}

/// A block device as seen by the ferraid core.
///
/// Contract:
/// - `read_at`/`write_at` offsets and buffer lengths must be multiples of
///   [`BlockDev::io_align`]; violations return [`DevError::InvalidRange`].
/// - `write_at` completion means the device *accepted* the write, not that it
///   is durable. Durability is only guaranteed for writes that completed
///   before a subsequent `flush` completed.
/// - Buffer addresses are stable across the await (io_uring requirement).
pub trait BlockDev {
    /// Total device size in bytes.
    fn len_bytes(&self) -> u64;

    /// Required alignment for offsets and lengths (typically 512 or 4096).
    fn io_align(&self) -> u32;

    /// Fill all of `buf` (exactly `buf.len()` bytes) from byte offset `off`.
    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()>;

    /// Write all of `buf` at byte offset `off`.
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()>;

    /// Durably persist every previously-completed write (fdatasync semantics).
    async fn flush(&self) -> DevResult<()>;
}

/// Fixed-capacity, `BLOCK_ALIGN`-aligned, heap-allocated byte buffer.
///
/// The allocation never moves or grows, so the pointer handed to io_uring
/// remains valid while an operation is in flight. Memory is zero-initialized
/// on allocation; `set_len` only exposes zeroed or previously-written bytes.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// Safety: AlignedBuf uniquely owns its allocation; access follows &/&mut rules.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocate a zeroed buffer with visible `len == size` and backing
    /// `capacity == size.max(1).next_multiple_of(BLOCK_ALIGN)`.
    pub fn new(size: usize) -> Self {
        let cap = size.max(1).next_multiple_of(BLOCK_ALIGN);
        let layout = Layout::from_size_align(cap, BLOCK_ALIGN).expect("valid layout");
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        Self {
            ptr,
            len: size,
            cap,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Set the visible length. Must be `<= capacity()`.
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.cap, "len {len} exceeds capacity {}", self.cap);
        self.len = len;
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn zero(&mut self) {
        self.as_mut_slice().fill(0);
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, BLOCK_ALIGN).expect("valid layout");
        unsafe { alloc::dealloc(self.ptr.as_ptr(), layout) };
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .field("cap", &self.cap)
            .finish()
    }
}

/// Free-list of uniform-capacity [`AlignedBuf`]s for a single thread's IO
/// path. Not thread-safe by design — each IO thread owns its own pool.
/// Excess buffers returned during a burst beyond `max_held` are dropped so
/// retained memory stays bounded.
pub(crate) struct BufPool {
    buf_size: usize,
    max_held: usize,
    free: Vec<AlignedBuf>,
}

impl BufPool {
    const DEFAULT_MAX_HELD: usize = 64;

    pub(crate) fn new(buf_size: usize, prealloc: usize) -> Self {
        Self::with_max_held(buf_size, prealloc, prealloc.max(Self::DEFAULT_MAX_HELD))
    }

    pub(crate) fn with_max_held(buf_size: usize, prealloc: usize, max_held: usize) -> Self {
        let free = (0..prealloc).map(|_| AlignedBuf::new(buf_size)).collect();
        Self {
            buf_size,
            max_held,
            free,
        }
    }

    /// Take a buffer (len reset to the pool's buffer size, contents undefined
    /// but initialized).
    pub(crate) fn get(&mut self) -> AlignedBuf {
        match self.free.pop() {
            Some(mut buf) => {
                buf.set_len(self.buf_size);
                buf
            }
            None => AlignedBuf::new(self.buf_size),
        }
    }

    pub(crate) fn put(&mut self, buf: AlignedBuf) {
        debug_assert_eq!(buf.capacity() % self.buf_size.max(1), 0);
        if self.free.len() < self.max_held {
            self.free.push(buf);
        }
    }
}

/// Minimum `ScratchPool` power-of-two bucket shift (`4 KiB == BLOCK_ALIGN`).
const MIN_SCRATCH_BUCKET_SHIFT: u32 = 12;
/// Maximum `ScratchPool` power-of-two bucket shift (`1 MiB`).
const MAX_SCRATCH_BUCKET_SHIFT: u32 = 20;
const MAX_SCRATCH_BUCKET_BYTES: usize = 1 << MAX_SCRATCH_BUCKET_SHIFT;
const NUM_SCRATCH_BUCKETS: usize =
    (MAX_SCRATCH_BUCKET_SHIFT - MIN_SCRATCH_BUCKET_SHIFT + 1) as usize;

const _: () = assert!(BLOCK_ALIGN == 1 << MIN_SCRATCH_BUCKET_SHIFT);

#[derive(Default)]
struct ScratchBucket {
    free: Vec<AlignedBuf>,
    min_free: usize,
    last_use_seq: u64,
}

/// Power-of-two size-bucketed free-list of VARIABLE-length [`AlignedBuf`]s for
/// a single thread's IO path (the coordinator in production, the SimExecutor in
/// tests).
///
/// Requests up to `1 MiB` map in O(1) to one of 9 buckets (`4 KiB ..= 1 MiB`),
/// rounding allocated capacity up to the bucket power-of-two so larger
/// follow-on requests in the same size class reuse existing allocations without
/// small requests stealing large buffers. Requests above `1 MiB` (or returned
/// buffers with non-bucket capacities) allocate/drop directly.
///
/// Retained memory is bounded by a byte budget (`max_bytes`): on overflow,
/// returning a buffer evicts from the least-recently-used *other* non-empty
/// bucket before dropping the incoming buffer. Between bursts, callers
/// periodically invoke [`Self::trim_surplus`] to decay each bucket's unused
/// low-watermark (`min_free`) and [`Self::clear`] on queue idle.
///
/// Contents of a reused buffer are UNDEFINED (not re-zeroed): every consumer
/// must fully overwrite it — a full `read_at`, `read_zero_extended` (which
/// zero-fills its own tail), a `copy_from_slice`, or a parity decode (both
/// codec paths overwrite the whole output shard). Do not hand one to a
/// partial writer.
pub struct ScratchPool {
    buckets: [ScratchBucket; NUM_SCRATCH_BUCKETS],
    retained_bytes: usize,
    max_bytes: usize,
    use_seq: u64,
}

impl ScratchPool {
    /// Construct a bucketed pool retaining at most `max_bytes` across all
    /// cached free buffers.
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            buckets: std::array::from_fn(|_| ScratchBucket::default()),
            retained_bytes: 0,
            max_bytes,
            use_seq: 0,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Update the retained byte budget, immediately evicting from the
    /// least-recently-used non-empty buckets if current retention exceeds
    /// `max_bytes`.
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        while self.retained_bytes > self.max_bytes {
            if !self.evict_lru_bucket(None) {
                break;
            }
        }
    }

    #[inline]
    fn bucket_for_len(len: usize) -> Option<(usize, usize)> {
        if len > MAX_SCRATCH_BUCKET_BYTES {
            return None;
        }
        let cap = len.max(BLOCK_ALIGN).next_power_of_two();
        let idx = (cap.trailing_zeros() - MIN_SCRATCH_BUCKET_SHIFT) as usize;
        Some((idx, cap))
    }

    #[inline]
    fn bucket_for_cap(cap: usize) -> Option<usize> {
        if !(BLOCK_ALIGN..=MAX_SCRATCH_BUCKET_BYTES).contains(&cap) || !cap.is_power_of_two() {
            return None;
        }
        Some((cap.trailing_zeros() - MIN_SCRATCH_BUCKET_SHIFT) as usize)
    }

    fn evict_lru_bucket(&mut self, exclude: Option<usize>) -> bool {
        let victim = self
            .buckets
            .iter()
            .enumerate()
            .filter(|(i, b)| Some(*i) != exclude && !b.free.is_empty())
            .min_by_key(|(_, b)| b.last_use_seq)
            .map(|(i, _)| i);
        let Some(victim_idx) = victim else {
            return false;
        };
        let vb = &mut self.buckets[victim_idx];
        let evicted = vb.free.pop().expect("victim bucket non-empty");
        vb.min_free = vb.min_free.min(vb.free.len());
        self.retained_bytes -= evicted.capacity();
        true
    }

    /// Take a buffer with `len() == len` (contents undefined).
    fn get(&mut self, len: usize) -> AlignedBuf {
        let Some((idx, cap)) = Self::bucket_for_len(len) else {
            return AlignedBuf::new(len);
        };
        self.use_seq = self.use_seq.wrapping_add(1);
        let b = &mut self.buckets[idx];
        b.last_use_seq = self.use_seq;
        if let Some(mut buf) = b.free.pop() {
            b.min_free = b.min_free.min(b.free.len());
            self.retained_bytes -= cap;
            buf.set_len(len);
            return buf;
        }
        b.min_free = 0;
        let mut buf = AlignedBuf::new(cap);
        buf.set_len(len);
        buf
    }

    /// Return a buffer to its power-of-two bucket, evicting from the coldest
    /// other bucket on byte-budget overflow (or dropping `buf` if none exists).
    fn put(&mut self, buf: AlignedBuf) {
        let cap = buf.capacity();
        let Some(idx) = Self::bucket_for_cap(cap) else {
            return;
        };
        if cap > self.max_bytes {
            return;
        }
        while self.retained_bytes.saturating_add(cap) > self.max_bytes {
            if !self.evict_lru_bucket(Some(idx)) {
                return;
            }
        }
        self.buckets[idx].free.push(buf);
        self.retained_bytes += cap;
    }

    /// Decay half (`ceil(min_free / 2)`) of each bucket's untouched
    /// low-watermark since the last trim, then reset each watermark to the
    /// bucket's current free count. Returns bytes freed.
    pub fn trim_surplus(&mut self) -> usize {
        let mut freed = 0usize;
        for (i, b) in self.buckets.iter_mut().enumerate() {
            if b.min_free > 0 {
                let cap = 1usize << (MIN_SCRATCH_BUCKET_SHIFT + i as u32);
                let evict = b.min_free.div_ceil(2).min(b.free.len());
                let new_len = b.free.len() - evict;
                b.free.truncate(new_len);
                let bytes = evict * cap;
                self.retained_bytes -= bytes;
                freed += bytes;
            }
            b.min_free = b.free.len();
        }
        freed
    }

    /// Drop every cached buffer across all buckets. Returns bytes freed.
    pub fn clear(&mut self) -> usize {
        let freed = self.retained_bytes;
        for b in &mut self.buckets {
            b.free.clear();
            b.min_free = 0;
        }
        self.retained_bytes = 0;
        freed
    }

    /// Check out an RAII [`PooledBuf`] with `len() == len` (contents undefined)
    /// from a `RefCell`-wrapped `ScratchPool`. The buffer returns to the pool
    /// automatically when dropped — even on early `?` returns or cancelled
    /// futures — unless detached via [`PooledBuf::into_inner`].
    pub fn take_pooled<'a>(pool: &'a RefCell<Self>, len: usize) -> PooledBuf<'a> {
        PooledBuf::take(pool, len)
    }

    #[cfg(test)]
    pub(crate) fn free_len(&self) -> usize {
        self.buckets.iter().map(|b| b.free.len()).sum()
    }
}

/// Single-threaded RAII guard owning an [`AlignedBuf`] checked out from a
/// [`ScratchPool`].
///
/// Implements [`Deref`] / [`DerefMut`] to [`AlignedBuf`] and automatically
/// returns the buffer to the pool on [`Drop`] (even across early error returns
/// or dropped futures), unless ownership is moved out with
/// [`Self::into_inner`].
pub struct PooledBuf<'a> {
    buf: Option<AlignedBuf>,
    pool: &'a RefCell<ScratchPool>,
}

impl<'a> PooledBuf<'a> {
    /// Check out a buffer of length `len` (contents undefined) from `pool`.
    pub fn take(pool: &'a RefCell<ScratchPool>, len: usize) -> Self {
        let buf = pool.borrow_mut().get(len);
        Self {
            buf: Some(buf),
            pool,
        }
    }

    /// Wrap an existing [`AlignedBuf`] so it returns to `pool` automatically
    /// on drop (unless detached via [`Self::into_inner`]).
    pub fn from_buf(pool: &'a RefCell<ScratchPool>, buf: AlignedBuf) -> Self {
        Self {
            buf: Some(buf),
            pool,
        }
    }

    /// Detach and return the underlying [`AlignedBuf`] without returning it to
    /// the pool (e.g. to transfer ownership across threads).
    pub fn into_inner(mut self) -> AlignedBuf {
        self.buf.take().expect("PooledBuf already taken")
    }
}

impl Deref for PooledBuf<'_> {
    type Target = AlignedBuf;

    fn deref(&self) -> &AlignedBuf {
        self.buf
            .as_ref()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl DerefMut for PooledBuf<'_> {
    fn deref_mut(&mut self) -> &mut AlignedBuf {
        self.buf
            .as_mut()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl Drop for PooledBuf<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && let Ok(mut pool) = self.pool.try_borrow_mut()
        {
            pool.put(buf);
        }
    }
}

impl fmt::Debug for PooledBuf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PooledBuf").field("buf", &self.buf).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_alignment_and_zeroing() {
        let buf = AlignedBuf::new(5000);
        assert_eq!(buf.as_ptr() as usize % BLOCK_ALIGN, 0);
        assert_eq!(buf.len(), 5000);
        assert_eq!(buf.capacity(), 8192);
        assert!(buf.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn aligned_buf_rw_roundtrip() {
        let mut buf = AlignedBuf::new(4096);
        buf.as_mut_slice()[42] = 0xAB;
        assert_eq!(buf.as_slice()[42], 0xAB);
        buf.zero();
        assert_eq!(buf.as_slice()[42], 0);
    }

    #[test]
    fn buf_pool_reuse() {
        let mut pool = BufPool::new(4096, 2);
        let a = pool.get();
        let b = pool.get();
        let c = pool.get(); // beyond prealloc — freshly allocated
        assert_eq!(a.len(), 4096);
        assert_eq!(c.len(), 4096);
        pool.put(a);
        pool.put(b);
        pool.put(c);
        assert_eq!(pool.get().len(), 4096);
    }

    #[test]
    fn buf_pool_put_respects_max_held_cap() {
        let mut pool = BufPool::with_max_held(4096, 0, 3);
        let burst: Vec<_> = (0..10).map(|_| pool.get()).collect();
        for buf in burst {
            pool.put(buf);
        }
        assert_eq!(pool.free.len(), 3);

        let mut default_pool = BufPool::new(4096, 0);
        let default_burst: Vec<_> = (0..BufPool::DEFAULT_MAX_HELD + 16)
            .map(|_| default_pool.get())
            .collect();
        for buf in default_burst {
            default_pool.put(buf);
        }
        assert_eq!(default_pool.free.len(), BufPool::DEFAULT_MAX_HELD);
    }

    #[test]
    fn pooled_buf_returns_on_drop_and_reuses_allocation() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(64 * 1024));

        // Simulate an early `?` error exit while holding a checked-out buffer.
        let mut first_ptr = std::ptr::null();
        let mut early_err = || -> Result<(), &'static str> {
            let mut buf = ScratchPool::take_pooled(&pool, 8192);
            assert_eq!(buf.len(), 8192);
            assert_eq!(buf.capacity(), 8192);
            buf.as_mut_slice()[0] = 0x5A;
            first_ptr = buf.as_ptr();
            assert_eq!(pool.borrow().free_len(), 0);
            Err("boom")
        };
        assert_eq!(early_err(), Err("boom"));
        assert_eq!(
            pool.borrow().free_len(),
            1,
            "buffer must return to pool on early error drop"
        );
        assert_eq!(pool.borrow().retained_bytes(), 8192);

        // Next checkout in the same 8 KiB size class reuses the exact allocation.
        {
            let reused = ScratchPool::take_pooled(&pool, 5000);
            assert_eq!(reused.as_ptr(), first_ptr);
            assert_eq!(reused.len(), 5000);
            assert_eq!(reused.capacity(), 8192);
            assert_eq!(pool.borrow().free_len(), 0);
            assert_eq!(pool.borrow().retained_bytes(), 0);
        }
        assert_eq!(pool.borrow().free_len(), 1);
        assert_eq!(pool.borrow().retained_bytes(), 8192);
    }

    #[test]
    fn pooled_buf_into_inner_detaches_without_returning() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(64 * 1024));
        let raw = {
            let mut pooled = ScratchPool::take_pooled(&pool, 4096);
            pooled.as_mut_slice()[7] = 0xCC;
            pooled.into_inner()
        };
        assert_eq!(pool.borrow().free_len(), 0);
        assert_eq!(raw.len(), 4096);
        assert_eq!(raw.as_slice()[7], 0xCC);
        drop(raw);
        assert_eq!(pool.borrow().free_len(), 0);
    }

    #[test]
    fn pooled_buf_from_buf_recycles_detached_buffer() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(64 * 1024));
        let raw = ScratchPool::take_pooled(&pool, 8192).into_inner();
        let ptr = raw.as_ptr();
        assert_eq!(pool.borrow().free_len(), 0);

        {
            let wrapped = PooledBuf::from_buf(&pool, raw);
            assert_eq!(wrapped.as_ptr(), ptr);
            assert_eq!(wrapped.len(), 8192);
        }
        assert_eq!(pool.borrow().free_len(), 1);
        let reused = ScratchPool::take_pooled(&pool, 5000);
        assert_eq!(reused.as_ptr(), ptr);
    }

    #[test]
    fn pooled_buf_drop_respects_max_bytes_cap() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(4096));
        {
            let _a = ScratchPool::take_pooled(&pool, 4096);
            let _b = ScratchPool::take_pooled(&pool, 4096);
            assert_eq!(pool.borrow().free_len(), 0);
        }
        assert_eq!(pool.borrow().free_len(), 1);
        assert_eq!(pool.borrow().retained_bytes(), 4096);
    }

    #[test]
    fn scratch_pool_size_class_isolation_and_pow2_rounding() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(4 * 1024 * 1024));
        let big_ptr = {
            let b = ScratchPool::take_pooled(&pool, 512 * 1024);
            assert_eq!(b.capacity(), 512 * 1024);
            b.as_ptr()
        };
        // A 4 KiB request must NOT steal the cached 512 KiB buffer.
        {
            let small = ScratchPool::take_pooled(&pool, 4096);
            assert_ne!(small.as_ptr(), big_ptr);
            assert_eq!(small.capacity(), 4096);
        }
        // A 12 KiB request rounds capacity up to 16 KiB and is reused by 16 KiB.
        let rounded_ptr = {
            let b = ScratchPool::take_pooled(&pool, 12 * 1024);
            assert_eq!(b.len(), 12 * 1024);
            assert_eq!(b.capacity(), 16 * 1024);
            b.as_ptr()
        };
        {
            let exact = ScratchPool::take_pooled(&pool, 16 * 1024);
            assert_eq!(exact.as_ptr(), rounded_ptr);
            assert_eq!(exact.len(), 16 * 1024);
        }
        let retained_before = pool.borrow().retained_bytes();
        // Requests above 1 MiB and non-power-of-two external buffers bypass the pool.
        {
            let huge = ScratchPool::take_pooled(&pool, 2 * 1024 * 1024);
            assert_eq!(huge.len(), 2 * 1024 * 1024);
        }
        {
            let non_pow2 = AlignedBuf::new(12 * 1024);
            assert_eq!(non_pow2.capacity(), 12 * 1024);
            let _wrapped = PooledBuf::from_buf(&pool, non_pow2);
        }
        assert_eq!(pool.borrow().retained_bytes(), retained_before);
    }

    #[test]
    fn scratch_pool_evicts_coldest_bucket_on_byte_cap() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(1024 * 1024));
        // Fill the 512 KiB bucket to the 1 MiB cap (2 buffers).
        {
            let _a = ScratchPool::take_pooled(&pool, 512 * 1024);
            let _b = ScratchPool::take_pooled(&pool, 512 * 1024);
        }
        assert_eq!(pool.borrow().free_len(), 2);
        assert_eq!(pool.borrow().retained_bytes(), 1024 * 1024);

        // Switching to hot 4 KiB buffers evicts one cold 512 KiB buffer instead
        // of dropping the incoming hot 4 KiB buffer.
        let hot_ptr = {
            let h = ScratchPool::take_pooled(&pool, 4096);
            h.as_ptr()
        };
        assert_eq!(pool.borrow().retained_bytes(), 512 * 1024 + 4096);
        assert_eq!(pool.borrow().free_len(), 2);
        let reused = ScratchPool::take_pooled(&pool, 4096);
        assert_eq!(reused.as_ptr(), hot_ptr);
    }

    #[test]
    fn scratch_pool_trim_surplus_decays_unused_buckets_and_preserves_hot_working_set() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(4 * 1024 * 1024));
        // Burst 4 buffers in the 4 KiB bucket and 4 buffers in the 256 KiB bucket.
        {
            let _s: Vec<_> = (0..4)
                .map(|_| ScratchPool::take_pooled(&pool, 4096))
                .collect();
            let _l: Vec<_> = (0..4)
                .map(|_| ScratchPool::take_pooled(&pool, 256 * 1024))
                .collect();
        }
        let initial_bytes = 4 * 4096 + 4 * 256 * 1024;
        assert_eq!(pool.borrow().retained_bytes(), initial_bytes);

        // First trim tick only records the watermark (min_free started at 0).
        assert_eq!(pool.borrow_mut().trim_surplus(), 0);
        assert_eq!(pool.borrow().retained_bytes(), initial_bytes);

        // Keep 2 buffers hot in 4 KiB; leave all 4 buffers idle in 256 KiB.
        {
            let _hot: Vec<_> = (0..2)
                .map(|_| ScratchPool::take_pooled(&pool, 4096))
                .collect();
        }
        // Second trim evicts ceil(2/2)=1 from 4 KiB (keeps 3) and ceil(4/2)=2 from 256 KiB.
        let freed = pool.borrow_mut().trim_surplus();
        assert_eq!(freed, 4096 + 2 * 256 * 1024);
        assert_eq!(pool.borrow().buckets[0].free.len(), 3);
        assert_eq!(pool.borrow().buckets[6].free.len(), 2);

        // Drive idle 256 KiB bucket all the way to 0 while keeping 2 hot 4 KiB buffers.
        for _ in 0..4 {
            let _hot: Vec<_> = (0..2)
                .map(|_| ScratchPool::take_pooled(&pool, 4096))
                .collect();
            drop(_hot);
            pool.borrow_mut().trim_surplus();
        }
        assert_eq!(pool.borrow().buckets[6].free.len(), 0);
        assert!(pool.borrow().buckets[0].free.len() >= 2);

        // `clear()` releases everything remaining.
        let remaining_before_clear = pool.borrow().retained_bytes();
        let cleared = pool.borrow_mut().clear();
        assert_eq!(cleared, remaining_before_clear);
        assert!(cleared > 0);
        assert_eq!(pool.borrow().retained_bytes(), 0);
        assert_eq!(pool.borrow().free_len(), 0);
    }

    #[test]
    fn scratch_pool_set_max_bytes_evicts_excess_immediately() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(2 * 1024 * 1024));
        {
            let _a = ScratchPool::take_pooled(&pool, 256 * 1024);
            let _b = ScratchPool::take_pooled(&pool, 256 * 1024);
            let _c = ScratchPool::take_pooled(&pool, 4096);
        }
        assert_eq!(pool.borrow().retained_bytes(), 512 * 1024 + 4096);
        pool.borrow_mut().set_max_bytes(256 * 1024 + 4096);
        assert!(pool.borrow().retained_bytes() <= 256 * 1024 + 4096);
        // The colder 256 KiB bucket should be evicted before the hotter 4 KiB bucket.
        assert_eq!(pool.borrow().buckets[0].free.len(), 1);
        assert_eq!(pool.borrow().buckets[6].free.len(), 1);
    }

    #[test]
    fn dev_error_display_and_buffer_trait_helpers() {
        assert_eq!(
            DevError::InvalidRange.to_string(),
            "invalid offset/length for device"
        );
        assert_eq!(DevError::Dead.to_string(), "device is dead");
        assert_eq!(
            DevError::Io {
                errno: 5,
                transient: true
            }
            .to_string(),
            "io error (errno 5, transient: true)"
        );

        let mut buf = AlignedBuf::new(0);
        assert!(buf.is_empty());
        buf.set_len(8);
        assert!(!buf.is_empty());
        let slice_mut: &mut [u8] = &mut buf;
        slice_mut[0] = 0x42;
        assert_eq!(buf[0], 0x42);
        let dbg = format!("{buf:?}");
        assert!(dbg.contains("AlignedBuf") && dbg.contains("len: 8"));

        let pool = RefCell::new(ScratchPool::with_max_bytes(16 * 1024));
        let pooled = ScratchPool::take_pooled(&pool, 16);
        let pooled_dbg = format!("{pooled:?}");
        assert!(pooled_dbg.contains("PooledBuf") && pooled_dbg.contains("AlignedBuf"));
    }
}
