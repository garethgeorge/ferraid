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

/// Free-list of VARIABLE-length [`AlignedBuf`]s for a single thread's IO
/// path (the coordinator in production, the SimExecutor in tests). Unlike
/// `BufPool` (uniform pages), scratch requests vary with guest IO size:
/// internal `get(len)` reuses any pooled buffer whose capacity fits (its visible
/// length reset to `len`), else allocates fresh, and `put` returns a buffer,
/// dropping it when the pool is full so worst-case held memory stays
/// bounded at `max_held` buffers of the largest sizes seen. All callers check
/// out buffers via [`ScratchPool::take_pooled`].
///
/// Contents of a reused buffer are UNDEFINED (not re-zeroed): every consumer
/// must fully overwrite it — a full `read_at`, `read_zero_extended` (which
/// zero-fills its own tail), a `copy_from_slice`, or a parity decode (both
/// codec paths overwrite the whole output shard). Do not hand one to a
/// partial writer.
pub struct ScratchPool {
    free: Vec<AlignedBuf>,
    max_held: usize,
}

impl ScratchPool {
    pub fn new(max_held: usize) -> Self {
        Self {
            free: Vec::new(),
            max_held,
        }
    }

    /// Take a buffer with `len() == len` (contents undefined). Reuses the
    /// first pooled buffer whose capacity fits; the pool stays small
    /// (`max_held`), so the linear scan is cheap.
    fn get(&mut self, len: usize) -> AlignedBuf {
        if let Some(pos) = self.free.iter().position(|b| b.capacity() >= len) {
            let mut buf = self.free.swap_remove(pos);
            buf.set_len(len);
            return buf;
        }
        AlignedBuf::new(len)
    }

    /// Return a buffer to the pool (dropped if the pool is full).
    fn put(&mut self, buf: AlignedBuf) {
        if self.free.len() < self.max_held {
            self.free.push(buf);
        }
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
        self.free.len()
    }

    #[cfg(test)]
    pub(crate) fn max_held(&self) -> usize {
        self.max_held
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
        let pool = RefCell::new(ScratchPool::new(4));

        // Simulate an early `?` error exit while holding a checked-out buffer.
        let mut first_ptr = std::ptr::null();
        let mut early_err = || -> Result<(), &'static str> {
            let mut buf = ScratchPool::take_pooled(&pool, 8192);
            assert_eq!(buf.len(), 8192);
            assert_eq!(buf.capacity(), 8192);
            buf.as_mut_slice()[0] = 0x5A;
            first_ptr = buf.as_ptr();
            assert_eq!(pool.borrow().free.len(), 0);
            Err("boom")
        };
        assert_eq!(early_err(), Err("boom"));
        assert_eq!(
            pool.borrow().free.len(),
            1,
            "buffer must return to pool on early error drop"
        );

        // Next checkout of a smaller/equal size reuses the exact same backing allocation.
        {
            let reused = ScratchPool::take_pooled(&pool, 4096);
            assert_eq!(reused.as_ptr(), first_ptr);
            assert_eq!(reused.len(), 4096);
            assert_eq!(reused.capacity(), 8192);
            assert_eq!(pool.borrow().free.len(), 0);
        }
        assert_eq!(pool.borrow().free.len(), 1);
    }

    #[test]
    fn pooled_buf_into_inner_detaches_without_returning() {
        let pool = RefCell::new(ScratchPool::new(4));
        let raw = {
            let mut pooled = ScratchPool::take_pooled(&pool, 4096);
            pooled.as_mut_slice()[7] = 0xCC;
            pooled.into_inner()
        };
        assert_eq!(pool.borrow().free.len(), 0);
        assert_eq!(raw.len(), 4096);
        assert_eq!(raw.as_slice()[7], 0xCC);
        drop(raw);
        assert_eq!(pool.borrow().free.len(), 0);
    }

    #[test]
    fn pooled_buf_from_buf_recycles_detached_buffer() {
        let pool = RefCell::new(ScratchPool::new(4));
        let raw = ScratchPool::take_pooled(&pool, 8192).into_inner();
        let ptr = raw.as_ptr();
        assert_eq!(pool.borrow().free.len(), 0);

        {
            let wrapped = PooledBuf::from_buf(&pool, raw);
            assert_eq!(wrapped.as_ptr(), ptr);
            assert_eq!(wrapped.len(), 8192);
        }
        assert_eq!(pool.borrow().free.len(), 1);
        let reused = ScratchPool::take_pooled(&pool, 4096);
        assert_eq!(reused.as_ptr(), ptr);
    }

    #[test]
    fn pooled_buf_drop_respects_max_held_cap() {
        let pool = RefCell::new(ScratchPool::new(1));
        {
            let _a = ScratchPool::take_pooled(&pool, 4096);
            let _b = ScratchPool::take_pooled(&pool, 4096);
            assert_eq!(pool.borrow().free.len(), 0);
        }
        assert_eq!(pool.borrow().free.len(), 1);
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

        let pool = RefCell::new(ScratchPool::new(2));
        let pooled = ScratchPool::take_pooled(&pool, 16);
        let pooled_dbg = format!("{pooled:?}");
        assert!(pooled_dbg.contains("PooledBuf") && pooled_dbg.contains("AlignedBuf"));
    }
}
