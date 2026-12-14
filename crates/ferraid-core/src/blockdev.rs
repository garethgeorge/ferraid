//! The core block-device abstraction all ferraid logic is written against.
//!
//! Implementations: io_uring-backed real devices in `ferraidd` (Linux) and
//! deterministic in-memory `SimDev` in `ferraid-sim` (any host). Core code is
//! generic over `BlockDev` — no trait objects.

use std::alloc::{self, Layout};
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
    /// Allocate a zeroed buffer with `len == capacity == size` (rounded up to
    /// `BLOCK_ALIGN`).
    pub fn new(size: usize) -> Self {
        let cap = size.div_ceil(BLOCK_ALIGN).max(1) * BLOCK_ALIGN;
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
pub struct BufPool {
    buf_size: usize,
    free: Vec<AlignedBuf>,
}

impl BufPool {
    pub fn new(buf_size: usize, prealloc: usize) -> Self {
        let free = (0..prealloc).map(|_| AlignedBuf::new(buf_size)).collect();
        Self { buf_size, free }
    }

    /// Take a buffer (len reset to the pool's buffer size, contents undefined
    /// but initialized).
    pub fn get(&mut self) -> AlignedBuf {
        match self.free.pop() {
            Some(mut buf) => {
                buf.set_len(self.buf_size);
                buf
            }
            None => AlignedBuf::new(self.buf_size),
        }
    }

    pub fn put(&mut self, buf: AlignedBuf) {
        debug_assert_eq!(buf.capacity() % self.buf_size.max(1), 0);
        self.free.push(buf);
    }
}

/// Free-list of VARIABLE-length [`AlignedBuf`]s for a single thread's IO
/// path (the coordinator in production, the SimExecutor in tests). Unlike
/// [`BufPool`] (uniform pages), scratch requests vary with guest IO size:
/// `get(len)` reuses any pooled buffer whose capacity fits (its visible
/// length reset to `len`), else allocates fresh. `put` returns a buffer,
/// dropping it when the pool is full so worst-case held memory stays
/// bounded at `max_held` buffers of the largest sizes seen.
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
    pub fn get(&mut self, len: usize) -> AlignedBuf {
        if let Some(pos) = self.free.iter().position(|b| b.capacity() >= len) {
            let mut buf = self.free.swap_remove(pos);
            buf.set_len(len);
            return buf;
        }
        AlignedBuf::new(len)
    }

    /// Return a buffer to the pool (dropped if the pool is full).
    pub fn put(&mut self, buf: AlignedBuf) {
        if self.free.len() < self.max_held {
            self.free.push(buf);
        }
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
}
