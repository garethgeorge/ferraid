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

use crate::format::sealed::{Codec, FrameError, PageRole, SealedFrame};
use crate::parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, Parities, ParityCode, ParityError, ShardRole,
    SolveRequest, UpdateRequest,
};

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
    async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> DevResult<()>;

    /// Write all of `buf` at byte offset `off`.
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()>;

    /// Durably persist every previously-completed write (fdatasync semantics).
    async fn flush(&self) -> DevResult<()>;
}

/// Fixed-capacity, `BLOCK_ALIGN`-aligned, heap-allocated byte buffer.
///
/// The allocation never moves or grows, so the pointer handed to io_uring
/// remains valid while an operation is in flight. Memory is zero-initialized
/// on allocation; [`Self::truncate`] and [`Self::resize_zeroed`] only ever
/// expose zeroed or previously-written bytes.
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

    /// Shrink the visible length to `len`. Must be `<= self.len()`.
    pub fn truncate(&mut self, len: usize) {
        assert!(
            len <= self.len,
            "truncate len {len} exceeds current len {}",
            self.len
        );
        self.len = len;
    }

    /// Resize the visible length to `len` (`<= capacity()`), zero-filling
    /// `[old_len..len]` when growing so no uninitialized or stale bytes are
    /// ever exposed.
    pub fn resize_zeroed(&mut self, len: usize) {
        assert!(len <= self.cap, "len {len} exceeds capacity {}", self.cap);
        if len > self.len {
            let old_len = self.len;
            self.len = len;
            self.as_mut_slice()[old_len..len].fill(0);
        } else {
            self.len = len;
        }
    }

    /// Demote this buffer into a write-only [`UnfilledBuf`] for reuse without
    /// re-zeroing.
    pub fn into_unfilled(self) -> UnfilledBuf {
        UnfilledBuf(self)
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

/// Write-only `BLOCK_ALIGN`-aligned buffer whose contents are logically
/// uninitialized / stale and must NOT be read until filled via a total-write
/// method or [`BlockDev::read_at`] (tracked by [`MaybeFilled`]).
///
/// Intentionally exposes NO `Deref`, `DerefMut`, `as_slice()`, `as_ptr()`, or
/// `assume_filled()`.
#[repr(transparent)]
pub struct UnfilledBuf(AlignedBuf);

impl UnfilledBuf {
    /// Allocate a fresh write-only buffer with `len() == size` and backing
    /// `capacity() == size.max(1).next_multiple_of(BLOCK_ALIGN)`.
    pub fn new(size: usize) -> Self {
        Self(AlignedBuf::new(size))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }

    /// Allocation base address (for pointer-identity assertions without
    /// exposing a dereferenceable read pointer).
    pub fn addr(&self) -> usize {
        self.0.as_ptr() as usize
    }

    /// Set the visible write length. Must be `<= capacity()`.
    pub fn set_len(&mut self, len: usize) {
        assert!(
            len <= self.0.cap,
            "len {len} exceeds capacity {}",
            self.0.cap
        );
        self.0.len = len;
    }

    /// Zero-fill all `len()` bytes and promote into an [`AlignedBuf`].
    pub fn fill_zero(mut self) -> AlignedBuf {
        self.0.zero();
        self.0
    }

    /// Copy `src` into all `len()` bytes (`src.len() == self.len()`) and
    /// promote into an [`AlignedBuf`].
    pub fn fill_from_slice(mut self, src: &[u8]) -> AlignedBuf {
        assert_eq!(
            src.len(),
            self.0.len(),
            "fill_from_slice len {} != buf len {}",
            src.len(),
            self.0.len()
        );
        self.0.as_mut_slice().copy_from_slice(src);
        self.0
    }

    /// Mutable pointer for `BlockDev` write-side I/O (`io_uring` `Read` SQEs).
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }

    /// Mutable byte slice strictly for `BlockDev::read_at` implementations
    /// populating the buffer from backing storage. Do not call outside
    /// `BlockDev` implementations to read stale bytes.
    #[doc(hidden)]
    pub fn as_mut_slice_for_io(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

impl fmt::Debug for UnfilledBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnfilledBuf")
            .field("len", &self.0.len)
            .field("cap", &self.0.cap)
            .finish()
    }
}

/// Fixed-address, `BLOCK_ALIGN`-aligned buffer whose contents are guaranteed
/// all-zero by construction (exposes zero `&mut` byte access).
#[repr(transparent)]
pub(crate) struct ZeroedBuf(AlignedBuf);

impl ZeroedBuf {
    pub(crate) fn new(len: usize) -> Self {
        Self(AlignedBuf::new(len))
    }

    pub(crate) fn resize(&mut self, len: usize) {
        self.0.resize_zeroed(len);
    }

    pub(crate) fn as_aligned(&self) -> &AlignedBuf {
        &self.0
    }

    #[cfg(test)]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }
}

enum FillState<M> {
    Unfilled,
    Filled(M),
}

/// Typestate-tracked wrapper around an [`UnfilledBuf`] carrying optional
/// fill metadata `M` (default `()`).
///
/// Every read/write operation that may fail or overwrite the buffer demotes
/// `self` to `Unfilled` strictly BEFORE touching storage and promotes back to
/// `Filled(meta)` strictly on total completion. Intentionally exposes NO
/// `Deref`, `assume_filled()`, `mark_filled*()`, or raw slice escape hatch.
pub struct MaybeFilled<M = ()> {
    buf: UnfilledBuf,
    state: FillState<M>,
}

impl<M> MaybeFilled<M> {
    /// Allocate a fresh unfilled buffer of length `len`.
    pub fn new_unfilled(len: usize) -> Self {
        Self {
            buf: UnfilledBuf::new(len),
            state: FillState::Unfilled,
        }
    }

    /// Wrap an existing [`UnfilledBuf`] in the unfilled state.
    pub fn from_unfilled(buf: UnfilledBuf) -> Self {
        Self {
            buf,
            state: FillState::Unfilled,
        }
    }

    /// Demote an [`AlignedBuf`] to unfilled for reuse without re-zeroing.
    pub fn recycle(buf: AlignedBuf) -> Self {
        Self::from_unfilled(buf.into_unfilled())
    }

    /// Wrap an already-initialized [`AlignedBuf`] in the filled state with `meta`.
    pub fn from_filled_with(buf: AlignedBuf, meta: M) -> Self {
        Self {
            buf: UnfilledBuf(buf),
            state: FillState::Filled(meta),
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Allocation base address (for pointer-identity assertions).
    pub fn addr(&self) -> usize {
        self.buf.addr()
    }

    pub fn is_filled(&self) -> bool {
        matches!(self.state, FillState::Filled(_))
    }

    pub fn as_filled(&self) -> Option<&AlignedBuf> {
        match self.state {
            FillState::Filled(_) => Some(&self.buf.0),
            FillState::Unfilled => None,
        }
    }

    /// Shrink a filled buffer's visible length to `len` (`<= self.len()`),
    /// preserving its filled metadata. Panics if unfilled or `len > self.len()`.
    pub fn truncate_filled(&mut self, len: usize) {
        assert!(
            matches!(self.state, FillState::Filled(_)),
            "truncate_filled called on unfilled MaybeFilled"
        );
        self.buf.0.truncate(len);
    }

    /// Resize a filled buffer to `len` (`<= capacity()`), zero-filling any
    /// grown tail and preserving its filled metadata. Panics if unfilled.
    pub(crate) fn resize_zeroed_filled(&mut self, len: usize) {
        assert!(
            matches!(self.state, FillState::Filled(_)),
            "resize_zeroed_filled called on unfilled MaybeFilled"
        );
        self.buf.0.resize_zeroed(len);
    }

    pub fn filled_meta(&self) -> Option<(&AlignedBuf, &M)> {
        match &self.state {
            FillState::Filled(meta) => Some((&self.buf.0, meta)),
            FillState::Unfilled => None,
        }
    }

    pub fn into_aligned(self) -> Result<AlignedBuf, UnfilledBuf> {
        match self.state {
            FillState::Filled(_) => Ok(self.buf.0),
            FillState::Unfilled => Err(self.buf),
        }
    }

    pub fn into_unfilled(self) -> UnfilledBuf {
        self.buf
    }

    /// Demote to unfilled and resize visible length to `len` (`<= capacity()`).
    pub fn reset_unfilled(&mut self, len: usize) {
        self.state = FillState::Unfilled;
        self.buf.set_len(len);
    }

    /// Demote, resize to `len`, zero-fill every byte, and promote with `meta`.
    pub fn fill_zero_with(&mut self, len: usize, meta: M) -> &mut AlignedBuf {
        self.state = FillState::Unfilled;
        self.buf.set_len(len);
        self.buf.0.zero();
        self.state = FillState::Filled(meta);
        &mut self.buf.0
    }

    /// Demote, resize to `src.len()`, copy `src` completely, and promote with `meta`.
    pub fn fill_from_slice_with(&mut self, src: &[u8], meta: M) -> &mut AlignedBuf {
        self.state = FillState::Unfilled;
        self.buf.set_len(src.len());
        self.buf.0.as_mut_slice().copy_from_slice(src);
        self.state = FillState::Filled(meta);
        &mut self.buf.0
    }

    /// Demote strictly BEFORE calling `dev.read_at`, and promote with `meta`
    /// strictly on `Ok(())`, returning a shared view of the filled buffer.
    pub async fn read_from_with<'a, D: BlockDev>(
        &'a mut self,
        dev: &D,
        off: u64,
        meta: M,
    ) -> DevResult<&'a AlignedBuf> {
        self.state = FillState::Unfilled;
        dev.read_at(off, &mut self.buf).await?;
        self.state = FillState::Filled(meta);
        Ok(&self.buf.0)
    }

    /// Demote and begin a sequential total-fill cursor that only promotes
    /// `self` to `Filled(meta)` when [`FillCursor::finish`] confirms
    /// `written == self.len()`. Dropping early leaves `self` unfilled.
    pub fn start_fill_with(&mut self, meta: M) -> FillCursor<'_, M> {
        self.state = FillState::Unfilled;
        FillCursor {
            target: self,
            written: 0,
            meta,
        }
    }
}

impl MaybeFilled<()> {
    pub fn from_filled(buf: AlignedBuf) -> Self {
        Self::from_filled_with(buf, ())
    }

    pub fn fill_zero(&mut self, len: usize) -> &mut AlignedBuf {
        self.fill_zero_with(len, ())
    }

    pub fn fill_from_slice(&mut self, src: &[u8]) -> &mut AlignedBuf {
        self.fill_from_slice_with(src, ())
    }

    pub fn read_from<'a, D: BlockDev>(
        &'a mut self,
        dev: &D,
        off: u64,
    ) -> impl std::future::Future<Output = DevResult<&'a AlignedBuf>> {
        self.read_from_with(dev, off, ())
    }

    pub fn start_fill(&mut self) -> FillCursor<'_, ()> {
        self.start_fill_with(())
    }
}

impl<M> AsRef<MaybeFilled<M>> for MaybeFilled<M> {
    #[inline]
    fn as_ref(&self) -> &MaybeFilled<M> {
        self
    }
}

impl<M> AsMut<MaybeFilled<M>> for MaybeFilled<M> {
    #[inline]
    fn as_mut(&mut self) -> &mut MaybeFilled<M> {
        self
    }
}

impl<M: fmt::Debug> fmt::Debug for MaybeFilled<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut ds = f.debug_struct("MaybeFilled");
        ds.field("len", &self.buf.len())
            .field("cap", &self.buf.capacity());
        match &self.state {
            FillState::Unfilled => ds.field("state", &"Unfilled"),
            FillState::Filled(meta) => ds.field("state", &meta),
        };
        ds.finish()
    }
}

/// Sequential writer returned by [`MaybeFilled::start_fill_with`].
///
/// The target buffer stays `Unfilled` until [`Self::finish`] asserts that
/// every byte was written; dropping the cursor early (e.g. on `?` error)
/// leaves the target `Unfilled`.
pub struct FillCursor<'a, M = ()> {
    target: &'a mut MaybeFilled<M>,
    written: usize,
    meta: M,
}

impl<'a, M> FillCursor<'a, M> {
    /// Append `src` at the current write position, panicking if it would
    /// exceed `target.len()`.
    pub fn write_next(&mut self, src: &[u8]) {
        let end = self
            .written
            .checked_add(src.len())
            .expect("FillCursor offset overflow");
        let target_len = self.target.buf.len();
        assert!(
            end <= target_len,
            "FillCursor write [{}, {end}) exceeds target len {target_len}",
            self.written
        );
        self.target.buf.0.as_mut_slice()[self.written..end].copy_from_slice(src);
        self.written = end;
    }

    /// Promote the target [`MaybeFilled`] to `Filled(meta)` iff every byte was
    /// written (`self.written == target.len()`), returning a shared view.
    pub fn finish(self) -> &'a AlignedBuf {
        let target_len = self.target.buf.len();
        assert_eq!(
            self.written, target_len,
            "FillCursor finished short: wrote {} of {target_len} bytes",
            self.written
        );
        self.target.state = FillState::Filled(self.meta);
        &self.target.buf.0
    }
}

/// Role of a shard buffer passed to [`parity_solve_into`].
#[derive(Default)]
pub(crate) enum BufRole<'a, M = ()> {
    /// Surviving shard read as input.
    Input(&'a [u8]),
    /// Output buffer demoted to `Unfilled` before solving and promoted to
    /// `Filled(M)` strictly on `Ok(())`.
    Output(&'a mut MaybeFilled<M>, M),
    /// Shard omitted from this solve.
    #[default]
    Absent,
}

/// Fast-path stack buffer capacity for common (`<= 16`-disk) arrays.
const FAST_DATA_DISKS: usize = 16;

/// Transactional parity-solve bridge into [`MaybeFilled`] output buffers.
///
/// Demotes every `Output` buffer to `Unfilled` strictly before validation or
/// calling [`ParityCode::solve`], and promotes every `Output` buffer to
/// `Filled(M)` strictly on `Ok(())`. Returns
/// [`ParityError::UnsupportedShardCount`] (without panicking) if `data.len()`
/// exceeds [`MAX_DATA_DISKS`]. Zero heap allocations.
pub(crate) fn parity_solve_into<'d, 'p, M: Copy>(
    code: &ParityCode,
    data: &mut [DataShard<BufRole<'d, M>>],
    mut parity: Parities<BufRole<'p, M>>,
) -> Result<(), ParityError> {
    // Demote ALL outputs strictly before any length check or solve call.
    for d in data.iter_mut() {
        if let BufRole::Output(mf, _) = &mut d.role {
            mf.state = FillState::Unfilled;
        }
    }
    let mut num_parity = 0usize;
    for (_, role) in parity.iter_mut() {
        if !matches!(role, BufRole::Absent) {
            num_parity += 1;
        }
        if let BufRole::Output(mf, _) = role {
            mf.state = FillState::Unfilled;
        }
    }
    if data.len() > MAX_DATA_DISKS {
        return Err(ParityError::UnsupportedShardCount {
            num_data: data.len(),
            num_parity,
        });
    }

    let res = if data.len() <= FAST_DATA_DISKS {
        parity_solve_with_cap::<FAST_DATA_DISKS, M>(code, data, &mut parity)
    } else {
        parity_solve_wide(code, data, &mut parity)
    };
    if res.is_ok() {
        for d in data.iter_mut() {
            if let BufRole::Output(mf, meta) = &mut d.role {
                mf.state = FillState::Filled(*meta);
            }
        }
        for (_, role) in parity.iter_mut() {
            if let BufRole::Output(mf, meta) = role {
                mf.state = FillState::Filled(*meta);
            }
        }
    }
    res
}

#[inline(never)]
fn parity_solve_wide<M: Copy>(
    code: &ParityCode,
    data: &mut [DataShard<BufRole<'_, M>>],
    parity: &mut Parities<BufRole<'_, M>>,
) -> Result<(), ParityError> {
    parity_solve_with_cap::<MAX_DATA_DISKS, M>(code, data, parity)
}

#[inline(always)]
fn parity_solve_with_cap<const CAP: usize, M: Copy>(
    code: &ParityCode,
    data: &mut [DataShard<BufRole<'_, M>>],
    parity: &mut Parities<BufRole<'_, M>>,
) -> Result<(), ParityError> {
    fn map_role<'r, 'b, M>(role: &'r mut BufRole<'b, M>) -> ShardRole<'r> {
        match role {
            BufRole::Input(bytes) => ShardRole::Input(bytes),
            BufRole::Output(mf, _) => ShardRole::Output(mf.buf.0.as_mut_slice()),
            BufRole::Absent => ShardRole::Absent,
        }
    }
    let n = data.len();
    let mut d_roles = [const { DataShard::new(DataSlot::ZERO, ShardRole::Absent) }; CAP];
    for (dst, src) in d_roles[..n].iter_mut().zip(data.iter_mut()) {
        *dst = DataShard::new(src.slot, map_role(&mut src.role));
    }
    let p_roles = Parities {
        p: map_role(&mut parity.p),
        q: map_role(&mut parity.q),
        r: map_role(&mut parity.r),
    };
    code.solve(SolveRequest {
        data: &mut d_roles[..n],
        parity: p_roles,
    })
}

/// Transactional in-place parity delta update bridge over [`MaybeFilled`].
///
/// Asserts every `Some` parity target is currently `Filled`, demotes all `Some`
/// targets to `Unfilled` strictly before calling [`ParityCode::update`] (keeping
/// `old` immutable), and promotes every `Some` target to `Filled(new_meta)`
/// strictly on `Ok(())` (leaving all `Some` targets `Unfilled` on `Err` or
/// unwind).
pub(crate) fn parity_update_in_place<M: Copy>(
    code: &ParityCode,
    slot: DataSlot,
    old: &[u8],
    new: &[u8],
    mut parity: Parities<Option<(&mut MaybeFilled<M>, M)>>,
) -> Result<(), ParityError> {
    for (_, entry) in parity.iter_mut() {
        if let Some((mf, _)) = entry {
            assert!(
                matches!(mf.state, FillState::Filled(_)),
                "parity_update_in_place target must be filled"
            );
            mf.state = FillState::Unfilled;
        }
    }
    let targets = Parities {
        p: parity.p.as_mut().map(|(mf, _)| mf.buf.0.as_mut_slice()),
        q: parity.q.as_mut().map(|(mf, _)| mf.buf.0.as_mut_slice()),
        r: parity.r.as_mut().map(|(mf, _)| mf.buf.0.as_mut_slice()),
    };
    let res = code.update(UpdateRequest {
        slot,
        old,
        new,
        parity: targets,
    });
    if res.is_ok() {
        for (_, entry) in parity.iter_mut() {
            if let Some((mf, new_meta)) = entry {
                mf.state = FillState::Filled(*new_meta);
            }
        }
    }
    res
}

/// Transactional sealed-page encoder into a write-only [`UnfilledBuf`].
///
/// Encodes directly into `buf` with zero extra memset, truncates to the exact
/// 4 KiB-aligned frame length written, and promotes to [`AlignedBuf`] strictly
/// on `Ok(())`.
pub(crate) fn encode_sealed_page<C: Codec>(
    mut buf: UnfilledBuf,
    role: PageRole,
    val: &C::Value,
) -> Result<AlignedBuf, FrameError<C::Error>> {
    let aligned_len = SealedFrame::encode_into_aligned::<C>(role, val, buf.0.as_mut_slice())?;
    buf.0.truncate(aligned_len);
    Ok(buf.0)
}

/// Free-list of uniform-capacity write-only [`UnfilledBuf`]s for a single
/// thread's IO path. Not thread-safe by design — each IO thread owns its own
/// pool. Excess buffers returned during a burst beyond `max_held` are dropped
/// so retained memory stays bounded.
pub(crate) struct BufPool {
    buf_size: usize,
    max_held: usize,
    free: Vec<UnfilledBuf>,
}

impl BufPool {
    const DEFAULT_MAX_HELD: usize = 64;

    pub(crate) fn new(buf_size: usize, prealloc: usize) -> Self {
        Self::with_max_held(buf_size, prealloc, prealloc.max(Self::DEFAULT_MAX_HELD))
    }

    pub(crate) fn with_max_held(buf_size: usize, prealloc: usize, max_held: usize) -> Self {
        let free = (0..prealloc).map(|_| UnfilledBuf::new(buf_size)).collect();
        Self {
            buf_size,
            max_held,
            free,
        }
    }

    /// Take a uniform-size write-only buffer from the free-list.
    pub(crate) fn get(&mut self) -> UnfilledBuf {
        match self.free.pop() {
            Some(mut buf) => {
                buf.set_len(self.buf_size);
                buf
            }
            None => UnfilledBuf::new(self.buf_size),
        }
    }

    pub(crate) fn put(&mut self, buf: AlignedBuf) {
        debug_assert_eq!(buf.capacity() % self.buf_size.max(1), 0);
        if self.free.len() < self.max_held {
            self.free.push(buf.into_unfilled());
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
    free: Vec<UnfilledBuf>,
    min_free: usize,
    last_use_seq: u64,
}

/// Power-of-two size-bucketed free-list of VARIABLE-length [`UnfilledBuf`]s for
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
/// Reused buffers are returned as write-only [`UnfilledBuf`]s (or unfilled
/// [`MaybeFilled`] inside [`PooledBuf`]), forcing every consumer to populate
/// every byte before reading them.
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

    /// Take a write-only [`UnfilledBuf`] with `len() == len` (contents undefined).
    pub fn take_unfilled(&mut self, len: usize) -> UnfilledBuf {
        let Some((idx, cap)) = Self::bucket_for_len(len) else {
            return UnfilledBuf::new(len);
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
        let mut buf = UnfilledBuf::new(cap);
        buf.set_len(len);
        buf
    }

    /// Return a write-only [`UnfilledBuf`] to its power-of-two bucket, evicting
    /// from the coldest other bucket on byte-budget overflow (or dropping `buf`
    /// if none exists).
    pub fn put_unfilled(&mut self, buf: UnfilledBuf) {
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

    /// Check out an unfilled RAII [`PooledBuf`] with `len() == len` from a
    /// `RefCell`-wrapped `ScratchPool`. The buffer returns to the pool as an
    /// [`UnfilledBuf`] automatically when dropped — even on early `?` returns
    /// or cancelled futures — unless detached via [`PooledBuf::into_inner`].
    pub fn take_pooled<'a>(pool: &'a RefCell<Self>, len: usize) -> PooledBuf<'a> {
        PooledBuf::take(pool, len)
    }

    #[cfg(test)]
    pub(crate) fn free_len(&self) -> usize {
        self.buckets.iter().map(|b| b.free.len()).sum()
    }
}

/// Single-threaded RAII guard owning a [`MaybeFilled<M>`] checked out from a
/// [`ScratchPool`].
///
/// Implements [`Deref`] / [`DerefMut`] to [`MaybeFilled<M>`] and automatically
/// demotes and returns the backing [`UnfilledBuf`] to the pool on [`Drop`]
/// (even across early error returns or dropped futures), unless ownership is
/// moved out with [`Self::into_inner`].
pub struct PooledBuf<'a, M = ()> {
    buf: Option<MaybeFilled<M>>,
    pool: &'a RefCell<ScratchPool>,
}

impl<'a, M> PooledBuf<'a, M> {
    /// Check out an unfilled buffer of length `len` from `pool`.
    pub fn take(pool: &'a RefCell<ScratchPool>, len: usize) -> Self {
        let buf = pool.borrow_mut().take_unfilled(len);
        Self {
            buf: Some(MaybeFilled::from_unfilled(buf)),
            pool,
        }
    }

    /// Wrap an existing [`MaybeFilled<M>`] so its backing buffer returns to
    /// `pool` automatically on drop.
    pub fn from_maybe_filled(pool: &'a RefCell<ScratchPool>, buf: MaybeFilled<M>) -> Self {
        Self {
            buf: Some(buf),
            pool,
        }
    }

    /// Wrap an existing [`AlignedBuf`] tagged with `meta` so it returns to
    /// `pool` automatically on drop.
    pub fn from_filled_with(pool: &'a RefCell<ScratchPool>, buf: AlignedBuf, meta: M) -> Self {
        Self {
            buf: Some(MaybeFilled::from_filled_with(buf, meta)),
            pool,
        }
    }

    /// Detach and return the underlying [`MaybeFilled<M>`] without returning
    /// it to the pool (e.g. to transfer ownership across threads).
    pub fn into_inner(mut self) -> MaybeFilled<M> {
        self.buf.take().expect("PooledBuf already taken")
    }
}

impl<'a> PooledBuf<'a, ()> {
    /// Wrap an existing [`AlignedBuf`] so it returns to `pool` automatically
    /// on drop.
    pub fn from_filled(pool: &'a RefCell<ScratchPool>, buf: AlignedBuf) -> Self {
        Self::from_filled_with(pool, buf, ())
    }
}

impl<M> AsRef<MaybeFilled<M>> for PooledBuf<'_, M> {
    #[inline]
    fn as_ref(&self) -> &MaybeFilled<M> {
        self.buf
            .as_ref()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl<M> AsMut<MaybeFilled<M>> for PooledBuf<'_, M> {
    #[inline]
    fn as_mut(&mut self) -> &mut MaybeFilled<M> {
        self.buf
            .as_mut()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl<M> Deref for PooledBuf<'_, M> {
    type Target = MaybeFilled<M>;

    fn deref(&self) -> &MaybeFilled<M> {
        self.buf
            .as_ref()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl<M> DerefMut for PooledBuf<'_, M> {
    fn deref_mut(&mut self) -> &mut MaybeFilled<M> {
        self.buf
            .as_mut()
            .expect("PooledBuf accessed after into_inner")
    }
}

impl<M> Drop for PooledBuf<'_, M> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && let Ok(mut pool) = self.pool.try_borrow_mut()
        {
            pool.put_unfilled(buf.into_unfilled());
        }
    }
}

impl<M: fmt::Debug> fmt::Debug for PooledBuf<'_, M> {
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
        pool.put(a.fill_zero());
        pool.put(b.fill_zero());
        pool.put(c.fill_zero());
        assert_eq!(pool.get().len(), 4096);
    }

    #[test]
    fn buf_pool_put_respects_max_held_cap() {
        let mut pool = BufPool::with_max_held(4096, 0, 3);
        let burst: Vec<_> = (0..10).map(|_| pool.get()).collect();
        for buf in burst {
            pool.put(buf.fill_zero());
        }
        assert_eq!(pool.free.len(), 3);

        let mut default_pool = BufPool::new(4096, 0);
        let default_burst: Vec<_> = (0..BufPool::DEFAULT_MAX_HELD + 16)
            .map(|_| default_pool.get())
            .collect();
        for buf in default_burst {
            default_pool.put(buf.fill_zero());
        }
        assert_eq!(default_pool.free.len(), BufPool::DEFAULT_MAX_HELD);
    }

    #[test]
    fn buf_pool_and_encode_sealed_page_roundtrip() {
        use crate::format::sealed::{Cbor, PAGE_SIZE, PageRole, SealedFrame};
        use serde::{Deserialize, Serialize};

        #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct Msg {
            seq: u64,
            tag: String,
        }

        let mut pool = BufPool::new(PAGE_SIZE, 1);
        let buf = pool.get();
        let addr = buf.addr();
        let msg = Msg {
            seq: 7,
            tag: "ok".into(),
        };
        let encoded =
            encode_sealed_page::<Cbor<Msg>>(buf, PageRole::Config, &msg).expect("encode ok");
        assert_eq!(encoded.as_ptr() as usize, addr);
        assert_eq!(encoded.len(), PAGE_SIZE);
        let decoded =
            SealedFrame::decode_aligned::<Cbor<Msg>>(PageRole::Config, &encoded, PAGE_SIZE)
                .expect("decode ok");
        assert_eq!(decoded, msg);

        pool.put(encoded);
        let reused = pool.get();
        assert_eq!(reused.addr(), addr);
        let huge = Msg {
            seq: 8,
            tag: "x".repeat(PAGE_SIZE),
        };
        assert!(encode_sealed_page::<Cbor<Msg>>(reused, PageRole::Config, &huge).is_err());
    }

    #[test]
    fn pooled_buf_returns_on_drop_and_reuses_allocation() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(64 * 1024));

        // Simulate an early `?` error exit while holding a checked-out buffer.
        let mut first_addr = 0usize;
        let mut early_err = || -> Result<(), &'static str> {
            let mut buf = ScratchPool::take_pooled(&pool, 8192);
            assert_eq!(buf.len(), 8192);
            assert_eq!(buf.capacity(), 8192);
            assert!(!buf.is_filled());
            buf.fill_zero(8192)[0] = 0x5A;
            first_addr = buf.addr();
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

        // Next checkout in the same 8 KiB size class reuses the exact allocation
        // in the unfilled state.
        {
            let reused = ScratchPool::take_pooled(&pool, 5000);
            assert_eq!(reused.addr(), first_addr);
            assert_eq!(reused.len(), 5000);
            assert_eq!(reused.capacity(), 8192);
            assert!(!reused.is_filled());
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
            pooled.fill_zero(4096)[7] = 0xCC;
            pooled.into_inner()
        };
        assert_eq!(pool.borrow().free_len(), 0);
        assert_eq!(raw.len(), 4096);
        let filled = raw.into_aligned().expect("filled buffer");
        assert_eq!(filled.as_slice()[7], 0xCC);
        drop(filled);
        assert_eq!(pool.borrow().free_len(), 0);
    }

    #[test]
    fn pooled_buf_from_filled_recycles_detached_buffer() {
        let pool = RefCell::new(ScratchPool::with_max_bytes(64 * 1024));
        let raw = ScratchPool::take_pooled(&pool, 8192)
            .into_inner()
            .into_unfilled()
            .fill_zero();
        let addr = raw.as_ptr() as usize;
        assert_eq!(pool.borrow().free_len(), 0);

        {
            let wrapped = PooledBuf::from_filled(&pool, raw);
            assert_eq!(wrapped.addr(), addr);
            assert_eq!(wrapped.len(), 8192);
            assert!(wrapped.is_filled());
        }
        assert_eq!(pool.borrow().free_len(), 1);
        let reused = ScratchPool::take_pooled(&pool, 5000);
        assert_eq!(reused.addr(), addr);
        assert!(!reused.is_filled());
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
        let big_addr = {
            let b = ScratchPool::take_pooled(&pool, 512 * 1024);
            assert_eq!(b.capacity(), 512 * 1024);
            b.addr()
        };
        // A 4 KiB request must NOT steal the cached 512 KiB buffer.
        {
            let small = ScratchPool::take_pooled(&pool, 4096);
            assert_ne!(small.addr(), big_addr);
            assert_eq!(small.capacity(), 4096);
        }
        // A 12 KiB request rounds capacity up to 16 KiB and is reused by 16 KiB.
        let rounded_addr = {
            let b = ScratchPool::take_pooled(&pool, 12 * 1024);
            assert_eq!(b.len(), 12 * 1024);
            assert_eq!(b.capacity(), 16 * 1024);
            b.addr()
        };
        {
            let exact = ScratchPool::take_pooled(&pool, 16 * 1024);
            assert_eq!(exact.addr(), rounded_addr);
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
            let _wrapped = PooledBuf::from_filled(&pool, non_pow2);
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
        let hot_addr = {
            let h = ScratchPool::take_pooled(&pool, 4096);
            h.addr()
        };
        assert_eq!(pool.borrow().retained_bytes(), 512 * 1024 + 4096);
        assert_eq!(pool.borrow().free_len(), 2);
        let reused = ScratchPool::take_pooled(&pool, 4096);
        assert_eq!(reused.addr(), hot_addr);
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
        buf.resize_zeroed(8);
        assert!(!buf.is_empty());
        let slice_mut: &mut [u8] = &mut buf;
        slice_mut[0] = 0x42;
        assert_eq!(buf[0], 0x42);
        let dbg = format!("{buf:?}");
        assert!(dbg.contains("AlignedBuf") && dbg.contains("len: 8"));

        let pool = RefCell::new(ScratchPool::with_max_bytes(16 * 1024));
        let pooled = ScratchPool::take_pooled(&pool, 16);
        let pooled_dbg = format!("{pooled:?}");
        assert!(pooled_dbg.contains("PooledBuf") && pooled_dbg.contains("MaybeFilled"));
    }

    #[test]
    fn buffer_sizes_and_niche_layout() {
        use crate::disk::shard::ShardMeta;

        assert_eq!(std::mem::size_of::<AlignedBuf>(), 24);
        assert_eq!(std::mem::size_of::<UnfilledBuf>(), 24);
        assert_eq!(std::mem::size_of::<MaybeFilled>(), 32);
        assert_eq!(std::mem::size_of::<Option<MaybeFilled>>(), 32);
        assert_eq!(std::mem::size_of::<PooledBuf<'_>>(), 40);
        assert_eq!(std::mem::size_of::<MaybeFilled<ShardMeta>>(), 40);
        assert_eq!(std::mem::size_of::<Option<MaybeFilled<ShardMeta>>>(), 40);
        assert_eq!(std::mem::size_of::<PooledBuf<'_, ShardMeta>>(), 48);
    }

    #[test]
    fn aligned_buf_truncate_resize_zeroed_and_into_unfilled() {
        let mut buf = AlignedBuf::new(8192);
        buf.as_mut_slice().fill(0xAA);
        buf.truncate(4096);
        assert_eq!(buf.len(), 4096);
        assert!(buf.as_slice().iter().all(|&b| b == 0xAA));

        buf.resize_zeroed(8192);
        assert_eq!(buf.len(), 8192);
        assert!(buf.as_slice()[..4096].iter().all(|&b| b == 0xAA));
        assert!(buf.as_slice()[4096..].iter().all(|&b| b == 0));

        let un = buf.into_unfilled();
        assert_eq!(un.len(), 8192);
        assert_eq!(un.capacity(), 8192);
        let zeroed = un.fill_zero();
        assert!(zeroed.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn zeroed_buf_resize_preserves_zeros() {
        let mut z = ZeroedBuf::new(4096);
        assert_eq!(z.as_aligned().len(), 4096);
        assert!(z.as_aligned().as_slice().iter().all(|&b| b == 0));
        z.resize(1024);
        assert_eq!(z.as_aligned().len(), 1024);
        assert!(z.as_aligned().as_slice().iter().all(|&b| b == 0));
        z.resize(4096);
        assert_eq!(z.as_aligned().len(), 4096);
        assert!(z.as_aligned().as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn unfilled_buf_fill_from_slice_and_reuse() {
        let un = UnfilledBuf::new(4096);
        let src = vec![0x5C; 4096];
        let filled = un.fill_from_slice(&src);
        assert_eq!(filled.as_slice(), &src[..]);

        let mut reused = filled.into_unfilled();
        reused.set_len(512);
        let filled_small = reused.fill_from_slice(&src[..512]);
        assert_eq!(filled_small.len(), 512);
        assert_eq!(filled_small.as_slice(), &src[..512]);
    }

    #[test]
    fn maybe_filled_demotes_on_read_error_and_supports_tagged_metadata() {
        use crate::test_support::{MemDev, block_on};

        let dev = MemDev::with_align(8192, 4096);
        let mut payload = AlignedBuf::new(4096);
        payload.as_mut_slice().fill(0x33);
        block_on(dev.write_at(0, &payload)).unwrap();

        let mut mf = MaybeFilled::new_unfilled(4096);
        assert!(!mf.is_filled());
        assert!(mf.as_filled().is_none());

        block_on(mf.read_from_with(&dev, 0, 7u32)).unwrap();
        assert_eq!(mf.filled_meta().map(|(b, &m)| (b[0], m)), Some((0x33, 7)));

        dev.fail_read.set(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let err = block_on(mf.read_from_with(&dev, 0, 8u32)).unwrap_err();
        assert!(err.is_fatal());
        assert!(!mf.is_filled());
        assert!(mf.filled_meta().is_none());
        assert!(mf.as_filled().is_none());

        // Tagged ScratchPool checkout preserves metadata type across fills.
        let pool = RefCell::new(ScratchPool::with_max_bytes(16 * 1024));
        let mut tagged: PooledBuf<'_, u64> = PooledBuf::take(&pool, 4096);
        tagged.fill_from_slice_with(&[0x77; 4096], 99);
        assert_eq!(
            tagged.filled_meta().map(|(b, &m)| (b[0], m)),
            Some((0x77, 99))
        );
    }

    #[test]
    fn fill_cursor_rejects_partial_write_and_leaves_unfilled() {
        let mut mf = MaybeFilled::new_unfilled(4096);
        mf.fill_zero(4096);
        assert!(mf.is_filled());

        // Dropping a cursor before writing all bytes leaves target unfilled.
        {
            let mut cur = mf.start_fill();
            cur.write_next(&[0x11; 1024]);
        }
        assert!(!mf.is_filled());
        assert!(mf.as_filled().is_none());

        // Calling finish() short panics and still leaves target unfilled.
        let short_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut cur = mf.start_fill();
            cur.write_next(&[0x22; 2048]);
            cur.finish();
        }));
        assert!(short_res.is_err());
        assert!(!mf.is_filled());

        // Completing every byte promotes to filled and returns shared view.
        let mut cur = mf.start_fill();
        cur.write_next(&[0x44; 1500]);
        cur.write_next(&[0x55; 2596]);
        let filled = cur.finish();
        assert!(filled.as_slice()[..1500].iter().all(|&b| b == 0x44));
        assert!(filled.as_slice()[1500..].iter().all(|&b| b == 0x55));
    }

    #[test]
    fn parity_update_in_place_demotes_on_error_and_commits_meta_atomically() {
        use crate::parity::{DataSlot, Parities, ParityCode};

        let slot0 = DataSlot::new(0).unwrap();
        let code = ParityCode::new(2, 2).unwrap();
        let mut p = MaybeFilled::new_unfilled(4096);
        let mut q = MaybeFilled::new_unfilled(4096);
        p.fill_zero_with(4096, 1u8);
        q.fill_zero_with(4096, 1u8);

        // Mismatched `old`/`new` lengths return Err and demote all Some outputs.
        let err = parity_update_in_place(
            &code,
            slot0,
            &[0x11; 4096],
            &[0x22; 2048],
            Parities {
                p: Some((&mut p, 2u8)),
                q: Some((&mut q, 2u8)),
                r: None,
            },
        )
        .unwrap_err();
        let _ = err;
        assert!(!p.is_filled());
        assert!(!q.is_filled());

        // Refill and succeed: metadata transitions atomically to `2u8`.
        p.fill_zero_with(4096, 1u8);
        q.fill_zero_with(4096, 1u8);
        let new = [0x22; 4096];
        parity_update_in_place(
            &code,
            slot0,
            &[0x11; 4096],
            &new,
            Parities {
                p: Some((&mut p, 2u8)),
                q: Some((&mut q, 2u8)),
                r: None,
            },
        )
        .unwrap();
        assert_eq!(p.filled_meta().map(|(_, &m)| m), Some(2u8));
        assert_eq!(q.filled_meta().map(|(_, &m)| m), Some(2u8));
        assert!(p.as_filled().unwrap().as_slice().iter().all(|&b| b == 0x33));
    }

    #[test]
    fn parity_bridges_demote_outputs_on_error() {
        use crate::parity::{DataSlot, Parities, ParityCode};

        let slot0 = DataSlot::new(0).unwrap();
        let slot1 = DataSlot::new(1).unwrap();
        let code = ParityCode::new(2, 1).unwrap();

        let mut p_out = MaybeFilled::new_unfilled(4096);
        p_out.fill_zero(4096);
        assert!(p_out.is_filled());

        // Mismatched data shard lengths cause ParityCode::solve to fail;
        // output buffer must be demoted to Unfilled.
        let bad_d0 = [0xAAu8; 4096];
        let bad_d1 = [0xBBu8; 2048];
        let err = parity_solve_into(
            &code,
            &mut [
                DataShard::new(slot0, BufRole::Input(&bad_d0)),
                DataShard::new(slot1, BufRole::Input(&bad_d1)),
            ],
            Parities {
                p: BufRole::Output(&mut p_out, ()),
                q: BufRole::Absent,
                r: BufRole::Absent,
            },
        )
        .unwrap_err();
        let _ = err;
        assert!(!p_out.is_filled());

        // Successful encode promotes output to Filled.
        let ok_d1 = [0xBBu8; 4096];
        parity_solve_into(
            &code,
            &mut [
                DataShard::new(slot0, BufRole::Input(&bad_d0)),
                DataShard::new(slot1, BufRole::Input(&ok_d1)),
            ],
            Parities {
                p: BufRole::Output(&mut p_out, ()),
                q: BufRole::Absent,
                r: BufRole::Absent,
            },
        )
        .unwrap();
        assert!(p_out.is_filled());

        // Failing reconstruct (insufficient present shards) demotes target.
        let mut rec = MaybeFilled::new_unfilled(4096);
        rec.fill_zero(4096);
        assert!(rec.is_filled());
        assert!(
            parity_solve_into(
                &code,
                &mut [
                    DataShard::new(slot0, BufRole::Input(&bad_d0)),
                    DataShard::new(slot1, BufRole::Output(&mut rec, ())),
                ],
                Parities::default(),
            )
            .is_err()
        );
        assert!(!rec.is_filled());

        // Valid reconstruct restores exact bytes and promotes target.
        let p_bytes = p_out.as_filled().unwrap().as_slice().to_vec();
        parity_solve_into(
            &code,
            &mut [
                DataShard::new(slot0, BufRole::Input(&bad_d0)),
                DataShard::new(slot1, BufRole::Output(&mut rec, ())),
            ],
            Parities {
                p: BufRole::Input(&p_bytes),
                q: BufRole::Absent,
                r: BufRole::Absent,
            },
        )
        .unwrap();
        assert_eq!(rec.as_filled().unwrap().as_slice(), &ok_d1[..]);
    }

    #[test]
    fn parity_solve_into_rejects_oversized_data_after_demoting_outputs() {
        use crate::parity::{DataSlot, Parities, ParityCode, ParityError};

        let code = ParityCode::new(2, 1).unwrap();
        let mut d_out = MaybeFilled::new_unfilled(4096);
        d_out.fill_zero(4096);
        let mut p_out = MaybeFilled::new_unfilled(4096);
        p_out.fill_zero(4096);
        assert!(d_out.is_filled());
        assert!(p_out.is_filled());

        let mut data: Vec<DataShard<BufRole<'_>>> = (0..=MAX_DATA_DISKS)
            .map(|_| DataShard::new(DataSlot::ZERO, BufRole::Absent))
            .collect();
        data[0] = DataShard::new(DataSlot::ZERO, BufRole::Output(&mut d_out, ()));
        let err = parity_solve_into(
            &code,
            &mut data,
            Parities {
                p: BufRole::Output(&mut p_out, ()),
                q: BufRole::Absent,
                r: BufRole::Absent,
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            ParityError::UnsupportedShardCount {
                num_data: MAX_DATA_DISKS + 1,
                num_parity: 1,
            }
        );
        assert!(!d_out.is_filled());
        assert!(!p_out.is_filled());
    }
}
