//! Shared in-memory [`BlockDev`] mock and single-thread executor helper for
//! `ferraid-core` unit tests.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::format::sealed::PAGE_SIZE;

/// Drive a `ferraid-core` future to completion in unit tests.
pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    smol::block_on(fut)
}

/// Poll a pinned future exactly once with a no-op waker.
pub(crate) fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
    let mut cx = Context::from_waker(Waker::noop());
    fut.poll(&mut cx)
}

/// Shared, cheap-cloneable in-memory [`BlockDev`] for `ferraid-core` unit tests.
#[derive(Clone)]
pub(crate) struct MemDev {
    pub data: Rc<RefCell<Vec<u8>>>,
    pub align: u32,
    pub flushes: Rc<Cell<u64>>,
    pub fail_read: Rc<Cell<Option<DevError>>>,
    pub fail_write: Rc<Cell<Option<DevError>>>,
    pub fail_flush: Rc<Cell<Option<DevError>>>,
    pub fail_flush_skip: Rc<Cell<u32>>,
}

impl MemDev {
    /// Create a zeroed `len`-byte device with 512-byte IO alignment.
    pub fn new(len: usize) -> Self {
        Self::with_align(len, 512)
    }

    /// Create a zeroed `len`-byte device with explicit IO alignment.
    pub fn with_align(len: usize, align: u32) -> Self {
        assert!(align > 0 && len.is_multiple_of(align as usize));
        Self {
            data: Rc::new(RefCell::new(vec![0u8; len])),
            align,
            flushes: Rc::new(Cell::new(0)),
            fail_read: Rc::new(Cell::new(None)),
            fail_write: Rc::new(Cell::new(None)),
            fail_flush: Rc::new(Cell::new(None)),
            fail_flush_skip: Rc::new(Cell::new(0)),
        }
    }

    /// Create a device covering `pages * PAGE_SIZE` bytes (512-byte aligned).
    pub fn with_pages(pages: usize) -> Self {
        Self::new(pages * PAGE_SIZE)
    }

    pub fn set_fail_write(&self, err: Option<DevError>) {
        self.fail_write.set(err);
    }

    pub fn set_fail_flush(&self, err: Option<DevError>) {
        self.fail_flush_skip.set(0);
        self.fail_flush.set(err);
    }

    pub fn set_fail_flush_after(&self, skip: u32, err: DevError) {
        self.fail_flush_skip.set(skip);
        self.fail_flush.set(Some(err));
    }

    fn check(&self, off: u64, len: usize) -> DevResult<(usize, usize)> {
        let align = self.align as u64;
        if !off.is_multiple_of(align) || !(len as u64).is_multiple_of(align) {
            return Err(DevError::InvalidRange);
        }
        let end = off.checked_add(len as u64).ok_or(DevError::InvalidRange)?;
        if end > self.data.borrow().len() as u64 {
            return Err(DevError::InvalidRange);
        }
        Ok((off as usize, end as usize))
    }
}

impl BlockDev for MemDev {
    fn len_bytes(&self) -> u64 {
        self.data.borrow().len() as u64
    }

    fn io_align(&self) -> u32 {
        self.align
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        if let Some(err) = self.fail_read.get() {
            return Err(err);
        }
        let (start, end) = self.check(off, buf.len())?;
        buf.as_mut_slice()
            .copy_from_slice(&self.data.borrow()[start..end]);
        Ok(())
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        if let Some(err) = self.fail_write.get() {
            return Err(err);
        }
        let (start, end) = self.check(off, buf.len())?;
        self.data.borrow_mut()[start..end].copy_from_slice(buf.as_slice());
        Ok(())
    }

    async fn flush(&self) -> DevResult<()> {
        if let Some(err) = self.fail_flush.get() {
            let skip = self.fail_flush_skip.get();
            if skip == 0 {
                return Err(err);
            }
            self.fail_flush_skip.set(skip - 1);
        }
        self.flushes.set(self.flushes.get() + 1);
        Ok(())
    }
}

/// [`BlockDev`] wrapper holding a sentinel `Rc<()>` so unit tests can assert
/// exact handle-drop ownership via `Rc::strong_count == 1`.
pub(crate) struct TokenDev {
    inner: MemDev,
    _token: Rc<()>,
}

impl TokenDev {
    pub(crate) fn new(inner: MemDev, token: Rc<()>) -> Self {
        Self {
            inner,
            _token: token,
        }
    }
}

impl BlockDev for TokenDev {
    fn len_bytes(&self) -> u64 {
        self.inner.len_bytes()
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        self.inner.read_at(off, buf).await
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.inner.write_at(off, buf).await
    }

    async fn flush(&self) -> DevResult<()> {
        self.inner.flush().await
    }
}
