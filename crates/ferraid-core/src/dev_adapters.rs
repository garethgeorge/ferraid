//! [`BlockDev`] adapters: reference forwarding and windowed views.
//!
//! [`WindowedDev`] is what lets metadata structures (the intent log) live in
//! a reserved region at the tail of a member disk while their code sees an
//! ordinary little device starting at offset 0. `flush()` forwards to the
//! whole underlying device — which is exactly what mark-durability needs
//! (there is no ranged flush primitive anyway; mark durability requires a
//! whole-device flush).

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};

// Forwarding impls so several adapters/owners can share one underlying
// device without wrapping it in Rc.
impl<T: BlockDev> BlockDev for &T {
    fn len_bytes(&self) -> u64 {
        (**self).len_bytes()
    }
    fn io_align(&self) -> u32 {
        (**self).io_align()
    }
    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        (**self).read_at(off, buf).await
    }
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        (**self).write_at(off, buf).await
    }
    async fn flush(&self) -> DevResult<()> {
        (**self).flush().await
    }
}

impl<T: BlockDev> BlockDev for std::rc::Rc<T> {
    fn len_bytes(&self) -> u64 {
        (**self).len_bytes()
    }
    fn io_align(&self) -> u32 {
        (**self).io_align()
    }
    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        (**self).read_at(off, buf).await
    }
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        (**self).write_at(off, buf).await
    }
    async fn flush(&self) -> DevResult<()> {
        (**self).flush().await
    }
}

/// A [`BlockDev`] view of `[base, base + len)` of an inner device.
///
/// `base` and `len` must be multiples of the inner device's `io_align`, and
/// the window must fit inside it. Out-of-window IO is `InvalidRange`.
/// `flush()` is whole-underlying-device (fdatasync semantics), which is a
/// superset of what the window needs.
pub struct WindowedDev<D: BlockDev> {
    inner: D,
    base: u64,
    len: u64,
}

impl<D: BlockDev> WindowedDev<D> {
    pub fn new(inner: D, base: u64, len: u64) -> Result<Self, DevError> {
        let align = inner.io_align() as u64;
        if align == 0
            || !base.is_multiple_of(align)
            || !len.is_multiple_of(align)
            || base
                .checked_add(len)
                .is_none_or(|end| end > inner.len_bytes())
        {
            return Err(DevError::InvalidRange);
        }
        Ok(Self { inner, base, len })
    }

    /// Byte offset of the window within the inner device.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// The wrapped device.
    pub fn inner(&self) -> &D {
        &self.inner
    }

    fn check(&self, off: u64, len: usize) -> DevResult<()> {
        if off.checked_add(len as u64).is_none_or(|end| end > self.len) {
            return Err(DevError::InvalidRange);
        }
        Ok(())
    }
}

impl<D: BlockDev> BlockDev for WindowedDev<D> {
    fn len_bytes(&self) -> u64 {
        self.len
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        self.inner.read_at(self.base + off, buf).await
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        self.inner.write_at(self.base + off, buf).await
    }

    async fn flush(&self) -> DevResult<()> {
        self.inner.flush().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Tiny in-crate mock (ferraid-sim depends on this crate, not vice versa).
    struct MemDev {
        bytes: RefCell<Vec<u8>>,
        align: u32,
    }

    impl MemDev {
        fn new(len: usize, align: u32) -> Self {
            Self {
                bytes: RefCell::new(vec![0; len]),
                align,
            }
        }
    }

    impl BlockDev for MemDev {
        fn len_bytes(&self) -> u64 {
            self.bytes.borrow().len() as u64
        }
        fn io_align(&self) -> u32 {
            self.align
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            let b = self.bytes.borrow();
            let off = off as usize;
            let n = buf.len();
            if off + n > b.len() {
                return Err(DevError::InvalidRange);
            }
            buf.as_mut_slice().copy_from_slice(&b[off..off + n]);
            Ok(())
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            let mut b = self.bytes.borrow_mut();
            let off = off as usize;
            if off + buf.len() > b.len() {
                return Err(DevError::InvalidRange);
            }
            b[off..off + buf.len()].copy_from_slice(buf.as_slice());
            Ok(())
        }
        async fn flush(&self) -> DevResult<()> {
            Ok(())
        }
    }

    fn block_on<T>(fut: impl std::future::Future<Output = T>) -> T {
        // Single-poll executor: MemDev futures are always immediately ready.
        use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn noop_raw() -> RawWaker {
            fn clone(_: *const ()) -> RawWaker {
                noop_raw()
            }
            fn noop(_: *const ()) {}
            RawWaker::new(
                std::ptr::null(),
                &RawWakerVTable::new(clone, noop, noop, noop),
            )
        }
        let waker = unsafe { Waker::from_raw(noop_raw()) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("MemDev future should be immediately ready"),
        }
    }

    #[test]
    fn window_offsets_and_bounds() {
        let dev = MemDev::new(16 * 512, 512);
        let win = WindowedDev::new(&dev, 4 * 512, 8 * 512).unwrap();
        assert_eq!(win.len_bytes(), 8 * 512);
        assert_eq!(win.io_align(), 512);

        // A write at window offset 0 lands at inner offset base.
        let mut buf = AlignedBuf::new(512);
        buf.as_mut_slice().fill(0xAB);
        block_on(win.write_at(0, &buf)).unwrap();
        assert_eq!(dev.bytes.borrow()[4 * 512], 0xAB);
        assert_eq!(dev.bytes.borrow()[4 * 512 - 1], 0);

        // Read back through the window.
        let mut rbuf = AlignedBuf::new(512);
        block_on(win.read_at(0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), buf.as_slice());

        // Last in-window sector works; one past fails.
        block_on(win.write_at(7 * 512, &buf)).unwrap();
        assert_eq!(
            block_on(win.write_at(8 * 512, &buf)),
            Err(DevError::InvalidRange)
        );
        let mut big = AlignedBuf::new(2 * 512);
        assert_eq!(
            block_on(win.read_at(7 * 512, &mut big)),
            Err(DevError::InvalidRange)
        );
    }

    #[test]
    fn window_construction_validation() {
        let dev = MemDev::new(16 * 512, 512);
        // Unaligned base / len.
        assert!(WindowedDev::new(&dev, 100, 512).is_err());
        assert!(WindowedDev::new(&dev, 512, 100).is_err());
        // Window past the end.
        assert!(WindowedDev::new(&dev, 8 * 512, 9 * 512).is_err());
        // Exact fit is fine; zero-length is fine (degenerate but valid).
        assert!(WindowedDev::new(&dev, 8 * 512, 8 * 512).is_ok());
        assert!(WindowedDev::new(&dev, 16 * 512, 0).is_ok());
    }

    #[test]
    fn forwarding_impls_compile_and_work() {
        let dev = std::rc::Rc::new(MemDev::new(4 * 512, 512));
        // &T and Rc<T> both satisfy BlockDev.
        fn takes_dev<D: BlockDev>(d: &D) -> u64 {
            d.len_bytes()
        }
        assert_eq!(takes_dev(&dev), 4 * 512);
        assert_eq!(takes_dev(&dev.as_ref()), 4 * 512);
    }
}
