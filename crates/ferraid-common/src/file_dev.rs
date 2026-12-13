//! Synchronous file/block-device `BlockDev` implementation (pread/pwrite +
//! fdatasync). Used off the hot path: array creation, and SSD metadata IO on
//! the coordinator (SSD latencies make sync acceptable there in v1).
#![cfg(unix)]

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, FileTypeExt};
use std::path::Path;
use std::rc::Rc;

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};

/// Required IO alignment for [`FileDev`]: 512 bytes (the common logical block
/// size, and what O_DIRECT would demand on any real backing device).
const IO_ALIGN: u32 = 512;

/// A synchronous [`BlockDev`] over a regular file or block device.
///
/// The trait methods are `async` to satisfy [`BlockDev`], but they complete
/// synchronously *without ever awaiting* — every call performs a blocking
/// `pread`/`pwrite`/`fdatasync` and returns `Ready`. That makes `FileDev`
/// suitable only off the hot path (array creation; coordinator SSD metadata IO
/// where SSD latency makes synchronous IO acceptable in v1), never on a ublk
/// queue thread.
///
/// The handle is cheap to clone (`Rc<File>` inner), like `SimDev`, so a store
/// and a core can share one open device.
#[derive(Clone)]
pub struct FileDev {
    inner: Rc<File>,
    len: u64,
}

impl FileDev {
    /// Open an existing regular file or block device. `read_write` selects
    /// read-only vs read-write; the size is discovered from the backing store.
    pub fn open(path: &Path, read_write: bool) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(read_write).open(path)?;
        let len = device_len(&file)?;
        Ok(Self {
            inner: Rc::new(file),
            len,
        })
    }

    /// Acquire a non-blocking exclusive advisory lock (`flock(LOCK_EX | LOCK_NB)`)
    /// on this open file description. Fails with `ErrorKind::WouldBlock` if
    /// another process (e.g. a live `ferraidd` daemon or offline admin command)
    /// already holds an exclusive lock on the same backing file/device.
    pub fn try_lock_exclusive(&self) -> io::Result<()> {
        use std::ffi::c_int;
        use std::os::unix::io::AsRawFd;

        // LOCK_EX = 2, LOCK_NB = 4 on both Linux and macOS/BSD.
        const LOCK_EX: c_int = 2;
        const LOCK_NB: c_int = 4;

        unsafe extern "C" {
            fn flock(fd: c_int, operation: c_int) -> c_int;
        }

        // Safety: standard flock syscall on our own valid fd.
        let rc = unsafe { flock(self.inner.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Open `path` read-write and immediately acquire a non-blocking exclusive
    /// `flock`. Returns an error naming contention if another ferraid process
    /// holds the device.
    pub fn open_locked(path: &Path) -> io::Result<Self> {
        let dev = Self::open(path, true)?;
        dev.try_lock_exclusive()?;
        Ok(dev)
    }

    /// Create (or truncate) a regular file and size it to exactly `len` bytes.
    /// Used to format the SSD intent-log file before
    /// [`crate::intent::IntentLog::create`] writes into it.
    pub fn create_sized(path: &Path, len: u64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.set_len(len)?;
        // Re-derive through `device_len` so the visible size matches what a
        // later `open` would report (regular files round down to 512).
        let len = device_len(&file)?;
        Ok(Self {
            inner: Rc::new(file),
            len,
        })
    }

    /// Validate `[off, off + len)` against the alignment and bounds contract.
    fn check(&self, off: u64, len: usize) -> DevResult<()> {
        let align = IO_ALIGN as u64;
        if !off.is_multiple_of(align) || !(len as u64).is_multiple_of(align) {
            return Err(DevError::InvalidRange);
        }
        let end = off.checked_add(len as u64).ok_or(DevError::InvalidRange)?;
        if end > self.len {
            return Err(DevError::InvalidRange);
        }
        Ok(())
    }
}

impl BlockDev for FileDev {
    fn len_bytes(&self) -> u64 {
        self.len
    }

    fn io_align(&self) -> u32 {
        IO_ALIGN
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        self.inner
            .read_exact_at(buf.as_mut_slice(), off)
            .map_err(map_io)
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        self.inner.write_all_at(buf.as_slice(), off).map_err(map_io)
    }

    async fn flush(&self) -> DevResult<()> {
        self.inner.sync_data().map_err(map_io)
    }
}

/// Map a std IO error to a hard (non-transient) [`DevError::Io`]. Off-hot-path
/// IO does not retry, so `transient` is always `false`.
fn map_io(e: io::Error) -> DevError {
    DevError::Io {
        errno: e.raw_os_error().unwrap_or(libc_eio()),
        transient: false,
    }
}

/// `EIO` fallback errno for IO errors carrying no OS code.
const fn libc_eio() -> i32 {
    5
}

/// Size of the backing store: regular files expose whole 512-byte sectors;
/// block devices are queried via `BLKGETSIZE64` (Linux only).
fn device_len(file: &File) -> io::Result<u64> {
    let meta = file.metadata()?;
    let ft = meta.file_type();
    if ft.is_file() {
        Ok(meta.len() & !(IO_ALIGN as u64 - 1))
    } else if ft.is_block_device() {
        block_device_size(file)
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unsupported backing store type (need regular file or block device)",
        ))
    }
}

/// Query a block device's byte size. Block devices are only supported on Linux;
/// macOS returns an error (this crate's block-device path only runs in the VM).
#[cfg(target_os = "linux")]
fn block_device_size(file: &File) -> io::Result<u64> {
    use std::ffi::{c_int, c_ulong};
    use std::os::unix::io::AsRawFd;

    // BLKGETSIZE64 = _IOR(0x12, 114, size_t); same constant as passthrough.rs.
    const BLKGETSIZE64: c_ulong = 0x8008_1272;

    // ferraid-common takes no libc dependency, so declare the one ioctl we
    // need directly (`c_int`/`c_ulong` come from std, no external crate).
    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    let mut size: u64 = 0;
    // Safety: a standard read-style ioctl with a correctly-sized out param.
    let rc = unsafe { ioctl(file.as_raw_fd(), BLKGETSIZE64, &mut size as *mut u64) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(size)
}

#[cfg(not(target_os = "linux"))]
fn block_device_size(_file: &File) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "block devices are only supported on Linux",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    fn noop_waker() -> &'static Waker {
        Waker::noop()
    }

    /// The FileDev futures never await, so a single poll always resolves.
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

    fn buf_of(byte: u8, len: usize) -> AlignedBuf {
        let mut b = AlignedBuf::new(len);
        b.as_mut_slice().fill(byte);
        b
    }

    #[test]
    fn create_sized_reports_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.bin");
        let dev = FileDev::create_sized(&path, 8192).unwrap();
        assert_eq!(dev.len_bytes(), 8192);
        assert_eq!(dev.io_align(), 512);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 8192);
    }

    #[test]
    fn contract_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dev.bin");
        let dev = FileDev::create_sized(&path, 4096).unwrap();

        // Misaligned offset.
        let mut buf = AlignedBuf::new(512);
        assert_eq!(
            block_on(dev.read_at(100, &mut buf)),
            Err(DevError::InvalidRange)
        );
        // Out of bounds (off == len).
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
        // Write straddling the end.
        assert_eq!(
            block_on(dev.write_at(3584, &buf_of(1, 1024))),
            Err(DevError::InvalidRange)
        );
    }

    #[test]
    fn write_read_flush_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dev.bin");
        let dev = FileDev::create_sized(&path, 8192).unwrap();

        let src = buf_of(0xAB, 1024);
        block_on(dev.write_at(2048, &src)).unwrap();
        block_on(dev.flush()).unwrap();

        let mut dst = AlignedBuf::new(1024);
        block_on(dev.read_at(2048, &mut dst)).unwrap();
        assert!(dst.as_slice().iter().all(|&b| b == 0xAB));

        // Untouched region reads back zero.
        let mut zero = AlignedBuf::new(512);
        block_on(dev.read_at(0, &mut zero)).unwrap();
        assert!(zero.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn persists_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dev.bin");
        {
            let dev = FileDev::create_sized(&path, 4096).unwrap();
            block_on(dev.write_at(0, &buf_of(0x5A, 512))).unwrap();
            block_on(dev.flush()).unwrap();
        }
        // Reopen read-only and confirm the bytes survived.
        let dev = FileDev::open(&path, false).unwrap();
        assert_eq!(dev.len_bytes(), 4096);
        let mut dst = AlignedBuf::new(512);
        block_on(dev.read_at(0, &mut dst)).unwrap();
        assert!(dst.as_slice().iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn open_reports_sector_truncated_len() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("odd.bin");
        // 4096 + 300 bytes -> exposes only the whole-sector prefix.
        std::fs::File::create(&path).unwrap().set_len(4396).unwrap();
        let dev = FileDev::open(&path, false).unwrap();
        assert_eq!(dev.len_bytes(), 4096);
    }

    #[test]
    fn clone_shares_backing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dev.bin");
        let dev = FileDev::create_sized(&path, 4096).unwrap();
        let dev2 = dev.clone();
        block_on(dev.write_at(0, &buf_of(0x11, 512))).unwrap();
        let mut dst = AlignedBuf::new(512);
        block_on(dev2.read_at(0, &mut dst)).unwrap();
        assert!(dst.as_slice().iter().all(|&b| b == 0x11));
    }
}
