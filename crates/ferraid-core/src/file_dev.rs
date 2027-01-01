//! Synchronous file/block-device `BlockDev` implementation (pread/pwrite +
//! fdatasync). Used off the hot path: array creation, metadata inspection, and
//! host/on-disk metadata IO.
#![cfg(unix)]

use std::ffi::c_int;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, FileTypeExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult, UnfilledBuf};

/// Default required IO alignment for [`FileDev`]: 512 bytes (the common
/// logical block size, and what O_DIRECT demands on 512e/512n backing devices).
const DEFAULT_IO_ALIGN: u32 = 512;

const UDEV_FLOCK_RETRY_INTERVAL: Duration = Duration::from_millis(20);
const UDEV_FLOCK_TIMEOUT: Duration = Duration::from_secs(2);
const UDEV_SYNTH_LOCK_EX_TIMEOUT: Duration = Duration::from_secs(1);

fn flock_retry_eintr(fd: RawFd, operation: c_int) -> io::Result<()> {
    unsafe extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }

    loop {
        // Safety: standard flock(2) syscall on caller's valid open fd.
        let rc = unsafe { flock(fd, operation) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Acquire a non-blocking exclusive advisory lock (`flock(LOCK_EX | LOCK_NB)`)
/// on `file`, tolerating transient udev locks per Linux's block-device locking
/// protocol (`systemd.io/BLOCK_DEVICE_LOCKING`):
///
/// - `udev-worker` shared locks (`LOCK_SH`): if `LOCK_SH | LOCK_NB` succeeds,
///   only shared holder(s) are present; we release the probe (`LOCK_UN`), sleep
///   20 ms, and retry up to 2 s before returning `WouldBlock`.
/// - systemd 257+ `(udev-synth)` exclusive locks (`LOCK_EX` on `S_IFBLK` block
///   devices only): upon `IN_CLOSE_WRITE`, `(udev-synth)` briefly holds
///   `LOCK_EX` while synthesizing the `change` uevent, so block devices retry
///   `LOCK_EX | LOCK_NB` for up to 1 s before returning `WouldBlock`.
/// - Regular files (`pool.lock`, `config.img`, `.img`) return `WouldBlock`
///   immediately (0 ms delay) when another holder holds `LOCK_EX`.
pub fn flock_exclusive_nonblocking_udev_tolerant(file: &File) -> io::Result<()> {
    let is_block = file
        .metadata()
        .map(|m| m.file_type().is_block_device())
        .unwrap_or(false);
    let ex_retry_timeout = is_block.then_some(UDEV_SYNTH_LOCK_EX_TIMEOUT);
    flock_exclusive_inner(file.as_raw_fd(), ex_retry_timeout, UDEV_FLOCK_TIMEOUT)
}

fn flock_exclusive_inner(
    fd: RawFd,
    ex_retry_timeout: Option<Duration>,
    sh_retry_timeout: Duration,
) -> io::Result<()> {
    // LOCK_SH = 1, LOCK_EX = 2, LOCK_NB = 4, LOCK_UN = 8 on both Linux and macOS/BSD.
    const LOCK_SH: c_int = 1;
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    const LOCK_UN: c_int = 8;

    let mut sh_deadline: Option<Instant> = None;
    let mut ex_deadline: Option<Instant> = None;
    loop {
        match flock_retry_eintr(fd, LOCK_EX | LOCK_NB) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                match flock_retry_eintr(fd, LOCK_SH | LOCK_NB) {
                    Ok(()) => {
                        let _ = flock_retry_eintr(fd, LOCK_UN);
                        let now = Instant::now();
                        let dl = *sh_deadline.get_or_insert_with(|| now + sh_retry_timeout);
                        if now >= dl {
                            return Err(e);
                        }
                        let sleep_for =
                            UDEV_FLOCK_RETRY_INTERVAL.min(dl.saturating_duration_since(now));
                        std::thread::sleep(sleep_for);
                    }
                    Err(sh_err) if sh_err.kind() == io::ErrorKind::WouldBlock => {
                        let Some(timeout) = ex_retry_timeout else {
                            // Regular files (or no EX retry): fail immediately (0 ms delay).
                            return Err(e);
                        };
                        let now = Instant::now();
                        let dl = *ex_deadline.get_or_insert_with(|| now + timeout);
                        if now >= dl {
                            return Err(e);
                        }
                        let sleep_for =
                            UDEV_FLOCK_RETRY_INTERVAL.min(dl.saturating_duration_since(now));
                        std::thread::sleep(sleep_for);
                    }
                    Err(sh_err) => return Err(sh_err),
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// A synchronous [`BlockDev`] over a regular file or block device.
///
/// The trait methods are `async` to satisfy [`BlockDev`], but they complete
/// synchronously *without ever awaiting* — every call performs a blocking
/// `pread`/`pwrite`/`fdatasync` and returns `Ready`. That makes `FileDev`
/// suitable only off the hot path (array creation, metadata probing, and
/// coordinator metadata IO), never on a ublk queue thread.
///
/// The handle is cheap to clone (`Rc<File>` inner), like `SimDev`, so a store
/// and a core can share one open device.
#[derive(Clone)]
pub struct FileDev {
    inner: Rc<File>,
    base: u64,
    len: u64,
    io_align: u32,
}

impl FileDev {
    /// Wrap an already-opened [`File`], discovering its byte length via
    /// metadata / `BLKGETSIZE64` and using the default 512-byte alignment.
    pub fn from_file(file: File) -> io::Result<Self> {
        Self::from_file_with_align(file, DEFAULT_IO_ALIGN)
    }

    /// Wrap an already-opened [`File`] with an explicit I/O alignment
    /// (e.g. block device logical block size 512 or 4096 for `O_DIRECT`).
    pub fn from_file_with_align(file: File, io_align: u32) -> io::Result<Self> {
        if !io_align.is_power_of_two() || io_align < DEFAULT_IO_ALIGN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid io_align {io_align}: must be a power of two >= 512"),
            ));
        }
        let len = device_len(&file, io_align)?;
        Ok(Self {
            inner: Rc::new(file),
            base: 0,
            len,
            io_align,
        })
    }

    /// Open an existing regular file or block device. `read_write` selects
    /// read-only vs read-write; the size is discovered from the backing store.
    pub fn open(path: &Path, read_write: bool) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(read_write).open(path)?;
        Self::from_file(file)
    }

    /// Acquire a non-blocking exclusive advisory lock (`flock(LOCK_EX | LOCK_NB)`)
    /// on this open file description, tolerating transient `systemd-udevd`
    /// `LOCK_SH` probes. Fails immediately with `ErrorKind::WouldBlock` if
    /// another process (e.g. a live `ferraid` daemon or offline admin command)
    /// already holds an exclusive lock on the same backing file/device.
    pub fn try_lock_exclusive(&self) -> io::Result<()> {
        flock_exclusive_nonblocking_udev_tolerant(&self.inner)
    }

    /// Open `path` read-write and immediately acquire a non-blocking exclusive
    /// `flock`. Returns an error naming contention if another ferraid process
    /// holds the device.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn open_locked(path: &Path) -> io::Result<Self> {
        let dev = Self::open(path, true)?;
        dev.try_lock_exclusive()?;
        Ok(dev)
    }

    /// Create (or truncate) a regular file and size it to exactly `len` bytes.
    /// Used to format an intent-log image before [`crate::intent::IntentLog::create`]
    /// writes into it.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn create_sized(path: &Path, len: u64) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        if !file.metadata()?.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "create_sized target must be a regular file",
            ));
        }
        file.set_len(len)?;
        // Re-derive through `device_len` so the visible size matches what a
        // later `open` would report (regular files round down to io_align).
        let len = device_len(&file, DEFAULT_IO_ALIGN)?;
        Ok(Self {
            inner: Rc::new(file),
            base: 0,
            len,
            io_align: DEFAULT_IO_ALIGN,
        })
    }

    /// Return a windowed sub-slice `[base, base + len)` backed by the same open file.
    ///
    /// Both `base` and `len` must be aligned to `self.io_align()` and
    /// `base + len <= self.len_bytes()`. Nested slicing composes cleanly by
    /// adding `base` to `self.base`.
    pub fn slice(&self, base: u64, len: u64) -> DevResult<Self> {
        self.check_range(base, len)?;
        let abs_base = self.base.checked_add(base).ok_or(DevError::InvalidRange)?;
        Ok(Self {
            inner: Rc::clone(&self.inner),
            base: abs_base,
            len,
            io_align: self.io_align,
        })
    }

    /// Validate `[off, off + len)` against the alignment and bounds contract.
    fn check_range(&self, off: u64, len: u64) -> DevResult<()> {
        let align = self.io_align as u64;
        if !off.is_multiple_of(align) || !len.is_multiple_of(align) {
            return Err(DevError::InvalidRange);
        }
        let end = off.checked_add(len).ok_or(DevError::InvalidRange)?;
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
        self.io_align
    }

    async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> DevResult<()> {
        self.check_range(off, buf.len() as u64)?;
        self.inner
            .read_exact_at(buf.as_mut_slice_for_io(), self.base + off)
            .map_err(map_io)
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.check_range(off, buf.len() as u64)?;
        self.inner
            .write_all_at(buf.as_slice(), self.base + off)
            .map_err(map_io)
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

/// Size of the backing store rounded down to `io_align`: regular files expose
/// whole `io_align`-sized blocks; block devices are queried via `BLKGETSIZE64`
/// (Linux only).
fn device_len(file: &File, io_align: u32) -> io::Result<u64> {
    debug_assert!(io_align.is_power_of_two() && io_align >= DEFAULT_IO_ALIGN);
    let mask = !(io_align as u64 - 1);
    let meta = file.metadata()?;
    let ft = meta.file_type();
    if ft.is_file() {
        Ok(meta.len() & mask)
    } else if ft.is_block_device() {
        block_device_size(file).map(|s| s & mask)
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

    // BLKGETSIZE64 = _IOR(0x12, 114, size_t); same constant as ferraid-datapath io.
    const BLKGETSIZE64: c_ulong = 0x8008_1272;

    // ferraid-core takes no libc dependency, so declare the one ioctl we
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
    use crate::blockdev::MaybeFilled;
    use crate::test_support::block_on;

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
        let mut buf = UnfilledBuf::new(512);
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
        let mut odd = UnfilledBuf::new(512);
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

        let mut dst = MaybeFilled::new_unfilled(1024);
        block_on(dst.read_from(&dev, 2048)).unwrap();
        assert!(
            dst.as_filled()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&b| b == 0xAB)
        );

        // Untouched region reads back zero.
        let mut zero = MaybeFilled::new_unfilled(512);
        block_on(zero.read_from(&dev, 0)).unwrap();
        assert!(zero.as_filled().unwrap().as_slice().iter().all(|&b| b == 0));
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
        let mut dst = MaybeFilled::new_unfilled(512);
        block_on(dst.read_from(&dev, 0)).unwrap();
        assert!(
            dst.as_filled()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&b| b == 0x5A)
        );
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
        let mut dst = MaybeFilled::new_unfilled(512);
        block_on(dst.read_from(&dev2, 0)).unwrap();
        assert!(
            dst.as_filled()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&b| b == 0x11)
        );
    }

    #[test]
    fn flock_udev_tolerant_fails_immediately_on_lock_ex() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock_ex.bin");
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        flock_exclusive_nonblocking_udev_tolerant(&holder).unwrap();

        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let t0 = Instant::now();
        let err = flock_exclusive_nonblocking_udev_tolerant(&contender).unwrap_err();
        let elapsed = t0.elapsed();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert!(
            elapsed < Duration::from_millis(50),
            "expected immediate WouldBlock on LOCK_EX contention, waited {elapsed:?}"
        );
    }

    #[test]
    fn flock_udev_tolerant_waits_for_brief_lock_sh() {
        const LOCK_SH: c_int = 1;
        const LOCK_NB: c_int = 4;
        const LOCK_UN: c_int = 8;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock_sh.bin");
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        flock_retry_eintr(holder.as_raw_fd(), LOCK_SH | LOCK_NB).unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        let releaser = std::thread::spawn(move || {
            let _ = tx.send(());
            std::thread::sleep(Duration::from_millis(80));
            flock_retry_eintr(holder.as_raw_fd(), LOCK_UN).unwrap();
            drop(holder);
        });
        rx.recv().unwrap();

        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let t0 = Instant::now();
        flock_exclusive_nonblocking_udev_tolerant(&contender).unwrap();
        let elapsed = t0.elapsed();
        releaser.join().unwrap();

        assert!(
            elapsed >= Duration::from_millis(60) && elapsed < Duration::from_secs(1),
            "expected acquisition shortly after ~80 ms LOCK_SH release, took {elapsed:?}"
        );

        // Confirm we now actually hold LOCK_EX (a third open fd must immediately see WouldBlock).
        let probe = OpenOptions::new().read(true).open(&path).unwrap();
        let err = flock_exclusive_nonblocking_udev_tolerant(&probe).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn flock_exclusive_inner_waits_for_brief_lock_ex_when_enabled() {
        const LOCK_EX: c_int = 2;
        const LOCK_NB: c_int = 4;
        const LOCK_UN: c_int = 8;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock_ex_retry.bin");
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        flock_retry_eintr(holder.as_raw_fd(), LOCK_EX | LOCK_NB).unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        let releaser = std::thread::spawn(move || {
            let _ = tx.send(());
            std::thread::sleep(Duration::from_millis(80));
            flock_retry_eintr(holder.as_raw_fd(), LOCK_UN).unwrap();
            drop(holder);
        });
        rx.recv().unwrap();

        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let t0 = Instant::now();
        flock_exclusive_inner(
            contender.as_raw_fd(),
            Some(Duration::from_secs(1)),
            UDEV_FLOCK_TIMEOUT,
        )
        .unwrap();
        let elapsed = t0.elapsed();
        releaser.join().unwrap();

        assert!(
            elapsed >= Duration::from_millis(60) && elapsed < Duration::from_secs(1),
            "expected acquisition shortly after ~80 ms LOCK_EX release, took {elapsed:?}"
        );
    }

    #[test]
    fn flock_exclusive_inner_times_out_on_persistent_lock_ex() {
        const LOCK_EX: c_int = 2;
        const LOCK_NB: c_int = 4;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock_ex_timeout.bin");
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        flock_retry_eintr(holder.as_raw_fd(), LOCK_EX | LOCK_NB).unwrap();

        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let t0 = Instant::now();
        let err = flock_exclusive_inner(
            contender.as_raw_fd(),
            Some(Duration::from_millis(80)),
            UDEV_FLOCK_TIMEOUT,
        )
        .unwrap_err();
        let elapsed = t0.elapsed();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert!(
            elapsed >= Duration::from_millis(60) && elapsed < Duration::from_millis(500),
            "expected WouldBlock after ~80 ms LOCK_EX timeout, waited {elapsed:?}"
        );
    }

    #[test]
    fn slice_offsets_align_bounds_and_nested() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slice.bin");
        let dev = FileDev::create_sized(&path, 16 * 1024).unwrap();

        // Alignment and bounds validation.
        assert!(matches!(dev.slice(100, 512), Err(DevError::InvalidRange)));
        assert!(matches!(dev.slice(512, 100), Err(DevError::InvalidRange)));
        assert!(matches!(
            dev.slice(12 * 1024, 8 * 1024),
            Err(DevError::InvalidRange)
        ));
        assert!(matches!(
            dev.slice(u64::MAX - 511, 1024),
            Err(DevError::InvalidRange)
        ));

        let s1 = dev.slice(4096, 8192).unwrap();
        assert_eq!(s1.len_bytes(), 8192);
        let s2 = s1.slice(4096, 4096).unwrap();
        assert_eq!(s2.len_bytes(), 4096);

        // Write through nested slice (physical offset 8192..12288) and read via parent.
        block_on(s2.write_at(0, &buf_of(0xA5, 4096))).unwrap();
        block_on(s2.flush()).unwrap();

        let mut full = MaybeFilled::new_unfilled(16 * 1024);
        block_on(full.read_from(&dev, 0)).unwrap();
        let full = full.as_filled().unwrap();
        assert!(full.as_slice()[..8192].iter().all(|&b| b == 0));
        assert!(full.as_slice()[8192..12288].iter().all(|&b| b == 0xA5));
        assert!(full.as_slice()[12288..].iter().all(|&b| b == 0));

        // Out-of-bounds on slice fails.
        let mut one = UnfilledBuf::new(512);
        assert_eq!(
            block_on(s2.read_at(4096, &mut one)),
            Err(DevError::InvalidRange)
        );
    }

    #[test]
    fn from_file_with_align_enforces_4096_and_validates_arg() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("align4k.bin");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.set_len(16 * 1024).unwrap();

        // Invalid alignments rejected.
        for bad in [0u32, 256, 511, 1000, 3072, 4097] {
            let f = file.try_clone().unwrap();
            let err = FileDev::from_file_with_align(f, bad)
                .err()
                .expect("expected InvalidInput");
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "align={bad}");
        }

        let dev = FileDev::from_file_with_align(file, 4096).unwrap();
        assert_eq!(dev.io_align(), 4096);

        // 512-byte unaligned offset/len rejected for read/write/slice.
        let mut buf512 = UnfilledBuf::new(512);
        let mut buf4k_un = UnfilledBuf::new(4096);
        let mut buf4k = MaybeFilled::new_unfilled(4096);
        let wbuf512 = AlignedBuf::new(512);
        let wbuf4k = AlignedBuf::new(4096);
        assert_eq!(
            block_on(dev.read_at(512, &mut buf4k_un)),
            Err(DevError::InvalidRange)
        );
        assert_eq!(
            block_on(dev.read_at(0, &mut buf512)),
            Err(DevError::InvalidRange)
        );
        assert_eq!(
            block_on(dev.write_at(512, &wbuf4k)),
            Err(DevError::InvalidRange)
        );
        assert_eq!(
            block_on(dev.write_at(0, &wbuf512)),
            Err(DevError::InvalidRange)
        );
        assert!(matches!(dev.slice(512, 4096), Err(DevError::InvalidRange)));
        assert!(matches!(dev.slice(4096, 512), Err(DevError::InvalidRange)));

        // Aligned slice preserves io_align = 4096.
        let s = dev.slice(4096, 8192).unwrap();
        assert_eq!(s.io_align(), 4096);
        assert!(matches!(s.slice(512, 4096), Err(DevError::InvalidRange)));
        assert_eq!(
            block_on(s.read_at(512, &mut buf4k_un)),
            Err(DevError::InvalidRange)
        );

        let src = buf_of(0x7E, 4096);
        block_on(s.write_at(4096, &src)).unwrap();
        block_on(s.flush()).unwrap();
        block_on(buf4k.read_from(&dev, 8192)).unwrap();
        assert!(
            buf4k
                .as_filled()
                .unwrap()
                .as_slice()
                .iter()
                .all(|&b| b == 0x7E)
        );
    }

    #[test]
    fn device_len_rounds_down_to_io_align() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tail.bin");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.set_len(4608).unwrap();

        let dev4k = FileDev::from_file_with_align(file.try_clone().unwrap(), 4096).unwrap();
        assert_eq!(dev4k.len_bytes(), 4096);
        let mut buf4k = UnfilledBuf::new(4096);
        assert_eq!(
            block_on(dev4k.read_at(4096, &mut buf4k)),
            Err(DevError::InvalidRange)
        );

        let dev512 = FileDev::from_file_with_align(file, 512).unwrap();
        assert_eq!(dev512.len_bytes(), 4608);
    }

    #[test]
    fn create_sized_truncates_existing_and_rejects_non_regular_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("existing.bin");
        std::fs::write(&path, vec![0xABu8; 8192]).unwrap();

        let dev = FileDev::create_sized(&path, 4096).unwrap();
        assert_eq!(dev.len_bytes(), 4096);
        let mut buf = MaybeFilled::new_unfilled(4096);
        block_on(buf.read_from(&dev, 0)).unwrap();
        assert!(
            buf.as_filled().unwrap().as_slice().iter().all(|&b| b == 0),
            "create_sized must truncate and zero pre-existing content"
        );

        // Non-regular file (directory and char device) must be rejected.
        let err = FileDev::create_sized(dir.path(), 4096).err().unwrap();
        assert_ne!(err.kind(), io::ErrorKind::Other);
        let err = FileDev::create_sized(Path::new("/dev/null"), 4096)
            .err()
            .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn flock_exclusive_inner_times_out_on_persistent_lock_sh() {
        const LOCK_SH: c_int = 1;
        const LOCK_NB: c_int = 4;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("persistent_sh.bin");
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .unwrap();
        flock_retry_eintr(holder.as_raw_fd(), LOCK_SH | LOCK_NB).unwrap();

        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let t0 = Instant::now();
        let err = flock_exclusive_inner(contender.as_raw_fd(), None, Duration::from_millis(40))
            .unwrap_err();
        let elapsed = t0.elapsed();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert!(
            elapsed >= Duration::from_millis(35) && elapsed < Duration::from_millis(500),
            "expected LOCK_SH timeout near 40 ms, got {elapsed:?}"
        );
    }

    #[test]
    fn open_rejects_non_regular_non_block_paths() {
        let dir = tempfile::tempdir().unwrap();
        let dir_err = FileDev::open(dir.path(), false).err().unwrap();
        assert_eq!(dir_err.kind(), io::ErrorKind::InvalidInput);

        let dev_null_err = FileDev::open(Path::new("/dev/null"), false).err().unwrap();
        assert_eq!(dev_null_err.kind(), io::ErrorKind::InvalidInput);
    }
}
