//! Shared Linux block-device, sysfs, device-key, and `flock`/`O_EXCL` helpers.
//!
//! Consolidates `DeviceKey`, `major:minor` parsing, sysfs parent/partition/holder
//! inspection, kernel GPT partition table lookup, and locked
//! backing-device opens across `disk/` and `ferraid-control`.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::marker::PhantomData;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::PartUuid;

use crate::disk::gpt::{GptTable, try_read_gpt_any_lbs};
use crate::io::backing_geometry;

/// Default udev `/dev/disk/by-partuuid` symlink directory.
pub(crate) const DEFAULT_PARTUUID_DIR: &str = "/dev/disk/by-partuuid";

/// Runtime access mode selector for `open_exclusive_backing_any` and
/// [`AnyExclusiveBacking`]. Ordered `ReadOnly < ReadWrite` so `.max()` merges
/// mixed access requirements without silently downgrading read-write handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AccessMode {
    ReadOnly,
    ReadWrite,
}

/// Compile-time access capability marker for [`ExclusiveBacking`] and
/// [`crate::disk::preflight::VerifiedTarget`].
pub trait AccessKind: Copy + 'static {
    const MODE: AccessMode;
}

/// Read-only exclusive backing capability (`O_RDONLY` + `O_EXCL`/`flock`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadOnly;

/// Read-write exclusive backing capability (`O_RDWR` + `O_EXCL`/`flock`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadWrite;

impl AccessKind for ReadOnly {
    const MODE: AccessMode = AccessMode::ReadOnly;
}

impl AccessKind for ReadWrite {
    const MODE: AccessMode = AccessMode::ReadWrite;
}

/// Typed error returned by [`open_exclusive_backing`],
/// `open_exclusive_backing_any`, [`open_inspect_backing`], and
/// `flock_exclusive_fd`.
#[derive(Debug, thiserror::Error)]
pub enum BackingOpenError {
    #[error(
        "device {} is locked by another running ferraid process (flock contention)",
        path.display()
    )]
    FlockContention { path: PathBuf },

    #[error(
        "block device {} is exclusively held by the kernel (O_EXCL EBUSY: active mount, swap, mdraid, or device-mapper)",
        path.display()
    )]
    KernelExclusiveBusy { path: PathBuf },

    #[error("permission denied opening {}", path.display())]
    PermissionDenied {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("backing device {} not found", path.display())]
    NotFound {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error(
        "unsupported target type for {} (expected block device or regular file)",
        path.display()
    )]
    NotBlockOrFile { path: PathBuf },

    #[error("device {} {detail}; aborting", path.display())]
    DeviceChanged { path: PathBuf, detail: String },

    #[error("{op} {}: {source}", path.display())]
    Io {
        path: PathBuf,
        op: &'static str,
        #[source]
        source: io::Error,
    },
}

impl BackingOpenError {
    /// True if opening failed due to `flock(LOCK_EX | LOCK_NB)` or kernel
    /// `O_EXCL EBUSY` exclusive-holder contention.
    pub(crate) fn is_lock_contention(&self) -> bool {
        matches!(
            self,
            Self::FlockContention { .. } | Self::KernelExclusiveBusy { .. }
        )
    }

    /// True if opening a block device failed with kernel `O_EXCL EBUSY`.
    pub(crate) fn is_kernel_ebusy(&self) -> bool {
        matches!(self, Self::KernelExclusiveBusy { .. })
    }
}

/// True iff `err`'s typed chain contains a `NotFound` backing open or I/O error.
pub(crate) fn is_not_found(err: &anyhow::Error) -> bool {
    err.chain().any(|c| {
        c.downcast_ref::<BackingOpenError>()
            .is_some_and(|b| matches!(b, BackingOpenError::NotFound { .. }))
            || c.downcast_ref::<io::Error>()
                .is_some_and(|ioe| ioe.kind() == io::ErrorKind::NotFound)
    })
}

pub(crate) fn map_open_io_err(
    path: &Path,
    op: &'static str,
    source: io::Error,
) -> BackingOpenError {
    match source.kind() {
        io::ErrorKind::NotFound => BackingOpenError::NotFound {
            path: path.to_path_buf(),
            source,
        },
        io::ErrorKind::PermissionDenied => BackingOpenError::PermissionDenied {
            path: path.to_path_buf(),
            source,
        },
        _ => BackingOpenError::Io {
            path: path.to_path_buf(),
            op,
            source,
        },
    }
}

/// Validated identity and geometry of an opened backing store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackingIdentity {
    pub is_block: bool,
    pub is_partition: bool,
    pub len_bytes: u64,
    pub logical_bs: u32,
    pub physical_bs: u32,
    pub key: DeviceKey,
    pub dev_num: (u32, u32),
}

struct BackingInner {
    file: File,
    identity: BackingIdentity,
}

impl BackingInner {
    fn as_file(&self) -> &File {
        &self.file
    }

    fn identity(&self) -> BackingIdentity {
        self.identity
    }

    fn into_file(self) -> File {
        self.file
    }

    fn into_file_dev(self) -> Result<FileDev> {
        let align = self.identity.logical_bs.max(512);
        FileDev::from_file_with_align(self.file, align)
            .with_context(|| format!("wrap {} as FileDev (align={align})", self.identity.key))
    }

    fn clone_file_dev(&self, kind: &str) -> Result<FileDev> {
        let align = self.identity.logical_bs.max(512);
        let cloned = self
            .file
            .try_clone()
            .with_context(|| format!("clone {kind} fd for {}", self.identity.key))?;
        FileDev::from_file_with_align(cloned, align).with_context(|| {
            format!(
                "wrap cloned {} as FileDev (align={align})",
                self.identity.key
            )
        })
    }
}

/// Opaque read-only view of an already-opened backing ([`InspectBacking`],
/// [`ExclusiveBacking<M>`], or [`AnyExclusiveBacking`]). Never constructible
/// from a raw `&File`, preserving centralized opens and compile-time RW write
/// gates.
#[derive(Clone, Copy)]
pub struct BackingRef<'a>(&'a BackingInner);

impl<'a> BackingRef<'a> {
    pub(crate) fn as_file(self) -> &'a File {
        self.0.as_file()
    }

    pub fn identity(self) -> BackingIdentity {
        self.0.identity()
    }

    pub fn key(self) -> DeviceKey {
        self.0.identity.key
    }

    pub fn dev_num(self) -> (u32, u32) {
        self.0.identity.dev_num
    }

    pub fn len_bytes(self) -> u64 {
        self.0.identity.len_bytes
    }

    pub fn logical_bs(self) -> u32 {
        self.0.identity.logical_bs
    }

    pub fn is_block(self) -> bool {
        self.0.identity.is_block
    }

    pub fn is_partition(self) -> bool {
        self.0.identity.is_partition
    }

    /// Clone fd into a [`FileDev`] (the kernel enforces `O_RDONLY` on handles
    /// borrowed from [`InspectBacking`]).
    pub(crate) fn clone_file_dev(self) -> Result<FileDev> {
        self.0.clone_file_dev("backing")
    }
}

macro_rules! delegate_backing_accessors {
    ($clone_kind:literal, $ref_fn:ident, $into_fn:ident) => {
        pub fn as_backing_ref(&self) -> BackingRef<'_> {
            BackingRef(self.$ref_fn())
        }

        pub fn as_file(&self) -> &File {
            self.$ref_fn().as_file()
        }

        pub fn identity(&self) -> BackingIdentity {
            self.$ref_fn().identity()
        }

        pub fn is_block(&self) -> bool {
            self.$ref_fn().identity.is_block
        }

        pub fn is_partition(&self) -> bool {
            self.$ref_fn().identity.is_partition
        }

        pub fn len_bytes(&self) -> u64 {
            self.$ref_fn().identity.len_bytes
        }

        pub fn logical_bs(&self) -> u32 {
            self.$ref_fn().identity.logical_bs
        }

        #[cfg(test)]
        #[allow(dead_code)]
        pub(crate) fn physical_bs(&self) -> u32 {
            self.$ref_fn().identity.physical_bs
        }

        pub fn key(&self) -> DeviceKey {
            self.$ref_fn().identity.key
        }

        pub fn dev_num(&self) -> (u32, u32) {
            self.$ref_fn().identity.dev_num
        }

        pub fn into_file_dev(self) -> Result<FileDev> {
            self.$into_fn().into_file_dev()
        }

        pub fn clone_file_dev(&self) -> Result<FileDev> {
            self.$ref_fn().clone_file_dev($clone_kind)
        }
    };
}

/// Opaque compile-time capability-typed exclusive backing handle. Constructible
/// ONLY via [`open_exclusive_backing`].
///
/// - `ExclusiveBacking<ReadWrite>` is required by destructive disk mutations
///   (`commit_gpt_member`, `wipe_member_slices_locked`, `prepare_spare_disk`).
/// - `ExclusiveBacking<ReadOnly>` proves an exclusive read-only lock without
///   write capability.
/// - On Linux block devices: `O_CLOEXEC | O_DIRECT | O_EXCL` plus udev-tolerant
///   `flock(LOCK_EX | LOCK_NB)`.
/// - On regular files: `O_CLOEXEC` plus udev-tolerant `flock(LOCK_EX | LOCK_NB)`
///   (no `O_DIRECT`/`O_EXCL` so `tmpfs` tests and host `config.img` work).
pub struct ExclusiveBacking<M: AccessKind> {
    inner: BackingInner,
    _access: PhantomData<M>,
}

impl<M: AccessKind> ExclusiveBacking<M> {
    fn inner(&self) -> &BackingInner {
        &self.inner
    }

    fn into_inner(self) -> BackingInner {
        self.inner
    }

    delegate_backing_accessors!("backing", inner, into_inner);

    pub fn access(&self) -> AccessMode {
        M::MODE
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn into_file(self) -> File {
        self.into_inner().into_file()
    }
}

/// Thin runtime bridge storing mixed `ReadOnly` / `ReadWrite` exclusive handles
/// (e.g. `BackingStore` during pool assembly, `pool_create` member opens, or
/// `UringDev::from_exclusive`), while preserving the distinction so `Ro`
/// handles can never silently be treated as `Rw`.
pub enum AnyExclusiveBacking {
    Ro(ExclusiveBacking<ReadOnly>),
    Rw(ExclusiveBacking<ReadWrite>),
}

impl From<ExclusiveBacking<ReadOnly>> for AnyExclusiveBacking {
    fn from(backing: ExclusiveBacking<ReadOnly>) -> Self {
        Self::Ro(backing)
    }
}

impl From<ExclusiveBacking<ReadWrite>> for AnyExclusiveBacking {
    fn from(backing: ExclusiveBacking<ReadWrite>) -> Self {
        Self::Rw(backing)
    }
}

impl AnyExclusiveBacking {
    fn inner(&self) -> &BackingInner {
        match self {
            Self::Ro(b) => &b.inner,
            Self::Rw(b) => &b.inner,
        }
    }

    fn into_inner(self) -> BackingInner {
        match self {
            Self::Ro(b) => b.inner,
            Self::Rw(b) => b.inner,
        }
    }

    delegate_backing_accessors!("backing", inner, into_inner);

    pub fn access(&self) -> AccessMode {
        match self {
            Self::Ro(_) => AccessMode::ReadOnly,
            Self::Rw(_) => AccessMode::ReadWrite,
        }
    }

    pub fn as_rw(&self) -> Option<&ExclusiveBacking<ReadWrite>> {
        match self {
            Self::Rw(b) => Some(b),
            Self::Ro(_) => None,
        }
    }

    pub(crate) fn into_file(self) -> File {
        self.into_inner().into_file()
    }
}

/// Opaque strictly lockless read-only inspection handle. Constructible ONLY
/// via [`open_inspect_backing`].
///
/// - On Linux block devices: `O_RDONLY | O_CLOEXEC | O_DIRECT` (zero `flock`,
///   zero `O_EXCL`).
/// - On regular files: `O_RDONLY | O_CLOEXEC`.
pub struct InspectBacking {
    inner: BackingInner,
}

impl InspectBacking {
    fn inner(&self) -> &BackingInner {
        &self.inner
    }

    fn into_inner(self) -> BackingInner {
        self.inner
    }

    delegate_backing_accessors!("inspect", inner, into_inner);
}

/// Read `dst.len()` bytes starting at arbitrary byte `offset` using an
/// `O_DIRECT`-safe `AlignedBuf` aligned to `align.max(512)`.
pub(crate) fn read_aligned_at(
    file: &File,
    align: u64,
    offset: u64,
    dst: &mut [u8],
) -> io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let step = align.max(512);
    if !step.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("read_aligned_at align {step} must be a power of two"),
        ));
    }
    let aligned_start = offset & !(step - 1);
    let end = offset
        .checked_add(dst.len() as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read_aligned_at overflow"))?;
    let aligned_end = end
        .div_ceil(step)
        .checked_mul(step)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read_aligned_at overflow"))?;
    let read_len = usize::try_from(aligned_end - aligned_start)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "read_aligned_at too large"))?;
    let mut buf = AlignedBuf::new(read_len);
    file.read_exact_at(buf.as_mut_slice(), aligned_start)?;
    let head = (offset - aligned_start) as usize;
    dst.copy_from_slice(&buf.as_slice()[head..head + dst.len()]);
    Ok(())
}

fn inspect_opened_identity(
    file: &File,
    path: &Path,
    expected_is_block: bool,
    open_kind: &str,
) -> Result<BackingIdentity> {
    let md = file
        .metadata()
        .map_err(|e| anyhow::Error::new(map_open_io_err(path, "fstat", e)))?;
    let (key, dev_num, actual_is_block) = device_key_for(&md).ok_or_else(|| {
        anyhow::Error::new(BackingOpenError::NotBlockOrFile {
            path: path.to_path_buf(),
        })
    })?;
    if actual_is_block != expected_is_block {
        return Err(BackingOpenError::DeviceChanged {
            path: path.to_path_buf(),
            detail: format!("changed file type during {open_kind}"),
        }
        .into());
    }
    let geo = backing_geometry(file)?;
    let is_partition = actual_is_block && resolve_parent_dev_num(dev_num.0, dev_num.1).is_some();

    Ok(BackingIdentity {
        is_block: actual_is_block,
        is_partition,
        len_bytes: geo.size_bytes,
        logical_bs: geo.logical_bs,
        physical_bs: geo.physical_bs,
        key,
        dev_num,
    })
}

fn stat_device_info(path: &Path) -> Result<(DeviceKey, bool)> {
    let md =
        fs::metadata(path).map_err(|e| anyhow::Error::new(map_open_io_err(path, "stat", e)))?;
    device_key_for(&md)
        .map(|(key, _, is_block)| (key, is_block))
        .ok_or_else(|| {
            BackingOpenError::NotBlockOrFile {
                path: path.to_path_buf(),
            }
            .into()
        })
}

/// Stat `path` and derive its canonical [`DeviceKey`], returning typed
/// [`BackingOpenError`] on missing, inaccessible, or non-block/non-file paths.
pub fn stat_device_key(path: &Path) -> Result<DeviceKey> {
    stat_device_info(path).map(|(key, _)| key)
}

const BLOCK_O_EXCL_RETRY_INTERVAL: Duration = Duration::from_millis(20);
const BLOCK_O_EXCL_RETRY_TIMEOUT: Duration = Duration::from_secs(1);

/// Retry `open(2)` on transient block-device `O_EXCL` `EBUSY` (up to `timeout`)
/// to tolerate Linux `delayed_fput` / in-flight `io_uring` `O_DIRECT` bio
/// release after a `SIGKILL`ed worker restarts immediately. Non-block files
/// and non-`EBUSY` errors return immediately with zero delay.
fn open_with_o_excl_retry<T>(
    is_block: bool,
    timeout: Duration,
    interval: Duration,
    mut open_once: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut deadline: Option<Instant> = None;
    loop {
        match open_once() {
            Ok(v) => return Ok(v),
            Err(e) if is_block && e.raw_os_error() == Some(libc::EBUSY) => {
                let now = Instant::now();
                let dl = *deadline.get_or_insert_with(|| now + timeout);
                if now >= dl {
                    return Err(e);
                }
                let sleep_for = interval.min(dl.saturating_duration_since(now));
                std::thread::sleep(sleep_for);
            }
            Err(e) => return Err(e),
        }
    }
}

fn open_exclusive_inner(path: &Path, access: AccessMode) -> Result<BackingInner> {
    let (_, is_block) = stat_device_info(path)?;

    let flags = libc::O_CLOEXEC
        | if is_block {
            libc::O_DIRECT | libc::O_EXCL
        } else {
            0
        };
    let mut opts = OpenOptions::new();
    opts.read(true)
        .write(access == AccessMode::ReadWrite)
        .custom_flags(flags);
    let file = open_with_o_excl_retry(
        is_block,
        BLOCK_O_EXCL_RETRY_TIMEOUT,
        BLOCK_O_EXCL_RETRY_INTERVAL,
        || opts.open(path),
    )
    .map_err(|e| -> anyhow::Error {
        if is_block && e.raw_os_error() == Some(libc::EBUSY) {
            BackingOpenError::KernelExclusiveBusy {
                path: path.to_path_buf(),
            }
            .into()
        } else {
            let op = match access {
                AccessMode::ReadOnly => "open read-only",
                AccessMode::ReadWrite => "open read-write",
            };
            map_open_io_err(path, op, e).into()
        }
    })?;

    flock_exclusive_fd(&file, path)?;

    let identity = inspect_opened_identity(&file, path, is_block, "open")?;
    Ok(BackingInner { file, identity })
}

/// Open `path` exclusively with compile-time capability `M` ([`ReadOnly`] or
/// [`ReadWrite`]) for member I/O, formatting, or preflight checks.
///
/// Block devices are opened with `O_CLOEXEC | O_DIRECT | O_EXCL` plus
/// udev-tolerant `flock(LOCK_EX | LOCK_NB)`. Regular files are opened with
/// `O_CLOEXEC` plus udev-tolerant `flock(LOCK_EX | LOCK_NB)`.
pub fn open_exclusive_backing<M: AccessKind>(path: &Path) -> Result<ExclusiveBacking<M>> {
    let inner = open_exclusive_inner(path, M::MODE)?;
    Ok(ExclusiveBacking {
        inner,
        _access: PhantomData,
    })
}

/// Open `path` exclusively with runtime-selected `access`, returning
/// [`AnyExclusiveBacking`].
pub(crate) fn open_exclusive_backing_any(
    path: &Path,
    access: AccessMode,
) -> Result<AnyExclusiveBacking> {
    match access {
        AccessMode::ReadOnly => {
            open_exclusive_backing::<ReadOnly>(path).map(AnyExclusiveBacking::Ro)
        }
        AccessMode::ReadWrite => {
            open_exclusive_backing::<ReadWrite>(path).map(AnyExclusiveBacking::Rw)
        }
    }
}

fn open_exclusive_sorted_core<I, T>(
    items: &[I],
    path_of: impl Fn(&I) -> &Path,
    mut open_one: impl FnMut(&I) -> Result<(DeviceKey, T)>,
) -> Result<Vec<T>> {
    let mut order: Vec<(DeviceKey, usize)> = items
        .iter()
        .enumerate()
        .map(|(i, item)| Ok((stat_device_key(path_of(item))?, i)))
        .collect::<Result<_>>()?;
    order.sort_by_key(|&(key, i)| (key, i));
    if let Some(&[(key, i0), (_, i1)]) = order.windows(2).find(|w| w[0].0 == w[1].0) {
        anyhow::bail!(
            "duplicate target device ({key}) across {} and {}",
            path_of(&items[i0]).display(),
            path_of(&items[i1]).display(),
        );
    }

    let mut slots: Vec<Option<T>> = (0..items.len()).map(|_| None).collect();
    for (expected, i) in order {
        let (actual, handle) = open_one(&items[i])?;
        if actual != expected {
            return Err(BackingOpenError::DeviceChanged {
                path: path_of(&items[i]).to_path_buf(),
                detail: format!(
                    "changed identity before lock acquisition (expected {expected}, opened {actual})"
                ),
            }
            .into());
        }
        slots[i] = Some(handle);
    }
    Ok(slots.into_iter().map(Option::unwrap).collect())
}

/// Open `paths` exclusively with compile-time capability `M` in ascending
/// [`DeviceKey`] order, verifying each opened handle matches its pre-open
/// `DeviceKey` and returning handles in caller slice order.
pub fn open_exclusive_sorted<M: AccessKind>(
    paths: &[impl AsRef<Path>],
) -> Result<Vec<ExclusiveBacking<M>>> {
    open_exclusive_sorted_core(paths, AsRef::as_ref, |p| {
        let b = open_exclusive_backing::<M>(p.as_ref())?;
        Ok((b.key(), b))
    })
}

/// Open `(path, access)` targets exclusively in ascending [`DeviceKey`] order,
/// verifying each opened handle matches its pre-open `DeviceKey` and returning
/// handles in caller slice order.
pub fn open_exclusive_sorted_any(
    targets: &[(&Path, AccessMode)],
) -> Result<Vec<AnyExclusiveBacking>> {
    open_exclusive_sorted_core(
        targets,
        |(p, _)| *p,
        |&(path, access)| {
            let b = open_exclusive_backing_any(path, access)?;
            Ok((b.key(), b))
        },
    )
}

/// Open `path` strictly read-only and locklessly for discovery/inspection.
///
/// Block devices are opened with `O_RDONLY | O_CLOEXEC | O_DIRECT` (never
/// `flock`, never `O_EXCL`). Regular files are opened with `O_RDONLY | O_CLOEXEC`.
pub fn open_inspect_backing(path: &Path) -> Result<InspectBacking> {
    let (_, is_block) = stat_device_info(path)?;

    let flags = libc::O_CLOEXEC | if is_block { libc::O_DIRECT } else { 0 };
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(path)
        .map_err(|e| {
            anyhow::Error::new(map_open_io_err(path, "open read-only for inspection", e))
        })?;

    let identity = inspect_opened_identity(&file, path, is_block, "inspection open")?;
    Ok(InspectBacking {
        inner: BackingInner { file, identity },
    })
}

/// Canonical deduplication key for scanned block devices and regular test
/// files: `(major, minor)` for block nodes, `(st_dev, st_ino)` for regular
/// files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceKey {
    Block(u32, u32),
    File(u64, u64),
}

impl fmt::Display for DeviceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceKey::Block(major, minor) => write!(f, "block {major}:{minor}"),
            DeviceKey::File(dev, ino) => write!(f, "file dev={dev} ino={ino}"),
        }
    }
}

/// Extract `(major, minor)` from a raw `st_rdev` value.
pub(crate) fn rdev_major_minor(rdev: u64) -> (u32, u32) {
    let raw = rdev as libc::dev_t;
    (libc::major(raw), libc::minor(raw))
}

/// Classify a `stat(2)` metadata entry into `(DeviceKey, dev_num_pair, is_block)`.
pub fn device_key_for(md: &fs::Metadata) -> Option<(DeviceKey, (u32, u32), bool)> {
    let ft = md.file_type();
    if ft.is_block_device() {
        let (maj, min) = rdev_major_minor(md.rdev());
        Some((DeviceKey::Block(maj, min), (maj, min), true))
    } else if ft.is_file() {
        let dev = md.dev();
        let ino = md.ino();
        let dev_num = (
            (dev as u32) ^ ((dev >> 32) as u32),
            (ino as u32) ^ ((ino >> 32) as u32),
        );
        Some((DeviceKey::File(dev, ino), dev_num, false))
    } else {
        None
    }
}

/// Parse a Linux sysfs/mountinfo `major:minor` device number string (e.g. `"8:0"`).
pub(crate) fn parse_sysfs_dev_num(s: &str) -> Option<(u32, u32)> {
    let (maj_s, min_s) = s.trim().split_once(':')?;
    let maj_s = maj_s.trim();
    let min_s = min_s.trim();
    if maj_s.is_empty()
        || min_s.is_empty()
        || !maj_s.bytes().all(|b| b.is_ascii_digit())
        || !min_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((maj_s.parse().ok()?, min_s.parse().ok()?))
}

/// Read `DEVNAME=<name>` from `<sys_dir>/uevent`.
pub(crate) fn read_sysfs_devname(dir: &Path) -> Option<String> {
    let uevent = fs::read_to_string(dir.join("uevent")).ok()?;
    uevent
        .lines()
        .find_map(|line| line.strip_prefix("DEVNAME="))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// True if `path` is a Linux kernel block partition node (has
/// `/sys/dev/block/<maj>:<min>/partition`).
pub fn is_block_partition(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else {
        return false;
    };
    if !md.file_type().is_block_device() {
        return false;
    }
    let (maj, min) = rdev_major_minor(md.rdev());
    PathBuf::from(format!("/sys/dev/block/{maj}:{min}/partition")).exists()
}

/// If `<sysfs_root>/dev/block/<maj>:<min>` is a partition node, return its parent
/// whole-disk `(major, minor)`.
pub(crate) fn resolve_parent_dev_num_in(
    sysfs_root: &Path,
    maj: u32,
    min: u32,
) -> Option<(u32, u32)> {
    let sys_node = sysfs_root.join("dev/block").join(format!("{maj}:{min}"));
    if !sys_node.join("partition").exists() {
        return None;
    }
    // Canonicalize symlink first so `.parent()` walks the real sysfs hierarchy
    // (e.g. `/sys/devices/.../block/sda/sda1` -> `/sys/devices/.../block/sda`).
    let real_sys = fs::canonicalize(&sys_node).unwrap_or(sys_node);
    let raw = fs::read_to_string(real_sys.parent()?.join("dev")).ok()?;
    parse_sysfs_dev_num(&raw)
}

/// If `/sys/dev/block/<maj>:<min>` is a partition node, return its parent
/// whole-disk `(major, minor)`.
pub(crate) fn resolve_parent_dev_num(maj: u32, min: u32) -> Option<(u32, u32)> {
    resolve_parent_dev_num_in(Path::new("/sys"), maj, min)
}

/// Collect the target `(major, minor)`, its parent whole disk (if target is a
/// partition), and all of its child partitions (if target is a whole disk).
pub(crate) fn collect_related_block_devs_in(
    sysfs_root: &Path,
    major: u32,
    minor: u32,
) -> BTreeSet<(u32, u32)> {
    let mut devs = BTreeSet::new();
    devs.insert((major, minor));

    if let Some(parent) = resolve_parent_dev_num_in(sysfs_root, major, minor) {
        devs.insert(parent);
    }

    let node = sysfs_root
        .join("dev/block")
        .join(format!("{major}:{minor}"));
    if let Ok(entries) = fs::read_dir(&node) {
        for entry in entries.flatten() {
            let child = entry.path();
            if child.is_dir()
                && child.join("partition").exists()
                && let Ok(raw) = fs::read_to_string(child.join("dev"))
                && let Some(cm) = parse_sysfs_dev_num(&raw)
            {
                devs.insert(cm);
            }
        }
    }

    devs
}

/// Read sorted sysfs consumer names under `<sysfs_root>/dev/block/<maj>:<min>/holders/`.
pub(crate) fn read_sysfs_holders_in(sysfs_root: &Path, major: u32, minor: u32) -> Vec<String> {
    let holders_dir = sysfs_root
        .join("dev/block")
        .join(format!("{major}:{minor}"))
        .join("holders");
    let Ok(entries) = fs::read_dir(&holders_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Stat `path` (following symlinks) and return `(DeviceKey::Block, major, minor)`
/// only if it resolves to a Linux block device node.
fn stat_block_device(path: &Path) -> Option<(DeviceKey, u32, u32)> {
    let md = fs::metadata(path).ok()?;
    match device_key_for(&md)? {
        (key @ DeviceKey::Block(maj, min), _, true) => Some((key, maj, min)),
        _ => None,
    }
}

/// True if `path` is a Linux block device with at least one sysfs holder under
/// `/sys/dev/block/<maj>:<min>/holders/` (e.g. a backing `loop*` or raw disk
/// claimed by a stacked `dm-*` or `md*` device).
pub fn has_sysfs_holders(path: &Path) -> bool {
    let Some((_, maj, min)) = stat_block_device(path) else {
        return false;
    };
    !read_sysfs_holders_in(Path::new("/sys"), maj, min).is_empty()
}

/// Collect sorted, deduplicated sysfs consumer names under
/// `<sysfs_root>/dev/block/<maj>:<min>/holders/` across `(major, minor)` and
/// all related block devices (parent whole disk and child partitions).
pub(crate) fn sysfs_holders_in(sysfs_root: &Path, major: u32, minor: u32) -> Vec<String> {
    let mut holders = BTreeSet::new();
    for (r_maj, r_min) in collect_related_block_devs_in(sysfs_root, major, minor) {
        holders.extend(read_sysfs_holders_in(sysfs_root, r_maj, r_min));
    }
    holders.into_iter().collect()
}

/// Collect sorted, deduplicated sysfs holder names (e.g. `dm-0`, `md0`) for
/// `path` and any related block devices (parent whole disk or child
/// partitions, such as `/dev/ublkbNp1`). Returns an empty `Vec` for non-block
/// or missing paths.
pub fn sysfs_holders(path: &Path) -> Vec<String> {
    let Some((_, maj, min)) = stat_block_device(path) else {
        return Vec::new();
    };
    sysfs_holders_in(Path::new("/sys"), maj, min)
}

fn is_safe_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.bytes().any(|b| b == b'/' || b == b'\0')
}

/// Enumerate non-virtual, non-zero-sized whole block devices under `sys_block`,
/// returning sorted `/dev/...` paths under `dev_root` deduplicated by
/// [`DeviceKey`] (or canonical path when `stat` cannot classify a node).
///
/// For device-mapper entries carrying a safe `dm/name`, resolves O(1) to
/// `<dev_root>/mapper/<dm_name>` when its [`DeviceKey`] matches `dev_path`,
/// falling back to `dev_path` otherwise.
pub(crate) fn scan_whole_block_devices_in(sys_block: &Path, dev_root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(sys_block) else {
        return Vec::new();
    };
    let mut names: Vec<(String, PathBuf)> = entries
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    names.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::new();
    let mut seen_keys = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();

    for (entry_name, entry_path) in names {
        if entry_name.starts_with("ram")
            || entry_name.starts_with("zram")
            || entry_name.starts_with("ublkb")
            || entry_name.starts_with("fd")
            || entry_name.starts_with("sr")
        {
            continue;
        }
        let Ok(size_str) = fs::read_to_string(entry_path.join("size")) else {
            continue;
        };
        let Ok(sectors) = size_str.trim().parse::<u64>() else {
            continue;
        };
        if sectors == 0 {
            continue;
        }

        let dev_name = read_sysfs_devname(&entry_path).unwrap_or(entry_name);
        let dev_path = dev_root.join(dev_name);
        if !dev_path.exists() {
            continue;
        }

        let (unique, key_opt) = match fs::metadata(&dev_path)
            .ok()
            .and_then(|md| device_key_for(&md))
        {
            Some((key, _, _)) => (seen_keys.insert(key), Some(key)),
            None => {
                let canon = fs::canonicalize(&dev_path).unwrap_or_else(|_| dev_path.clone());
                (seen_paths.insert(canon), None)
            }
        };
        if !unique {
            continue;
        }

        let emit_path = key_opt
            .and_then(|key| {
                let raw_name = fs::read_to_string(entry_path.join("dm/name")).ok()?;
                let dm_name = raw_name.trim();
                if !is_safe_single_filename(dm_name) {
                    return None;
                }
                let candidate = dev_root.join("mapper").join(dm_name);
                let (cand_key, _, _) = fs::metadata(&candidate)
                    .ok()
                    .and_then(|md| device_key_for(&md))?;
                (cand_key == key).then_some(candidate)
            })
            .unwrap_or(dev_path);
        out.push(emit_path);
    }

    out
}

/// Enumerate non-virtual, non-zero-sized whole block devices on the host
/// (`/sys/block` -> `/dev/...`).
pub(crate) fn scan_whole_block_devices() -> Vec<PathBuf> {
    scan_whole_block_devices_in(Path::new("/sys/block"), Path::new("/dev"))
}

/// Verified GPT identity of a Linux kernel block partition node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelPartitionIdentity {
    pub part_uuid: PartUuid,
    pub gpt_type_guid: String,
    pub disk_guid: String,
    pub len_bytes: u64,
}

/// Linux sysfs `/sys/dev/block/<maj>:<min>/{start,size}` values are ALWAYS
/// reported in 512-byte sectors, even on 4Kn disks.
const SYSFS_SECTOR_BYTES: u64 = 512;

/// Pure verification of a kernel partition node's sysfs
/// `(part_num, start_512, size_512)` against its parent whole disk's parsed
/// [`GptTable`]. Rejects stale kernel partition tables whenever the sysfs byte
/// range does not exactly match the GPT entry's byte bounds.
pub(crate) fn verify_kernel_partition_in_gpt(
    gpt: &GptTable,
    part_num: u32,
    sysfs_start_sectors: u64,
    sysfs_size_sectors: u64,
) -> Option<KernelPartitionIdentity> {
    let part = gpt.partition_for_kernel_slot(part_num)?;
    let sysfs_start_bytes = sysfs_start_sectors.checked_mul(SYSFS_SECTOR_BYTES)?;
    let sysfs_len_bytes = sysfs_size_sectors.checked_mul(SYSFS_SECTOR_BYTES)?;
    let gpt_start_bytes = part.start_bytes(gpt.logical_bs);
    let gpt_len_bytes = part.len_bytes(gpt.logical_bs);
    if sysfs_start_bytes != gpt_start_bytes || sysfs_len_bytes != gpt_len_bytes {
        log::warn!(
            "stale kernel partition slot {part_num}: sysfs [{sysfs_start_bytes}..+{sysfs_len_bytes}] \
             != parent GPT [{gpt_start_bytes}..+{gpt_len_bytes}]"
        );
        return None;
    }
    let part_uuid = part.part_uuid_typed()?;
    Some(KernelPartitionIdentity {
        part_uuid,
        gpt_type_guid: part.type_guid_str(),
        disk_guid: gpt.disk_guid_str(),
        len_bytes: gpt_len_bytes,
    })
}

/// Look up and verify the GPT identity of a kernel block partition node under
/// custom `sysfs_root` / `dev_root` trees.
pub(crate) fn lookup_kernel_partition_table_in(
    sysfs_root: &Path,
    dev_root: &Path,
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<KernelPartitionIdentity> {
    let part_dir = sysfs_root.join("dev/block").join(format!("{maj}:{min}"));
    let part_num: u32 = fs::read_to_string(part_dir.join("partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let sysfs_start: u64 = fs::read_to_string(part_dir.join("start"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let sysfs_size: u64 = fs::read_to_string(part_dir.join("size"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let parent_dir = sysfs_root
        .join("dev/block")
        .join(format!("{}:{}", parent.0, parent.1));
    let devname = read_sysfs_devname(&parent_dir)?;
    let parent_backing = open_inspect_backing(&dev_root.join(devname)).ok()?;
    let gpt = try_read_gpt_any_lbs(
        parent_backing.as_file(),
        parent_backing.len_bytes(),
        u64::from(parent_backing.logical_bs()),
        parent_backing.is_block(),
    )?;
    verify_kernel_partition_in_gpt(&gpt, part_num, sysfs_start, sysfs_size)
}

/// Best-effort lookup of verified GPT identity for a Linux kernel block
/// partition node by reading its parent whole disk's GPT and cross-checking
/// `/sys/dev/block/<maj>:<min>/{start,size}` (in 512-byte sectors).
pub(crate) fn lookup_kernel_partition_table(
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<KernelPartitionIdentity> {
    lookup_kernel_partition_table_in(Path::new("/sys"), Path::new("/dev"), maj, min, parent)
}

/// Fill `buf` with cryptographic random bytes from Linux `getrandom(2)`,
/// retrying on `EINTR` and looping on short reads (no `/dev/urandom` open).
pub(crate) fn fill_random_bytes(buf: &mut [u8]) -> Result<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        let rem = &mut buf[offset..];
        // Safety: `rem.as_mut_ptr()` points to `rem.len()` valid writable bytes.
        let rc = unsafe { libc::getrandom(rem.as_mut_ptr().cast(), rem.len(), 0) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err).context("getrandom(2) failed");
        }
        if rc == 0 {
            bail!("getrandom(2) returned 0 bytes");
        }
        offset += rc as usize;
    }
    Ok(())
}

/// Best-effort lookup of verified GPT identity for a Linux kernel block
/// partition node by its already-opened `(major, minor)` device number,
/// resolving the parent whole disk via sysfs with zero `&Path` re-stat.
pub fn lookup_kernel_partition_for_dev(dev_num: (u32, u32)) -> Option<KernelPartitionIdentity> {
    let parent = resolve_parent_dev_num(dev_num.0, dev_num.1)?;
    lookup_kernel_partition_table(dev_num.0, dev_num.1, parent)
}

/// Typed failure returned by [`verified_kernel_partition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum KernelPartVerifyError {
    MissingParentGpt,
    TypeMismatch { expected: String, got: String },
    PartUuidMismatch { expected: PartUuid, got: PartUuid },
}

/// Resolve and verify a kernel partition node's parent GPT entry against
/// optional expected `GPT` type GUID and `PARTUUID`.
pub(crate) fn verified_kernel_partition(
    dev_num: (u32, u32),
    expected_type_guid: Option<&str>,
    expected_part_uuid: Option<PartUuid>,
) -> std::result::Result<KernelPartitionIdentity, KernelPartVerifyError> {
    let id =
        lookup_kernel_partition_for_dev(dev_num).ok_or(KernelPartVerifyError::MissingParentGpt)?;
    if let Some(expected) = expected_type_guid
        && !crate::disk::identity_bind::guid_eq(&id.gpt_type_guid, expected)
    {
        return Err(KernelPartVerifyError::TypeMismatch {
            expected: expected.to_string(),
            got: id.gpt_type_guid,
        });
    }
    if let Some(expected) = expected_part_uuid
        && id.part_uuid != expected
    {
        return Err(KernelPartVerifyError::PartUuidMismatch {
            expected,
            got: id.part_uuid,
        });
    }
    Ok(id)
}

/// Acquire a non-blocking exclusive `flock(LOCK_EX | LOCK_NB)` on an already
/// opened `File` (udev-tolerant retry).
pub(crate) fn flock_exclusive_fd(file: &File, path: &Path) -> Result<()> {
    if let Err(err) = ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file) {
        if err.kind() == io::ErrorKind::WouldBlock {
            return Err(BackingOpenError::FlockContention {
                path: path.to_path_buf(),
            }
            .into());
        }
        return Err(BackingOpenError::Io {
            path: path.to_path_buf(),
            op: "flock(LOCK_EX | LOCK_NB)",
            source: err,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::extract_production_lines;
    use ferraid_core::blockdev::BlockDev;

    #[test]
    fn parse_sysfs_dev_num_handles_valid_and_invalid_strings() {
        assert_eq!(parse_sysfs_dev_num("8:0"), Some((8, 0)));
        assert_eq!(parse_sysfs_dev_num("259:12\n"), Some((259, 12)));
        assert_eq!(parse_sysfs_dev_num("259:00"), Some((259, 0)));
        assert_eq!(parse_sysfs_dev_num("bad"), None);
        assert_eq!(parse_sysfs_dev_num("8:"), None);
        assert_eq!(parse_sysfs_dev_num(":0"), None);
        assert_eq!(parse_sysfs_dev_num("+8:0"), None);
    }

    #[test]
    fn open_exclusive_backing_rw_ro_flock_contention_and_clone_file_dev() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("member.img");
        fs::File::create(&path).unwrap().set_len(16 * 1024).unwrap();

        let rw = open_exclusive_backing::<ReadWrite>(&path).unwrap();
        assert_eq!(rw.access(), AccessMode::ReadWrite);
        assert!(!rw.is_block());
        assert!(!rw.is_partition());
        assert_eq!(rw.len_bytes(), 16 * 1024);
        assert_eq!(rw.logical_bs(), 512);
        assert_eq!(rw.physical_bs(), 4096);
        assert_eq!(rw.identity().logical_bs, 512);
        assert_eq!(rw.identity().physical_bs, 4096);

        // Second exclusive open (RW or RO) fails with typed BackingOpenError::FlockContention.
        let err_rw = open_exclusive_backing::<ReadWrite>(&path)
            .err()
            .expect("expected flock contention");
        assert!(
            matches!(
                err_rw.downcast_ref::<BackingOpenError>(),
                Some(BackingOpenError::FlockContention { .. })
            ),
            "unexpected error: {err_rw:#}"
        );
        assert!(
            err_rw
                .downcast_ref::<BackingOpenError>()
                .unwrap()
                .is_lock_contention()
        );
        let err_ro = open_exclusive_backing::<ReadOnly>(&path)
            .err()
            .expect("expected flock contention");
        assert!(
            matches!(
                err_ro.downcast_ref::<BackingOpenError>(),
                Some(BackingOpenError::FlockContention { .. })
            ),
            "unexpected error: {err_ro:#}"
        );

        let fdev = rw.clone_file_dev().unwrap();
        assert_eq!(fdev.io_align(), 512);
        assert_eq!(fdev.len_bytes(), 16 * 1024);
        drop(fdev);
        drop(rw);

        // Reopen RO after release succeeds, and AnyExclusiveBacking::as_rw returns None for RO.
        let ro = open_exclusive_backing::<ReadOnly>(&path).unwrap();
        assert_eq!(ro.access(), AccessMode::ReadOnly);
        let any_ro: AnyExclusiveBacking = ro.into();
        assert!(any_ro.as_rw().is_none());
        let fdev = any_ro.into_file_dev().unwrap();
        assert_eq!(fdev.len_bytes(), 16 * 1024);
        drop(fdev);

        // Missing path and directory target produce typed BackingOpenError variants.
        let missing = open_exclusive_backing::<ReadOnly>(&dir.path().join("missing.img"))
            .err()
            .expect("missing path must fail");
        assert!(matches!(
            missing.downcast_ref::<BackingOpenError>(),
            Some(BackingOpenError::NotFound { .. })
        ));
        let not_file = open_inspect_backing(dir.path())
            .err()
            .expect("directory must fail");
        assert!(matches!(
            not_file.downcast_ref::<BackingOpenError>(),
            Some(BackingOpenError::NotBlockOrFile { .. })
        ));
    }

    #[test]
    fn open_inspect_backing_succeeds_under_exclusive_lock_and_read_aligned_at() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inspect.img");
        let len = 16 * 1024usize;
        let f = fs::File::create(&path).unwrap();
        f.set_len(len as u64).unwrap();
        let pattern: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8)
            .collect();
        f.write_all_at(&pattern, 0).unwrap();
        drop(f);

        let _excl = open_exclusive_backing::<ReadWrite>(&path).unwrap();
        let insp = open_inspect_backing(&path).unwrap();
        assert!(!insp.is_block());
        assert_eq!(insp.len_bytes(), len as u64);
        assert_eq!(insp.logical_bs(), 512);
        assert_eq!(insp.physical_bs(), 4096);
        assert_eq!(insp.identity().logical_bs, 512);
        assert_eq!(insp.identity().physical_bs, 4096);

        // Empty read is a no-op.
        read_aligned_at(insp.as_file(), u64::from(insp.logical_bs()), 123, &mut []).unwrap();

        // Unaligned offset & length crossing a 4096-byte page boundary (both 512 and 4096 align).
        let off = 4096 - 137;
        let mut dst = vec![0u8; 500];
        read_aligned_at(insp.as_file(), 4096, off as u64, &mut dst).unwrap();
        assert_eq!(&dst[..], &pattern[off..off + 500]);

        read_aligned_at(insp.as_file(), u64::from(insp.logical_bs()), 513, &mut dst).unwrap();
        assert_eq!(&dst[..], &pattern[513..513 + 500]);
    }

    #[test]
    fn scan_whole_block_devices_in_filters_virtual_and_zero_size() {
        let dir = tempfile::tempdir().unwrap();
        let sys_block = dir.path().join("sys/block");
        let dev_root = dir.path().join("dev");
        fs::create_dir_all(&sys_block).unwrap();
        fs::create_dir_all(&dev_root).unwrap();

        let add = |name: &str, sectors: u64, devname: Option<&str>| {
            let entry = sys_block.join(name);
            fs::create_dir_all(&entry).unwrap();
            fs::write(entry.join("size"), format!("{sectors}\n")).unwrap();
            if let Some(dn) = devname {
                fs::write(entry.join("uevent"), format!("DEVNAME={dn}\n")).unwrap();
                fs::write(dev_root.join(dn), b"").unwrap();
            } else {
                fs::write(dev_root.join(name), b"").unwrap();
            }
        };

        // Filtered out by prefix or zero size.
        add("ram0", 1024, None);
        add("zram0", 1024, None);
        add("ublkb0", 1024, None);
        add("fd0", 1024, None);
        add("sr0", 1024, None);
        add("loop0", 0, None);

        // Kept even when `holders/` is non-empty: shadowed held backing disks
        // (e.g. `loop2` under `dm-0`) are suppressed selectively by
        // `probe::suppress_shadowed_held_disks` once GPT UUIDs are known so
        // unshadowed held pool members still surface `O_EXCL` / EBUSY instead
        // of appearing missing.
        add("loop2", 2048, None);
        fs::create_dir_all(sys_block.join("loop2/holders")).unwrap();
        fs::write(sys_block.join("loop2/holders/dm-0"), b"").unwrap();

        // Kept (empty holders/ directory is unheld).
        add("sda", 2048, None);
        fs::create_dir_all(sys_block.join("sda/holders")).unwrap();
        add("nvme0n1", 4096, None);
        add("loop1", 2048, None);
        add("dm-0", 4096, Some("dm-0"));

        // Missing /dev node skipped.
        let ghost = sys_block.join("sdb");
        fs::create_dir_all(&ghost).unwrap();
        fs::write(ghost.join("size"), "2048\n").unwrap();

        let found = scan_whole_block_devices_in(&sys_block, &dev_root);
        let expected = vec![
            dev_root.join("dm-0"),
            dev_root.join("loop1"),
            dev_root.join("loop2"),
            dev_root.join("nvme0n1"),
            dev_root.join("sda"),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn extract_production_lines_keeps_code_after_inline_cfg_test_items() {
        let sample = "\
use a::b;
#[cfg(test)]
use test_only::helper;
pub fn prod_after_use() {
    let _ = File::open(\"caught1\");
}
#[cfg(test)]
fn test_helper<'a>(x: &'a str) {
    let _ = \"{\";
    let _ = File::open(\"ignored_helper\");
}
pub fn prod_after_fn() {
    let _ = fs::write(\"caught2\", b\"x\");
}
#[cfg(test)]
mod tests {
    fn t() {
        let _ = File::open(\"ignored_mod\");
    }
}
";
        let prod = extract_production_lines(sample);
        let text: Vec<&str> = prod.iter().map(|(_, l)| l.trim()).collect();
        assert!(text.contains(&"let _ = File::open(\"caught1\");"));
        assert!(text.contains(&"let _ = fs::write(\"caught2\", b\"x\");"));
        assert!(!text.iter().any(|l| l.contains("ignored_helper")));
        assert!(!text.iter().any(|l| l.contains("ignored_mod")));
    }

    #[test]
    fn fill_random_bytes_returns_non_trivial_entropy() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        fill_random_bytes(&mut a).unwrap();
        fill_random_bytes(&mut b).unwrap();
        assert_ne!(a, [0u8; 32]);
        assert_ne!(a, b);
    }

    fn visit_production_lines(
        crates_dir: &Path,
        dir: &Path,
        skip_rel: &impl Fn(&str) -> bool,
        on_line: &mut impl FnMut(&str, &Path, usize, &str),
    ) {
        let entries = fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("failed to read source dir {}: {e}", dir.display()));
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit_production_lines(crates_dir, &path, skip_rel, on_line);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let file_name = path.file_name().and_then(|n| n.to_str());
            if matches!(file_name, Some("tests.rs" | "test_support.rs"))
                || file_name.is_some_and(|n| n.ends_with("_tests.rs"))
            {
                continue;
            }
            let rel = path
                .strip_prefix(crates_dir)
                .ok()
                .and_then(Path::to_str)
                .unwrap_or("");
            if skip_rel(rel) {
                continue;
            }
            let Ok(src) = fs::read_to_string(&path) else {
                continue;
            };
            let mut in_block_comment = 0usize;
            for (lineno, line) in extract_production_lines(&src) {
                let mut rest = line;
                let mut code = String::new();
                while !rest.is_empty() {
                    if in_block_comment > 0 {
                        match (rest.find("/*"), rest.find("*/")) {
                            (Some(open), Some(close)) if open < close => {
                                in_block_comment += 1;
                                rest = &rest[open + 2..];
                            }
                            (_, Some(close)) => {
                                in_block_comment -= 1;
                                rest = &rest[close + 2..];
                            }
                            (Some(open), None) => {
                                in_block_comment += 1;
                                rest = &rest[open + 2..];
                            }
                            (None, None) => break,
                        }
                    } else if let Some(open) = rest.find("/*") {
                        let line_comment = rest.find("//");
                        if line_comment.is_some_and(|lc| lc < open) {
                            code.push_str(&rest[..line_comment.unwrap()]);
                            break;
                        }
                        code.push_str(&rest[..open]);
                        code.push(' ');
                        in_block_comment += 1;
                        rest = &rest[open + 2..];
                    } else {
                        code.push_str(rest.split_once("//").map_or(rest, |(c, _)| c));
                        break;
                    }
                }
                let code = code.trim();
                if code.is_empty() {
                    continue;
                }
                on_line(rel, &path, lineno, code);
            }
        }
    }

    #[test]
    fn no_unwrapped_file_dev_opens_in_production() {
        let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut hits = Vec::new();
        for krate in ["ferraid-datapath", "ferraid-control"] {
            let src_dir = crates_dir.join(krate).join("src");
            assert!(
                src_dir.is_dir(),
                "expected crate source dir {}",
                src_dir.display()
            );
            visit_production_lines(
                crates_dir,
                &src_dir,
                &|rel| rel == "ferraid-datapath/src/disk/device.rs",
                &mut |rel, path, lineno, code| {
                    let allow_raw_open = matches!(
                        rel,
                        "ferraid-datapath/src/disk/fs_atomic.rs"
                            | "ferraid-datapath/src/disk/pool_lock.rs"
                            | "ferraid-datapath/src/ublk/passthrough.rs"
                    );
                    if code.contains("FileDev::open(") || code.contains("FileDev::open_locked(") {
                        hits.push(format!("{}:{lineno}: {code}", path.display()));
                    }
                    if !allow_raw_open
                        && (code.contains("OpenOptions::new(")
                            || code.contains("File::open(")
                            || code.contains("File::create(")
                            || code.contains("File::create_new(")
                            || code.contains("File::options(")
                            || code.contains("fs::write("))
                    {
                        hits.push(format!(
                            "{}:{lineno}: disallowed raw file open/write: {code}",
                            path.display()
                        ));
                    }
                },
            );
        }
        assert!(
            hits.is_empty(),
            "found unwrapped FileDev::open / FileDev::open_locked or raw file opens/writes in production code:\n{}",
            hits.join("\n")
        );
    }

    #[test]
    fn no_unwrapped_unfilled_buf_io_slice_in_production() {
        let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut hits = Vec::new();
        for krate in [
            "ferraid-parity",
            "ferraid-core",
            "ferraid-proto",
            "ferraid-datapath",
            "ferraid-control",
            "ferraid-cli",
            "ferraid-sim",
        ] {
            let src_dir = crates_dir.join(krate).join("src");
            assert!(
                src_dir.is_dir(),
                "expected crate source dir {}",
                src_dir.display()
            );
            visit_production_lines(
                crates_dir,
                &src_dir,
                &|rel| {
                    matches!(
                        rel,
                        "ferraid-core/src/file_dev.rs" | "ferraid-sim/src/dev.rs"
                    )
                },
                &mut |_, path, lineno, code| {
                    if code.contains(".as_mut_slice_for_io")
                        || code.contains("::as_mut_slice_for_io")
                    {
                        hits.push(format!("{}:{lineno}: {code}", path.display()));
                    }
                },
            );
        }
        assert!(
            hits.is_empty(),
            "found disallowed UnfilledBuf::as_mut_slice_for_io calls in production code \
             (allowlisted only in BlockDev::read_at implementations: \
             ferraid-core/src/file_dev.rs, ferraid-sim/src/dev.rs):\n{}",
            hits.join("\n")
        );
    }

    #[test]
    fn kernel_partition_lookup_cross_checks_sysfs_512b_sectors_including_4kn() {
        use crate::disk::gpt::{
            GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, write_gpt_layout,
        };

        for &lbs in &[512u64, 4096u64] {
            let dir = tempfile::tempdir().unwrap();
            let sys_root = dir.path().join("sys");
            let dev_root = dir.path().join("dev");
            fs::create_dir_all(sys_root.join("dev/block/8:0")).unwrap();
            fs::create_dir_all(sys_root.join("dev/block/8:3")).unwrap();
            fs::create_dir_all(&dev_root).unwrap();

            let dev_len = 16u64 << 20;
            let disk_path = dev_root.join("sda");
            let disk_file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&disk_path)
                .unwrap();
            disk_file.set_len(dev_len).unwrap();

            let part_start_bytes = 2u64 << 20;
            let part_len_bytes = 4u64 << 20;
            let part_uuid = generate_gpt_uuid().unwrap();
            let disk_guid = generate_gpt_uuid().unwrap();
            let spec = GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid,
                first_lba: part_start_bytes / lbs,
                last_lba: (part_start_bytes + part_len_bytes) / lbs - 1,
                attributes: 0,
                name: "data-slot3".into(),
            };
            let written = write_gpt_layout(&disk_file, dev_len, lbs, disk_guid, &[spec]).unwrap();
            drop(disk_file);

            fs::write(sys_root.join("dev/block/8:0/uevent"), "DEVNAME=sda\n").unwrap();
            fs::write(sys_root.join("dev/block/8:3/partition"), "3\n").unwrap();

            // Exact sysfs 512-byte sector bounds MUST match even on 4Kn GPT!
            let start_512 = part_start_bytes / 512;
            let size_512 = part_len_bytes / 512;
            fs::write(
                sys_root.join("dev/block/8:3/start"),
                format!("{start_512}\n"),
            )
            .unwrap();
            fs::write(sys_root.join("dev/block/8:3/size"), format!("{size_512}\n")).unwrap();

            let id = lookup_kernel_partition_table_in(&sys_root, &dev_root, 8, 3, (8, 0))
                .expect("matching 512B sysfs bounds must succeed");
            assert_eq!(
                id.part_uuid,
                written.partitions[0].part_uuid_typed().unwrap()
            );
            assert_eq!(id.disk_guid, written.disk_guid_str());

            // Mismatched sysfs start (e.g., stale kernel partition table) rejected.
            fs::write(
                sys_root.join("dev/block/8:3/start"),
                format!("{}\n", start_512 + 1),
            )
            .unwrap();
            assert!(
                lookup_kernel_partition_table_in(&sys_root, &dev_root, 8, 3, (8, 0)).is_none(),
                "mismatched sysfs start must reject stale kernel partition (lbs={lbs})"
            );

            // On 4Kn, raw 4096-byte LBAs in sysfs would NOT match 512-byte sector math.
            if lbs == 4096 {
                fs::write(
                    sys_root.join("dev/block/8:3/start"),
                    format!("{}\n", part_start_bytes / 4096),
                )
                .unwrap();
                fs::write(
                    sys_root.join("dev/block/8:3/size"),
                    format!("{}\n", part_len_bytes / 4096),
                )
                .unwrap();
                assert!(
                    lookup_kernel_partition_table_in(&sys_root, &dev_root, 8, 3, (8, 0)).is_none(),
                    "4Kn sysfs values must always be scaled by 512, never logical_bs"
                );
            }

            // Mismatched sysfs size rejected.
            fs::write(
                sys_root.join("dev/block/8:3/start"),
                format!("{start_512}\n"),
            )
            .unwrap();
            fs::write(
                sys_root.join("dev/block/8:3/size"),
                format!("{}\n", size_512 - 8),
            )
            .unwrap();
            assert!(
                lookup_kernel_partition_table_in(&sys_root, &dev_root, 8, 3, (8, 0)).is_none(),
                "mismatched sysfs size must reject stale kernel partition (lbs={lbs})"
            );
        }
    }

    #[test]
    fn scan_whole_block_devices_in_resolves_verified_dm_mapper_names_and_falls_back() {
        let dir = tempfile::tempdir().unwrap();
        let sys_block = dir.path().join("sys/block");
        let dev_root = dir.path().join("dev");
        let mapper_dir = dev_root.join("mapper");
        fs::create_dir_all(&sys_block).unwrap();
        fs::create_dir_all(&mapper_dir).unwrap();

        let add = |name: &str, dm_name: Option<&str>| {
            let entry = sys_block.join(name);
            fs::create_dir_all(&entry).unwrap();
            fs::write(entry.join("size"), "4096\n").unwrap();
            fs::write(dev_root.join(name), b"").unwrap();
            if let Some(dm) = dm_name {
                fs::create_dir_all(entry.join("dm")).unwrap();
                fs::write(entry.join("dm/name"), format!("{dm}\n")).unwrap();
            }
        };

        // dm-0: valid dm/name with matching mapper symlink -> emits dev_root/mapper/demo-d0.
        add("dm-0", Some("demo-d0"));
        std::os::unix::fs::symlink(dev_root.join("dm-0"), mapper_dir.join("demo-d0")).unwrap();

        // dm-1: unsafe path traversal dm/name -> falls back to dev_root/dm-1 even if target exists.
        add("dm-1", Some("../escape"));
        std::os::unix::fs::symlink(dev_root.join("dm-1"), dev_root.join("escape")).unwrap();

        // dm-2: mapper symlink points to a different backing node -> falls back to dev_root/dm-2.
        add("dm-2", Some("demo-stale"));
        let other = dev_root.join("other");
        fs::write(&other, b"").unwrap();
        std::os::unix::fs::symlink(&other, mapper_dir.join("demo-stale")).unwrap();

        // dm-3: valid dm/name but no mapper entry -> falls back to dev_root/dm-3.
        add("dm-3", Some("demo-missing"));

        // sda: normal non-dm block device -> returns dev_root/sda.
        add("sda", None);

        let found = scan_whole_block_devices_in(&sys_block, &dev_root);
        let expected = vec![
            mapper_dir.join("demo-d0"),
            dev_root.join("dm-1"),
            dev_root.join("dm-2"),
            dev_root.join("dm-3"),
            dev_root.join("sda"),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn has_sysfs_holders_returns_false_for_non_block_and_missing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("data0.img");
        fs::write(&img, b"img").unwrap();
        let missing = dir.path().join("missing.img");

        assert!(!has_sysfs_holders(&img));
        assert!(!has_sysfs_holders(&missing));
        assert!(sysfs_holders(&img).is_empty());
        assert!(sysfs_holders(&missing).is_empty());
    }

    #[test]
    fn sysfs_holders_in_collects_and_deduplicates_whole_disk_and_child_partition_holders() {
        let dir = tempfile::tempdir().unwrap();
        let sys_root = dir.path().join("sys");
        let whole = sys_root.join("dev/block/259:0");
        let part_child = whole.join("ublkb0p1");
        let part_dev = sys_root.join("dev/block/259:1");

        fs::create_dir_all(whole.join("holders")).unwrap();
        fs::create_dir_all(&part_child).unwrap();
        fs::create_dir_all(part_dev.join("holders")).unwrap();

        fs::write(part_child.join("partition"), "1\n").unwrap();
        fs::write(part_child.join("dev"), "259:1\n").unwrap();

        assert!(sysfs_holders_in(&sys_root, 259, 0).is_empty());

        // Holder on child partition only (e.g. LUKS on /dev/ublkb0p1).
        fs::write(part_dev.join("holders/dm-2"), b"").unwrap();
        assert_eq!(sysfs_holders_in(&sys_root, 259, 0), vec!["dm-2"]);

        // Holders on both whole disk and child partition are sorted and deduplicated.
        fs::write(whole.join("holders/md0"), b"").unwrap();
        fs::write(whole.join("holders/dm-0"), b"").unwrap();
        fs::write(part_dev.join("holders/dm-0"), b"").unwrap();
        assert_eq!(
            sysfs_holders_in(&sys_root, 259, 0),
            vec!["dm-0", "dm-2", "md0"]
        );
    }

    #[test]
    fn open_with_o_excl_retry_recovers_transient_block_ebusy_and_fails_closed_otherwise() {
        // Transient block EBUSY recovers once delayed_fput releases the device.
        let mut attempts = 0usize;
        let ok = open_with_o_excl_retry(
            true,
            Duration::from_millis(200),
            Duration::from_millis(5),
            || {
                attempts += 1;
                if attempts < 3 {
                    Err(io::Error::from_raw_os_error(libc::EBUSY))
                } else {
                    Ok(42usize)
                }
            },
        )
        .unwrap();
        assert_eq!(ok, 42);
        assert_eq!(attempts, 3);

        // Persistent block EBUSY fails closed after timeout with EBUSY preserved.
        let mut persistent = 0usize;
        let err = open_with_o_excl_retry::<()>(
            true,
            Duration::from_millis(30),
            Duration::from_millis(5),
            || {
                persistent += 1;
                Err(io::Error::from_raw_os_error(libc::EBUSY))
            },
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBUSY));
        assert!(persistent >= 2);

        // Non-block files and non-EBUSY errors return immediately (1 attempt).
        let mut file_attempts = 0usize;
        let ferr = open_with_o_excl_retry::<()>(
            false,
            Duration::from_millis(200),
            Duration::from_millis(5),
            || {
                file_attempts += 1;
                Err(io::Error::from_raw_os_error(libc::EBUSY))
            },
        )
        .unwrap_err();
        assert_eq!(ferr.raw_os_error(), Some(libc::EBUSY));
        assert_eq!(file_attempts, 1);

        let mut perm_attempts = 0usize;
        let perr = open_with_o_excl_retry::<()>(
            true,
            Duration::from_millis(200),
            Duration::from_millis(5),
            || {
                perm_attempts += 1;
                Err(io::Error::from_raw_os_error(libc::EACCES))
            },
        )
        .unwrap_err();
        assert_eq!(perr.raw_os_error(), Some(libc::EACCES));
        assert_eq!(perm_attempts, 1);
    }

    #[test]
    fn open_exclusive_sorted_opens_in_device_key_order_preserves_caller_order_and_rejects_swap() {
        let dir = tempfile::tempdir().unwrap();
        let mut created: Vec<(DeviceKey, PathBuf)> = (0..3)
            .map(|i| {
                let p = dir.path().join(format!("disk{i}.img"));
                fs::File::create(&p).unwrap().set_len(16 * 1024).unwrap();
                (stat_device_key(&p).unwrap(), p)
            })
            .collect();
        created.sort_by_key(|(k, _)| *k);
        let expected_ascending: Vec<DeviceKey> = created.iter().map(|(k, _)| *k).collect();
        // Present targets in strictly descending DeviceKey order (worst-case caller order).
        let caller_paths: Vec<PathBuf> = created.iter().rev().map(|(_, p)| p.clone()).collect();
        let expected_caller_keys: Vec<DeviceKey> =
            expected_ascending.iter().rev().copied().collect();

        // 1. Verify open order is strictly ascending DeviceKey while return order matches caller.
        let mut opened_order = Vec::new();
        let handles = open_exclusive_sorted_core(&caller_paths, AsRef::as_ref, |p| {
            let b = open_exclusive_backing::<ReadWrite>(p.as_ref())?;
            opened_order.push(b.key());
            Ok((b.key(), b))
        })
        .unwrap();
        assert_eq!(opened_order, expected_ascending);
        assert_eq!(
            handles
                .iter()
                .map(ExclusiveBacking::key)
                .collect::<Vec<_>>(),
            expected_caller_keys
        );
        drop(handles);

        // 2. Public `open_exclusive_sorted` and `open_exclusive_sorted_any` preserve caller order and access modes.
        let ro_handles = open_exclusive_sorted::<ReadOnly>(&caller_paths).unwrap();
        assert_eq!(
            ro_handles
                .iter()
                .map(ExclusiveBacking::key)
                .collect::<Vec<_>>(),
            expected_caller_keys
        );
        drop(ro_handles);

        let mixed_targets = [
            (caller_paths[0].as_path(), AccessMode::ReadOnly),
            (caller_paths[1].as_path(), AccessMode::ReadWrite),
            (caller_paths[2].as_path(), AccessMode::ReadOnly),
        ];
        let mixed = open_exclusive_sorted_any(&mixed_targets).unwrap();
        assert_eq!(
            mixed
                .iter()
                .map(|b| (b.key(), b.access()))
                .collect::<Vec<_>>(),
            vec![
                (expected_caller_keys[0], AccessMode::ReadOnly),
                (expected_caller_keys[1], AccessMode::ReadWrite),
                (expected_caller_keys[2], AccessMode::ReadOnly),
            ]
        );
        drop(mixed);

        // 3. Reject DeviceKey swap TOCTOU (symlink retargeted between stat and open).
        let swap_link = dir.path().join("swap_link.img");
        std::os::unix::fs::symlink(&created[0].1, &swap_link).unwrap();
        let err =
            open_exclusive_sorted_core(std::slice::from_ref(&swap_link), AsRef::as_ref, |p| {
                fs::remove_file(p)?;
                std::os::unix::fs::symlink(&created[1].1, p)?;
                let b = open_exclusive_backing::<ReadWrite>(p)?;
                Ok((b.key(), b))
            })
            .err()
            .expect("DeviceKey swap between stat and open must fail");
        assert!(
            matches!(
                err.downcast_ref::<BackingOpenError>(),
                Some(BackingOpenError::DeviceChanged { .. })
            ),
            "expected BackingOpenError::DeviceChanged, got: {err:#}"
        );
    }
}
