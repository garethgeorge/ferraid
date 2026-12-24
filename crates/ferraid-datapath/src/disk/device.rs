//! Shared Linux block-device, sysfs, device-key, and `flock`/`O_EXCL` helpers.
//!
//! Consolidates `DeviceKey`, `major:minor` parsing, sysfs parent/partition/holder
//! inspection, kernel GPT partition table lookup, and locked
//! backing-device opens across `disk/` and `ferraid-control`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::marker::PhantomData;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::PartUuid;

use crate::disk::gpt::{GptTable, try_read_gpt_any_lbs};
use crate::io::backing_geometry;

/// Default udev `/dev/disk/by-partuuid` symlink directory.
pub(crate) const DEFAULT_PARTUUID_DIR: &str = "/dev/disk/by-partuuid";

/// Runtime access mode selector for [`open_exclusive_backing_any`] and
/// [`AnyExclusiveBacking`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    ReadOnly,
    ReadWrite,
}

mod sealed {
    use super::{AccessKind, AnyExclusiveBacking, ExclusiveBacking, ReadOnly, ReadWrite};

    pub trait AccessKindSealed: Sized {
        fn wrap_any(backing: ExclusiveBacking<Self>) -> AnyExclusiveBacking
        where
            Self: AccessKind;
    }

    impl AccessKindSealed for ReadOnly {
        fn wrap_any(backing: ExclusiveBacking<Self>) -> AnyExclusiveBacking {
            AnyExclusiveBacking::Ro(backing)
        }
    }

    impl AccessKindSealed for ReadWrite {
        fn wrap_any(backing: ExclusiveBacking<Self>) -> AnyExclusiveBacking {
            AnyExclusiveBacking::Rw(backing)
        }
    }
}

/// Compile-time access capability marker for [`ExclusiveBacking`] and
/// [`crate::disk::preflight::VerifiedTarget`].
pub trait AccessKind: sealed::AccessKindSealed + Copy + 'static {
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
/// [`open_exclusive_backing_any`], [`open_inspect_backing`], and
/// [`flock_exclusive_fd`].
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

fn map_open_io_err(path: &Path, op: &'static str, source: io::Error) -> BackingOpenError {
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

macro_rules! delegate_backing_accessors {
    ($clone_kind:literal, $ref_fn:ident, $into_fn:ident) => {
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

    pub(crate) fn into_any(self) -> AnyExclusiveBacking {
        M::wrap_any(self)
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn into_file(self) -> File {
        self.into_inner().into_file()
    }
}

/// Thin runtime bridge storing mixed `ReadOnly` / `ReadWrite` exclusive handles
/// (e.g. `BackingStore` during pool assembly or `UringDev::from_exclusive`),
/// while preserving the distinction so `Ro` handles can never silently be
/// treated as `Rw`.
pub enum AnyExclusiveBacking {
    Ro(ExclusiveBacking<ReadOnly>),
    Rw(ExclusiveBacking<ReadWrite>),
}

impl<M: AccessKind> From<ExclusiveBacking<M>> for AnyExclusiveBacking {
    fn from(backing: ExclusiveBacking<M>) -> Self {
        backing.into_any()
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

fn stat_backing_is_block(path: &Path) -> Result<bool> {
    let pre_md =
        fs::metadata(path).map_err(|e| anyhow::Error::new(map_open_io_err(path, "stat", e)))?;
    let ft = pre_md.file_type();
    let is_block = ft.is_block_device();
    if !is_block && !ft.is_file() {
        return Err(BackingOpenError::NotBlockOrFile {
            path: path.to_path_buf(),
        }
        .into());
    }
    Ok(is_block)
}

fn open_exclusive_inner(path: &Path, access: AccessMode) -> Result<BackingInner> {
    let is_block = stat_backing_is_block(path)?;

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
    let file = opts.open(path).map_err(|e| -> anyhow::Error {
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

/// Open `path` strictly read-only and locklessly for discovery/inspection.
///
/// Block devices are opened with `O_RDONLY | O_CLOEXEC | O_DIRECT` (never
/// `flock`, never `O_EXCL`). Regular files are opened with `O_RDONLY | O_CLOEXEC`.
pub fn open_inspect_backing(path: &Path) -> Result<InspectBacking> {
    let is_block = stat_backing_is_block(path)?;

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
pub(crate) fn stat_block_device(path: &Path) -> Option<(DeviceKey, u32, u32)> {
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

/// True if `path` is directly under `mapper_dir`, `/dev/mapper`, or
/// `/dev/disk/by-id` (and not a `.` / `..` traversal).
pub(crate) fn is_preferred_display_alias_in(path: &Path, mapper_dir: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    path.file_name().is_some()
        && (parent == mapper_dir
            || parent == Path::new("/dev/mapper")
            || parent == Path::new("/dev/disk/by-id"))
}

fn is_safe_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.bytes().any(|b| b == b'/' || b == b'\0')
}

/// Rank a `/dev/disk/by-id` entry name: skip `dm-name-`/`dm-uuid-`, prefer
/// `nvme-`/`ata-`/`scsi-`/`virtio-` over `wwn-` over other names, breaking ties
/// by shortest filename then lexicographic order.
fn by_id_name_rank(name: &str) -> Option<(u8, usize, &str)> {
    if name.starts_with("dm-name-") || name.starts_with("dm-uuid-") {
        return None;
    }
    let tier = if name.starts_with("nvme-")
        || name.starts_with("ata-")
        || name.starts_with("scsi-")
        || name.starts_with("virtio-")
    {
        0
    } else if name.starts_with("wwn-") {
        1
    } else {
        2
    };
    Some((tier, name.len(), name))
}

fn build_by_id_display_map_with<F>(
    by_id_dir: &Path,
    mut stat_block: F,
) -> BTreeMap<DeviceKey, PathBuf>
where
    F: FnMut(&Path) -> Option<(DeviceKey, u32, u32)>,
{
    let Ok(entries) = fs::read_dir(by_id_dir) else {
        return BTreeMap::new();
    };
    let mut best: BTreeMap<DeviceKey, (u8, usize, String, PathBuf)> = BTreeMap::new();
    for entry in entries.flatten() {
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            continue;
        };
        let Some((tier, len, _)) = by_id_name_rank(name) else {
            continue;
        };
        let path = entry.path();
        let Some((key, _, _)) = stat_block(&path) else {
            continue;
        };
        let replace = match best.get(&key) {
            None => true,
            Some((cur_tier, cur_len, cur_name, _)) => {
                (tier, len, name) < (*cur_tier, *cur_len, cur_name.as_str())
            }
        };
        if replace {
            best.insert(key, (tier, len, name.to_string(), path));
        }
    }
    best.into_iter().map(|(k, (_, _, _, p))| (k, p)).collect()
}

/// Scan `by_id_dir` (e.g. `/dev/disk/by-id`) in a single pass and choose the
/// highest-priority friendly display symlink per block [`DeviceKey`].
pub fn build_by_id_display_map_in(by_id_dir: &Path) -> BTreeMap<DeviceKey, PathBuf> {
    build_by_id_display_map_with(by_id_dir, stat_block_device)
}

/// Scan `/dev/disk/by-id` in a single pass and choose the highest-priority
/// friendly display symlink per block [`DeviceKey`].
pub fn build_by_id_display_map() -> BTreeMap<DeviceKey, PathBuf> {
    build_by_id_display_map_in(Path::new("/dev/disk/by-id"))
}

fn resolve_friendly_without_by_id<F>(
    path: &Path,
    sysfs_root: &Path,
    mapper_dir: &Path,
    stat_block: &mut F,
) -> std::result::Result<PathBuf, DeviceKey>
where
    F: FnMut(&Path) -> Option<(DeviceKey, u32, u32)>,
{
    // 1. Non-block (or unstatable) path: return unchanged.
    let Some((key, maj, min)) = stat_block(path) else {
        return Ok(path.to_path_buf());
    };

    // 2. Already under `/dev/mapper/` or `/dev/disk/by-id/` (verified block
    //    `DeviceKey` above): preserve verbatim.
    if is_preferred_display_alias_in(path, mapper_dir) {
        return Ok(path.to_path_buf());
    }

    // 3. Device-mapper name lookup via `<sysfs_root>/dev/block/<maj>:<min>/dm/name`.
    let dm_name_path = sysfs_root
        .join("dev/block")
        .join(format!("{maj}:{min}"))
        .join("dm/name");
    if let Ok(raw_name) = fs::read_to_string(&dm_name_path) {
        let dm_name = raw_name.trim();
        if is_safe_single_filename(dm_name) {
            let candidate = mapper_dir.join(dm_name);
            if stat_block(&candidate).is_some_and(|(cand_key, _, _)| cand_key == key) {
                return Ok(candidate);
            }
        }
    }

    Err(key)
}

pub(crate) fn friendly_display_path_with<F>(
    path: &Path,
    sysfs_root: &Path,
    mapper_dir: &Path,
    by_id_map: Option<&BTreeMap<DeviceKey, PathBuf>>,
    mut stat_block: F,
) -> PathBuf
where
    F: FnMut(&Path) -> Option<(DeviceKey, u32, u32)>,
{
    let key = match resolve_friendly_without_by_id(path, sysfs_root, mapper_dir, &mut stat_block) {
        Ok(resolved) => return resolved,
        Err(k) => k,
    };

    // 4. Prebuilt `/dev/disk/by-id` map lookup, strictly verified by `DeviceKey`.
    if let Some(by_id) = by_id_map
        && let Some(candidate) = by_id.get(&key)
        && stat_block(candidate).is_some_and(|(cand_key, _, _)| cand_key == key)
    {
        return candidate.clone();
    }

    // 5. Fallback: return original path unchanged.
    path.to_path_buf()
}

/// Resolve a cold-path display alias for `path` (e.g. `/dev/dm-0` ->
/// `/dev/mapper/<name>`, `/dev/nvme0n1` -> `/dev/disk/by-id/...`), strictly
/// verified by matching [`DeviceKey`], using injectable sysfs/mapper roots and
/// an optional prebuilt `by_id_map`.
pub fn friendly_display_path_in(
    path: &Path,
    sysfs_root: &Path,
    mapper_dir: &Path,
    by_id_map: Option<&BTreeMap<DeviceKey, PathBuf>>,
) -> PathBuf {
    friendly_display_path_with(path, sysfs_root, mapper_dir, by_id_map, stat_block_device)
}

/// Resolve a cold-path friendly display alias for `path` on the host
/// (`/sys`, `/dev/mapper`, `/dev/disk/by-id`), strictly verified by matching
/// [`DeviceKey`]. Non-block paths (e.g. regular `.img` files) are returned
/// unchanged.
pub fn friendly_display_path(path: &Path) -> PathBuf {
    let mut stat_fn = stat_block_device;
    let key = match resolve_friendly_without_by_id(
        path,
        Path::new("/sys"),
        Path::new("/dev/mapper"),
        &mut stat_fn,
    ) {
        Ok(resolved) => return resolved,
        Err(k) => k,
    };
    let by_id = build_by_id_display_map();
    if let Some(candidate) = by_id.get(&key)
        && stat_block_device(candidate).is_some_and(|(cand_key, _, _)| cand_key == key)
    {
        return candidate.clone();
    }
    path.to_path_buf()
}

/// Enumerate non-virtual, non-zero-sized whole block devices under `sys_block`,
/// returning sorted `/dev/...` paths under `dev_root` deduplicated by
/// [`DeviceKey`] (or canonical path when `stat` cannot classify a node).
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

        let unique = match fs::metadata(&dev_path)
            .ok()
            .and_then(|md| device_key_for(&md))
        {
            Some((key, _, _)) => seen_keys.insert(key),
            None => {
                let canon = fs::canonicalize(&dev_path).unwrap_or_else(|_| dev_path.clone());
                seen_paths.insert(canon)
            }
        };
        if unique {
            out.push(dev_path);
        }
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

        // Kept.
        add("sda", 2048, None);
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

    #[test]
    fn no_unwrapped_file_dev_opens_in_production() {
        fn is_raw_open_allowlisted(crates_dir: &Path, path: &Path) -> bool {
            let Ok(rel) = path.strip_prefix(crates_dir) else {
                return false;
            };
            matches!(
                rel.to_str(),
                Some(
                    "ferraid-datapath/src/disk/fs_atomic.rs"
                        | "ferraid-datapath/src/disk/pool_lock.rs"
                        | "ferraid-datapath/src/ublk/passthrough.rs"
                )
            )
        }

        fn visit(crates_dir: &Path, dir: &Path, hits: &mut Vec<String>) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(crates_dir, &path, hits);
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
                let is_device_rs = path.strip_prefix(crates_dir).ok().and_then(Path::to_str)
                    == Some("ferraid-datapath/src/disk/device.rs");
                if is_device_rs {
                    continue;
                }
                let allow_raw_open = is_raw_open_allowlisted(crates_dir, &path);
                let Ok(src) = fs::read_to_string(&path) else {
                    continue;
                };
                for (lineno, line) in extract_production_lines(&src) {
                    let trimmed = line.trim();
                    if trimmed.starts_with("//") {
                        continue;
                    }
                    if trimmed.contains("FileDev::open(")
                        || trimmed.contains("FileDev::open_locked(")
                    {
                        hits.push(format!("{}:{lineno}: {trimmed}", path.display()));
                    }
                    if !allow_raw_open
                        && (trimmed.contains("OpenOptions::new(")
                            || trimmed.contains("File::open(")
                            || trimmed.contains("File::create(")
                            || trimmed.contains("File::create_new(")
                            || trimmed.contains("File::options(")
                            || trimmed.contains("fs::write("))
                    {
                        hits.push(format!(
                            "{}:{lineno}: disallowed raw file open/write: {trimmed}",
                            path.display()
                        ));
                    }
                }
            }
        }

        let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut hits = Vec::new();
        visit(
            crates_dir,
            &crates_dir.join("ferraid-datapath/src"),
            &mut hits,
        );
        visit(
            crates_dir,
            &crates_dir.join("ferraid-control/src"),
            &mut hits,
        );
        assert!(
            hits.is_empty(),
            "found unwrapped FileDev::open / FileDev::open_locked or raw file opens/writes in production code:\n{}",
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
    fn friendly_display_path_passthrough_for_non_block_and_missing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let img = dir.path().join("data0.img");
        fs::write(&img, b"img").unwrap();
        let missing = dir.path().join("missing.img");

        assert_eq!(friendly_display_path(&img), img);
        assert_eq!(friendly_display_path(&missing), missing);
        assert_eq!(
            friendly_display_path_in(&img, dir.path(), dir.path(), None),
            img
        );
        assert!(!has_sysfs_holders(&img));
        assert!(!has_sysfs_holders(&missing));
    }

    #[test]
    fn friendly_display_path_in_preserves_mapper_resolves_dm_name_and_rejects_mismatches() {
        let dir = tempfile::tempdir().unwrap();
        let sys_root = dir.path().join("sys");
        let mapper_dir = dir.path().join("dev/mapper");
        let dev_dir = dir.path().join("dev");
        fs::create_dir_all(sys_root.join("dev/block/253:0/dm")).unwrap();
        fs::create_dir_all(sys_root.join("dev/block/253:1/dm")).unwrap();
        fs::create_dir_all(sys_root.join("dev/block/253:2/dm")).unwrap();
        fs::create_dir_all(&mapper_dir).unwrap();

        let dm0 = dev_dir.join("dm-0");
        let dm1 = dev_dir.join("dm-1");
        let dm2 = dev_dir.join("dm-2");
        let mapper_d0 = mapper_dir.join("demo-d0");
        let mapper_stale = mapper_dir.join("demo-stale");
        let by_id_manual = PathBuf::from("/dev/disk/by-id/wwn-0x5000000000000001");
        let nvme_raw = dev_dir.join("nvme0n1");
        let nvme_by_id = PathBuf::from("/dev/disk/by-id/nvme-Samsung_980");
        let stale_by_id = PathBuf::from("/dev/disk/by-id/ata-Stale");
        let sda_raw = dev_dir.join("sda");

        fs::write(sys_root.join("dev/block/253:0/dm/name"), "demo-d0\n").unwrap();
        fs::write(sys_root.join("dev/block/253:1/dm/name"), "demo-stale\n").unwrap();
        fs::write(sys_root.join("dev/block/253:2/dm/name"), "../escape\n").unwrap();

        let mut table: BTreeMap<PathBuf, (DeviceKey, u32, u32)> = BTreeMap::new();
        table.insert(dm0.clone(), (DeviceKey::Block(253, 0), 253, 0));
        table.insert(mapper_d0.clone(), (DeviceKey::Block(253, 0), 253, 0));
        table.insert(dm1.clone(), (DeviceKey::Block(253, 1), 253, 1));
        // Mismatched DeviceKey on mapper symlink (points to 253:99 instead of 253:1).
        table.insert(mapper_stale.clone(), (DeviceKey::Block(253, 99), 253, 99));
        table.insert(dm2.clone(), (DeviceKey::Block(253, 2), 253, 2));
        table.insert(by_id_manual.clone(), (DeviceKey::Block(8, 0), 8, 0));
        table.insert(nvme_raw.clone(), (DeviceKey::Block(259, 0), 259, 0));
        table.insert(nvme_by_id.clone(), (DeviceKey::Block(259, 0), 259, 0));
        table.insert(sda_raw.clone(), (DeviceKey::Block(8, 16), 8, 16));
        // Mismatched DeviceKey in by_id_map (points to 8:32 instead of 8:16).
        table.insert(stale_by_id.clone(), (DeviceKey::Block(8, 32), 8, 32));

        let stat_fn = |p: &Path| table.get(p).copied();

        let mut by_id_map = BTreeMap::new();
        by_id_map.insert(DeviceKey::Block(259, 0), nvme_by_id.clone());
        by_id_map.insert(DeviceKey::Block(8, 16), stale_by_id.clone());

        // 1. Existing mapper or by-id alias preserved verbatim.
        assert_eq!(
            friendly_display_path_with(
                &mapper_d0,
                &sys_root,
                &mapper_dir,
                Some(&by_id_map),
                stat_fn
            ),
            mapper_d0
        );
        assert_eq!(
            friendly_display_path_with(
                &by_id_manual,
                &sys_root,
                &mapper_dir,
                Some(&by_id_map),
                stat_fn
            ),
            by_id_manual
        );

        // 2. dm/name resolves to <mapper_dir>/<dm_name> when DeviceKey matches.
        assert_eq!(
            friendly_display_path_with(&dm0, &sys_root, &mapper_dir, Some(&by_id_map), stat_fn),
            mapper_d0
        );

        // 3. Mismatched DeviceKey on <mapper_dir>/<dm_name> is rejected (falls back to dm1).
        assert_eq!(
            friendly_display_path_with(&dm1, &sys_root, &mapper_dir, Some(&by_id_map), stat_fn),
            dm1
        );

        // 4. Unsafe dm/name with path separator is rejected (falls back to dm2).
        assert_eq!(
            friendly_display_path_with(&dm2, &sys_root, &mapper_dir, Some(&by_id_map), stat_fn),
            dm2
        );

        // 5. by_id_map resolves when DeviceKey matches and falls back when None or mismatched.
        assert_eq!(
            friendly_display_path_with(
                &nvme_raw,
                &sys_root,
                &mapper_dir,
                Some(&by_id_map),
                stat_fn
            ),
            nvme_by_id
        );
        assert_eq!(
            friendly_display_path_with(&nvme_raw, &sys_root, &mapper_dir, None, stat_fn),
            nvme_raw
        );
        assert_eq!(
            friendly_display_path_with(&sda_raw, &sys_root, &mapper_dir, Some(&by_id_map), stat_fn),
            sda_raw
        );
    }

    #[test]
    fn build_by_id_display_map_skips_dm_links_and_orders_prefixes_deterministically() {
        let dir = tempfile::tempdir().unwrap();
        let by_id = dir.path().join("by-id");
        fs::create_dir_all(&by_id).unwrap();

        let entries = [
            // Disk A (259:0): dm-name/dm-uuid skipped, nvme beats wwn, shorter nvme wins.
            ("dm-name-ignored", Some((DeviceKey::Block(259, 0), 259, 0))),
            (
                "dm-uuid-LVM-ignored",
                Some((DeviceKey::Block(259, 0), 259, 0)),
            ),
            ("wwn-0x1", Some((DeviceKey::Block(259, 0), 259, 0))),
            (
                "nvme-Samsung_980_PRO_LONG",
                Some((DeviceKey::Block(259, 0), 259, 0)),
            ),
            ("nvme-Samsung_980", Some((DeviceKey::Block(259, 0), 259, 0))),
            // Disk B (8:0): equal-length ata/scsi tiebreak lexicographically ("ata-B" < "scsi-A").
            ("wwn-0x2", Some((DeviceKey::Block(8, 0), 8, 0))),
            ("scsi-A", Some((DeviceKey::Block(8, 0), 8, 0))),
            ("ata-BB", Some((DeviceKey::Block(8, 0), 8, 0))),
            // Disk C (8:16): wwn beats unknown/usb fallback; virtio beats wwn on Disk D.
            ("usb-0", Some((DeviceKey::Block(8, 16), 8, 16))),
            ("wwn-0x50000000", Some((DeviceKey::Block(8, 16), 8, 16))),
            ("wwn-0x3", Some((DeviceKey::Block(252, 0), 252, 0))),
            ("virtio-disk0", Some((DeviceKey::Block(252, 0), 252, 0))),
            // Disk E (253:0): only dm-name / dm-uuid present -> omitted entirely.
            ("dm-name-demo-d0", Some((DeviceKey::Block(253, 0), 253, 0))),
            (
                "dm-uuid-mpath-123",
                Some((DeviceKey::Block(253, 0), 253, 0)),
            ),
            // Non-block / dangling entry -> ignored.
            ("nvme-broken", None),
        ];

        let mut table: BTreeMap<PathBuf, (DeviceKey, u32, u32)> = BTreeMap::new();
        for (name, key_opt) in entries {
            let p = by_id.join(name);
            fs::write(&p, b"").unwrap();
            if let Some(val) = key_opt {
                table.insert(p, val);
            }
        }

        let map = build_by_id_display_map_with(&by_id, |p| table.get(p).copied());
        assert_eq!(
            map.get(&DeviceKey::Block(259, 0)),
            Some(&by_id.join("nvme-Samsung_980"))
        );
        assert_eq!(
            map.get(&DeviceKey::Block(8, 0)),
            Some(&by_id.join("ata-BB"))
        );
        assert_eq!(
            map.get(&DeviceKey::Block(8, 16)),
            Some(&by_id.join("wwn-0x50000000"))
        );
        assert_eq!(
            map.get(&DeviceKey::Block(252, 0)),
            Some(&by_id.join("virtio-disk0"))
        );
        assert!(!map.contains_key(&DeviceKey::Block(253, 0)));
    }
}
