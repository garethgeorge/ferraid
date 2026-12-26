//! `dm-log-writes` device wrapper, binary log parser, and crash-state replay
//! harness for power-loss ordering and torn-write conformance tests.
//!
//! On-disk format follows Linux `drivers/md/dm-log-writes.c`:
//! - Sector 0 holds `log_write_super` (`magic`, `version`, `nr_entries` as
//!   `__le64`, `sectorsize` as `__le32`, occupying 1 `sectorsize` sector).
//! - Sequential entries begin at byte offset `sectorsize`, each starting with a
//!   32-byte `log_write_entry` (`sector`, `nr_sectors`, `flags`, `data_len` as
//!   `__le64`) padded to `sectorsize`. `sector` and `nr_sectors` are in units
//!   of `super.sectorsize`.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rand::Rng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::harness::{DmDevice, LoopDev, blockdev_getsz, dm_target_available};

pub const WRITE_LOG_MAGIC: u64 = 0x6a736677736872;
pub const WRITE_LOG_VERSION: u64 = 1;
pub const LOG_FLUSH_FLAG: u64 = 1 << 0;
pub const LOG_FUA_FLAG: u64 = 1 << 1;
pub const LOG_DISCARD_FLAG: u64 = 1 << 2;
pub const LOG_MARK_FLAG: u64 = 1 << 3;
pub const LOG_METADATA_FLAG: u64 = 1 << 4;

const HEADER_BYTES: usize = 32;
const IO_BUF_BYTES: usize = 64 * 1024;
const TORN_CHUNK_BYTES: u64 = 512;

/// Parsed superblock from sector 0 of a `dm-log-writes` log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogWriteSuper {
    pub magic: u64,
    pub version: u64,
    pub nr_entries: u64,
    pub sectorsize: u32,
}

/// Decoded kind of a single `dm-log-writes` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogEntryKind {
    /// Data write whose `nr_sectors * sectorsize` payload bytes live at
    /// `payload_offset` in the log file (may also carry `LOG_FLUSH_FLAG` /
    /// `LOG_FUA_FLAG` / `LOG_METADATA_FLAG`).
    Write { payload_offset: u64 },
    /// Discard (`LOG_DISCARD_FLAG`): zero-fills target range on replay and
    /// carries 0 payload sectors in the log file.
    Discard,
    /// User mark (`LOG_MARK_FLAG`) inserted via `dmsetup message <dev> 0 mark <label>`.
    Mark { label: String },
    /// Pure flush/FUA barrier (`nr_sectors == 0`, 0 payload sectors).
    Barrier,
}

/// One sequential entry from a `dm-log-writes` log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogWriteEntry {
    /// Target sector in units of `super.sectorsize`.
    pub sector: u64,
    /// Sector count in units of `super.sectorsize`.
    pub nr_sectors: u64,
    /// Raw `LOG_*_FLAG` bitmask.
    pub flags: u64,
    /// Raw `data_len` field from the on-disk entry header.
    pub data_len: u64,
    /// Decoded entry kind.
    pub kind: LogEntryKind,
}

impl LogWriteEntry {
    pub fn is_flush(&self) -> bool {
        self.flags & LOG_FLUSH_FLAG != 0
    }

    pub fn is_fua(&self) -> bool {
        self.flags & LOG_FUA_FLAG != 0
    }

    pub fn is_discard(&self) -> bool {
        self.flags & LOG_DISCARD_FLAG != 0
    }

    pub fn is_mark(&self) -> bool {
        self.flags & LOG_MARK_FLAG != 0
    }

    pub fn mark_label(&self) -> Option<&str> {
        match &self.kind {
            LogEntryKind::Mark { label } => Some(label.as_str()),
            _ => None,
        }
    }
}

/// Parsed `dm-log-writes` log index backed by the on-disk log file for
/// streaming replay.
#[derive(Debug, Clone)]
pub struct ParsedLog {
    log_path: PathBuf,
    superblock: LogWriteSuper,
    entries: Vec<LogWriteEntry>,
}

impl ParsedLog {
    /// Parse a completed `dm-log-writes` binary log file, validating superblock
    /// metadata and every entry header/bounds while storing payload file
    /// offsets instead of buffering multi-MB payloads in RAM.
    pub fn parse(path: &Path) -> Result<Self> {
        let mut f = File::open(path)
            .with_context(|| format!("open dm-log-writes log {}", path.display()))?;
        let file_len = f
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        ensure!(
            file_len >= HEADER_BYTES as u64,
            "dm-log-writes log {} is too small ({file_len} bytes)",
            path.display()
        );

        let mut hdr = [0u8; HEADER_BYTES];
        f.read_exact(&mut hdr).context("read log_write_super")?;
        let superblock = LogWriteSuper {
            magic: read_le_u64(&hdr, 0),
            version: read_le_u64(&hdr, 8),
            nr_entries: read_le_u64(&hdr, 16),
            // `struct log_write_super.sectorsize` is `__le32` at byte offset 24;
            // bytes 28..32 are C struct tail padding and must not be read.
            sectorsize: read_le_u32(&hdr, 24),
        };
        ensure!(
            superblock.magic == WRITE_LOG_MAGIC,
            "invalid dm-log-writes magic: got {:#x}, expected {WRITE_LOG_MAGIC:#x}",
            superblock.magic
        );
        ensure!(
            superblock.version == WRITE_LOG_VERSION,
            "unsupported dm-log-writes version: got {}, expected {WRITE_LOG_VERSION}",
            superblock.version
        );
        ensure!(
            superblock.sectorsize >= 512 && superblock.sectorsize.is_power_of_two(),
            "invalid dm-log-writes sectorsize: {}",
            superblock.sectorsize
        );

        let ss = u64::from(superblock.sectorsize);
        ensure!(
            file_len >= ss,
            "dm-log-writes log {} shorter than one sector ({file_len} < {ss})",
            path.display()
        );

        let cap = (file_len / ss).min(superblock.nr_entries).min(65_536) as usize;
        let mut entries = Vec::with_capacity(cap);
        let mut offset = ss;

        for idx in 0..superblock.nr_entries {
            let header_end = offset
                .checked_add(ss)
                .context("dm-log-writes header offset overflow")?;
            ensure!(
                header_end <= file_len,
                "entry {idx}: truncated entry header (need {header_end}, file len {file_len})"
            );

            f.seek(SeekFrom::Start(offset))
                .with_context(|| format!("seek to entry {idx} at {offset}"))?;
            f.read_exact(&mut hdr)
                .with_context(|| format!("read entry {idx} header"))?;
            let sector = read_le_u64(&hdr, 0);
            let nr_sectors = read_le_u64(&hdr, 8);
            let flags = read_le_u64(&hdr, 16);
            let data_len = read_le_u64(&hdr, 24);

            let (kind, next_offset) = if flags & LOG_MARK_FLAG != 0 {
                let mark_end = (HEADER_BYTES as u64)
                    .checked_add(data_len)
                    .context("mark data_len overflow")?;
                ensure!(
                    mark_end <= ss,
                    "entry {idx}: mark data_len {data_len} exceeds sector payload ({})",
                    ss - HEADER_BYTES as u64
                );
                let mut raw = vec![0u8; data_len as usize];
                f.read_exact(&mut raw)
                    .with_context(|| format!("read entry {idx} mark label"))?;
                while raw.last() == Some(&0) {
                    raw.pop();
                }
                let label = String::from_utf8(raw)
                    .with_context(|| format!("entry {idx}: non-UTF-8 mark label"))?;
                (LogEntryKind::Mark { label }, header_end)
            } else if flags & LOG_DISCARD_FLAG != 0 {
                checked_target_range(sector, nr_sectors, ss, idx)?;
                (LogEntryKind::Discard, header_end)
            } else if nr_sectors > 0 {
                let (_, payload_bytes) = checked_target_range(sector, nr_sectors, ss, idx)?;
                let payload_offset = header_end;
                let payload_end = payload_offset
                    .checked_add(payload_bytes)
                    .context("dm-log-writes payload offset overflow")?;
                ensure!(
                    payload_end <= file_len,
                    "entry {idx}: truncated payload (need {payload_end}, file len {file_len})"
                );
                (LogEntryKind::Write { payload_offset }, payload_end)
            } else {
                (LogEntryKind::Barrier, header_end)
            };

            entries.push(LogWriteEntry {
                sector,
                nr_sectors,
                flags,
                data_len,
                kind,
            });
            offset = next_offset;
        }

        Ok(Self {
            log_path: path.to_path_buf(),
            superblock,
            entries,
        })
    }

    pub fn superblock(&self) -> LogWriteSuper {
        self.superblock
    }

    pub fn entries(&self) -> &[LogWriteEntry] {
        &self.entries
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    /// Return the index of the first `LOG_MARK_FLAG` entry whose label matches `name`.
    pub fn find_mark(&self, name: &str) -> Option<usize> {
        self.entries
            .iter()
            .position(|e| e.mark_label() == Some(name))
    }
}

/// RAII wrapper around a `dm-log-writes` device backed by two raw loop devices
/// (`backing_file` and `log_file`).
///
/// Teardown order is strictly `dm` -> `loop_log` -> `loop_backing` so kernel
/// `log_writes_dtr` flushes `log_super()` before the log loop device detaches.
pub struct DmLogWrites {
    dm: Option<DmDevice>,
    loop_log: Option<LoopDev>,
    loop_backing: Option<LoopDev>,
    dm_path: PathBuf,
    log_path: PathBuf,
}

impl DmLogWrites {
    /// Attach `backing_file` and `log_file` as raw loop devices and create a
    /// `dm-log-writes` device named `name`.
    pub fn create(name: &str, backing_file: &Path, log_file: &Path) -> Result<Self> {
        Self::create_with_loops(name, backing_file, log_file, LoopDev::attach_raw)
    }

    /// Attach `backing_file` and `log_file` as 4096-byte logical-sector loop
    /// devices and create a `dm-log-writes` device named `name`.
    pub fn create_4k(name: &str, backing_file: &Path, log_file: &Path) -> Result<Self> {
        Self::create_with_loops(name, backing_file, log_file, |p| {
            LoopDev::attach_4k(p, false)
        })
    }

    fn create_with_loops(
        name: &str,
        backing_file: &Path,
        log_file: &Path,
        attach: impl Fn(&Path) -> Result<LoopDev>,
    ) -> Result<Self> {
        ensure!(
            dm_target_available("log-writes"),
            "dm-log-writes target is not available in this kernel"
        );
        let loop_backing = attach(backing_file)
            .with_context(|| format!("attach backing loop {}", backing_file.display()))?;
        let loop_log =
            attach(log_file).with_context(|| format!("attach log loop {}", log_file.display()))?;
        let sectors = blockdev_getsz(loop_backing.path())?;
        let table = format!(
            "0 {sectors} log-writes {} {}",
            loop_backing.path().display(),
            loop_log.path().display()
        );
        let dm = DmDevice::create(name, &table)?;
        let dm_path = dm.path();
        Ok(Self {
            dm: Some(dm),
            loop_log: Some(loop_log),
            loop_backing: Some(loop_backing),
            dm_path,
            log_path: log_file.to_path_buf(),
        })
    }

    /// Path to the `/dev/mapper/<name>` block device.
    pub fn path(&self) -> &Path {
        &self.dm_path
    }

    /// Insert a `LOG_MARK_FLAG` entry with `label` into the write log.
    pub fn mark(&self, label: &str) -> Result<()> {
        ensure!(
            !label.is_empty() && !label.chars().any(char::is_whitespace),
            "dm-log-writes mark label must be non-empty without whitespace, got {label:?}"
        );
        let dm = self.dm.as_ref().context("DmLogWrites already finished")?;
        dm.message(&format!("mark {label}"))
    }

    /// Tear down the DM device first (flushing `log_super()`), then detach
    /// `loop_log` and `loop_backing`, returning the completed log file path.
    pub fn finish(mut self) -> Result<PathBuf> {
        drop(self.dm.take());
        drop(self.loop_log.take());
        drop(self.loop_backing.take());
        Ok(self.log_path.clone())
    }
}

impl Drop for DmLogWrites {
    fn drop(&mut self) {
        drop(self.dm.take());
        drop(self.loop_log.take());
        drop(self.loop_backing.take());
    }
}

/// Policy controlling how post-cut entries (`>= cut_idx`) are replayed onto a
/// synthesized crash disk image.
///
/// No mode ever reorders or drops writes across a `LOG_FLUSH_FLAG` or
/// `LOG_FUA_FLAG` barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashMode {
    /// Drop all post-cut entries (clean barrier cut), or in
    /// [`replay_epoch_crash_state`] stop cleanly right before the target epoch.
    ExactBarrier,
    /// Simulate intra-epoch write-cache reordering without crossing flush/FUA
    /// barriers: pick the last non-empty post-cut volatile epoch (preferring
    /// one with at least two ops), replay all earlier post-cut entries
    /// verbatim, drop a non-empty prefix of oldest ops in the selected epoch
    /// and apply its suffix (or drop a single-op epoch), and drop everything
    /// after the selected epoch.
    ReorderedSuffix,
    /// Simulate arbitrary intra-epoch write-cache reordering without crossing
    /// flush/FUA barriers: keep a random non-contiguous proper subset of the
    /// selected epoch's `Write | Discard` ops (for `m >= 2`, drop at least 1 op
    /// and apply at least 1 op in shuffled order; for `m == 1`, drop it), and
    /// drop everything after the selected epoch.
    RandomSubsetOutOfOrder,
    /// Simulate intra-epoch random subset persistence with 512 B torn writes
    /// without crossing flush/FUA barriers: pick the last non-empty post-cut
    /// volatile epoch (preferring one with a write of at least 1024 bytes),
    /// replay all earlier post-cut entries verbatim, keep a random non-empty
    /// subset in the selected epoch (tearing any kept write of at least 1024
    /// bytes into a strict non-empty proper subset of 512 B sectors), and drop
    /// everything after the selected epoch.
    RandomSubsetWithTorn512B,
}

/// Accounting summary returned by [`replay_crash_state`] and
/// [`replay_epoch_crash_state`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub pre_cut_writes: usize,
    pub pre_cut_discards: usize,
    pub post_cut_applied: usize,
    pub post_cut_dropped: usize,
    pub post_cut_torn_writes: usize,
}

/// Copy `src` to `dst` while leaving all-zero `IO_BUF_BYTES` chunks as
/// sparse filesystem holes.
pub fn copy_sparse(src: &Path, dst: &Path) -> Result<()> {
    let mut src_file =
        File::open(src).with_context(|| format!("open sparse copy source {}", src.display()))?;
    let src_meta = src_file
        .metadata()
        .with_context(|| format!("stat sparse copy source {}", src.display()))?;
    if let Ok(dst_meta) = std::fs::metadata(dst)
        && src_meta.dev() == dst_meta.dev()
        && src_meta.ino() == dst_meta.ino()
    {
        return Ok(());
    }
    let total_len = src_meta.len();

    let dst_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dst)
        .with_context(|| format!("create sparse copy target {}", dst.display()))?;
    dst_file
        .set_len(total_len)
        .with_context(|| format!("set sparse copy target length on {}", dst.display()))?;

    let mut buf = vec![0u8; IO_BUF_BYTES];
    let mut offset = 0u64;
    loop {
        let n = match src_file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("read {} at offset {offset}", src.display()));
            }
        };
        let chunk = &buf[..n];
        if chunk.iter().any(|&b| b != 0) {
            dst_file
                .write_all_at(chunk, offset)
                .with_context(|| format!("write {} at offset {offset}", dst.display()))?;
        }
        offset += n as u64;
    }
    Ok(())
}

/// Return the number of barrier-delimited non-empty volatile epochs in
/// `log.entries()[cut_idx..]`.
pub fn count_volatile_epochs(log: &ParsedLog, cut_idx: usize) -> Result<usize> {
    ensure!(
        cut_idx <= log.entries.len(),
        "cut_idx {cut_idx} exceeds log entry count {}",
        log.entries.len()
    );
    Ok(collect_volatile_epochs(&log.entries, cut_idx).len())
}

/// Synthesize a crash image at `out_img` by copying `base_img`, applying every
/// log entry `< cut_idx` verbatim, and applying post-cut data/discard entries
/// according to `mode`.
pub fn replay_crash_state(
    base_img: &Path,
    out_img: &Path,
    log: &ParsedLog,
    cut_idx: usize,
    mode: CrashMode,
    rng: &mut ChaCha8Rng,
) -> Result<ReplayStats> {
    ensure!(
        cut_idx <= log.entries.len(),
        "cut_idx {cut_idx} exceeds log entry count {}",
        log.entries.len()
    );
    let ss = u64::from(log.superblock.sectorsize);
    let epochs = if mode == CrashMode::ExactBarrier {
        Vec::new()
    } else {
        collect_volatile_epochs(&log.entries, cut_idx)
    };
    let selected = match mode {
        CrashMode::ExactBarrier => None,
        CrashMode::ReorderedSuffix | CrashMode::RandomSubsetOutOfOrder => epochs
            .iter()
            .rposition(|ep| ep.ops.len() >= 2)
            .or_else(|| epochs.len().checked_sub(1)),
        CrashMode::RandomSubsetWithTorn512B => epochs
            .iter()
            .rposition(|ep| {
                ep.ops.iter().any(|(_, e)| {
                    matches!(e.kind, LogEntryKind::Write { .. })
                        && e.nr_sectors.saturating_mul(ss) >= 2 * TORN_CHUNK_BYTES
                })
            })
            .or_else(|| epochs.len().checked_sub(1)),
    };
    replay_image_with_epoch(
        base_img,
        out_img,
        log,
        cut_idx,
        selected.map(|i| &epochs[i]),
        mode,
        rng,
    )
}

/// Synthesize a crash image targeting a specific barrier-delimited volatile
/// epoch `epoch_idx` within `log.entries()[cut_idx..]`.
///
/// Entries `< epoch.start_idx` are replayed verbatim (never dropping or
/// reordering across earlier flush/FUA barriers). For [`CrashMode::ExactBarrier`],
/// replay stops cleanly right before `epoch.start_idx`; for all other modes,
/// `mode` is applied strictly to `epochs[epoch_idx].ops` and everything after
/// `epoch.end_idx` is dropped.
pub fn replay_epoch_crash_state(
    base_img: &Path,
    out_img: &Path,
    log: &ParsedLog,
    cut_idx: usize,
    epoch_idx: usize,
    mode: CrashMode,
    rng: &mut ChaCha8Rng,
) -> Result<ReplayStats> {
    ensure!(
        cut_idx <= log.entries.len(),
        "cut_idx {cut_idx} exceeds log entry count {}",
        log.entries.len()
    );
    let epochs = collect_volatile_epochs(&log.entries, cut_idx);
    ensure!(
        epoch_idx < epochs.len(),
        "epoch_idx {epoch_idx} out of range for {} volatile epoch(s) after cut_idx {cut_idx}",
        epochs.len()
    );
    replay_image_with_epoch(
        base_img,
        out_img,
        log,
        cut_idx,
        Some(&epochs[epoch_idx]),
        mode,
        rng,
    )
}

fn replay_image_with_epoch(
    base_img: &Path,
    out_img: &Path,
    log: &ParsedLog,
    cut_idx: usize,
    epoch: Option<&VolatileEpoch<'_>>,
    mode: CrashMode,
    rng: &mut ChaCha8Rng,
) -> Result<ReplayStats> {
    let mut io = ReplayIo::open(base_img, out_img, log)?;
    let mut stats = ReplayStats::default();

    for (idx, entry) in log.entries[..cut_idx].iter().enumerate() {
        match entry.kind {
            LogEntryKind::Write { .. } => {
                io.apply_full_op(idx, entry)?;
                stats.pre_cut_writes += 1;
            }
            LogEntryKind::Discard => {
                io.apply_full_op(idx, entry)?;
                stats.pre_cut_discards += 1;
            }
            LogEntryKind::Mark { .. } | LogEntryKind::Barrier => {}
        }
    }

    if let Some(epoch) = epoch {
        // Replay all post-cut entries strictly before the selected volatile
        // epoch verbatim (preserving every earlier barrier).
        for (rel, entry) in log.entries[cut_idx..epoch.start_idx].iter().enumerate() {
            if is_data_op(entry) {
                io.apply_full_op(cut_idx + rel, entry)?;
                stats.post_cut_applied += 1;
            }
        }

        let m = epoch.ops.len();
        match mode {
            CrashMode::ExactBarrier => {
                stats.post_cut_dropped += m;
            }
            CrashMode::ReorderedSuffix => {
                if m > 1 {
                    let cut = rng.random_range(1..m);
                    stats.post_cut_dropped += cut;
                    for &(idx, entry) in &epoch.ops[cut..] {
                        io.apply_full_op(idx, entry)?;
                        stats.post_cut_applied += 1;
                    }
                } else {
                    stats.post_cut_dropped += m;
                }
            }
            CrashMode::RandomSubsetOutOfOrder => {
                if m > 1 {
                    let mut ops = epoch.ops.clone();
                    ops.shuffle(rng);
                    let keep_len = rng.random_range(1..m);
                    stats.post_cut_dropped += m - keep_len;
                    for &(idx, entry) in &ops[..keep_len] {
                        io.apply_full_op(idx, entry)?;
                        stats.post_cut_applied += 1;
                    }
                } else {
                    stats.post_cut_dropped += m;
                }
            }
            CrashMode::RandomSubsetWithTorn512B => {
                let mut keep: Vec<bool> = (0..m).map(|_| rng.random_bool(0.5)).collect();
                if !keep.iter().any(|&k| k) {
                    let forced = rng.random_range(0..m);
                    keep[forced] = true;
                }
                for (&(idx, entry), kept) in epoch.ops.iter().zip(keep) {
                    if !kept {
                        stats.post_cut_dropped += 1;
                        continue;
                    }
                    stats.post_cut_applied += 1;
                    if io.apply_torn_512b_op(idx, entry, rng)? {
                        stats.post_cut_torn_writes += 1;
                    }
                }
            }
        }

        // Drop everything after the selected volatile epoch (including its
        // closing barrier and any subsequent epochs).
        stats.post_cut_dropped += count_data_ops(&log.entries[epoch.end_idx..]);
    } else {
        stats.post_cut_dropped = count_data_ops(&log.entries[cut_idx..]);
    }

    io.out_file
        .sync_all()
        .context("sync replayed crash image")?;
    Ok(stats)
}

/// Contiguous slice of non-barrier `Write | Discard` entries strictly between
/// `LOG_FLUSH_FLAG` / `LOG_FUA_FLAG` barriers.
struct VolatileEpoch<'a> {
    start_idx: usize,
    end_idx: usize,
    ops: Vec<(usize, &'a LogWriteEntry)>,
}

struct ReplayIo {
    log_file: File,
    out_file: File,
    out_len: u64,
    ss: u64,
    io_buf: Vec<u8>,
    zeros: Vec<u8>,
}

impl ReplayIo {
    fn open(base_img: &Path, out_img: &Path, log: &ParsedLog) -> Result<Self> {
        if base_img != out_img {
            copy_sparse(base_img, out_img).with_context(|| {
                format!(
                    "copy base image {} to {}",
                    base_img.display(),
                    out_img.display()
                )
            })?;
        }
        let out_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(out_img)
            .with_context(|| format!("open out image {}", out_img.display()))?;
        let out_len = out_file
            .metadata()
            .with_context(|| format!("stat {}", out_img.display()))?
            .len();
        let log_file = File::open(&log.log_path)
            .with_context(|| format!("open log {}", log.log_path.display()))?;
        Ok(Self {
            log_file,
            out_file,
            out_len,
            ss: u64::from(log.superblock.sectorsize),
            io_buf: vec![0u8; IO_BUF_BYTES],
            zeros: vec![0u8; IO_BUF_BYTES],
        })
    }

    fn apply_full_op(&mut self, idx: usize, entry: &LogWriteEntry) -> Result<()> {
        let (target_off, byte_len) = checked_target_range_bounded(
            entry.sector,
            entry.nr_sectors,
            self.ss,
            self.out_len,
            idx,
        )?;
        match entry.kind {
            LogEntryKind::Write { payload_offset } => copy_range(
                &mut self.log_file,
                payload_offset,
                &mut self.out_file,
                target_off,
                byte_len,
                &mut self.io_buf,
            ),
            LogEntryKind::Discard => {
                zero_range(&mut self.out_file, target_off, byte_len, &self.zeros)
            }
            LogEntryKind::Mark { .. } | LogEntryKind::Barrier => Ok(()),
        }
    }

    fn apply_torn_512b_op(
        &mut self,
        idx: usize,
        entry: &LogWriteEntry,
        rng: &mut ChaCha8Rng,
    ) -> Result<bool> {
        match entry.kind {
            LogEntryKind::Discard => {
                self.apply_full_op(idx, entry)?;
                Ok(false)
            }
            LogEntryKind::Write { payload_offset } => {
                let (target_off, byte_len) = checked_target_range_bounded(
                    entry.sector,
                    entry.nr_sectors,
                    self.ss,
                    self.out_len,
                    idx,
                )?;
                if byte_len >= 2 * TORN_CHUNK_BYTES {
                    let n_chunks = (byte_len / TORN_CHUNK_BYTES) as usize;
                    let mut chunk_keep: Vec<bool> =
                        (0..n_chunks).map(|_| rng.random_bool(0.5)).collect();
                    if !chunk_keep.iter().any(|&k| k) {
                        let pick = rng.random_range(0..n_chunks);
                        chunk_keep[pick] = true;
                    }
                    if chunk_keep.iter().all(|&k| k) {
                        let drop_idx = rng.random_range(0..n_chunks);
                        chunk_keep[drop_idx] = false;
                    }
                    for (c, &keep_chunk) in chunk_keep.iter().enumerate() {
                        if keep_chunk {
                            let delta = (c as u64) * TORN_CHUNK_BYTES;
                            copy_range(
                                &mut self.log_file,
                                payload_offset + delta,
                                &mut self.out_file,
                                target_off + delta,
                                TORN_CHUNK_BYTES,
                                &mut self.io_buf,
                            )?;
                        }
                    }
                    Ok(true)
                } else {
                    copy_range(
                        &mut self.log_file,
                        payload_offset,
                        &mut self.out_file,
                        target_off,
                        byte_len,
                        &mut self.io_buf,
                    )?;
                    Ok(false)
                }
            }
            LogEntryKind::Mark { .. } | LogEntryKind::Barrier => unreachable!(),
        }
    }
}

fn is_data_op(entry: &LogWriteEntry) -> bool {
    matches!(
        entry.kind,
        LogEntryKind::Write { .. } | LogEntryKind::Discard
    )
}

fn count_data_ops(entries: &[LogWriteEntry]) -> usize {
    entries.iter().filter(|e| is_data_op(e)).count()
}

fn collect_volatile_epochs(entries: &[LogWriteEntry], cut_idx: usize) -> Vec<VolatileEpoch<'_>> {
    let mut epochs = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_ops: Vec<(usize, &LogWriteEntry)> = Vec::new();

    for (rel, entry) in entries[cut_idx..].iter().enumerate() {
        let idx = cut_idx + rel;
        if entry.is_flush() || entry.is_fua() {
            if let Some(start_idx) = cur_start.take() {
                epochs.push(VolatileEpoch {
                    start_idx,
                    end_idx: idx,
                    ops: std::mem::take(&mut cur_ops),
                });
            }
        } else if is_data_op(entry) {
            cur_start.get_or_insert(idx);
            cur_ops.push((idx, entry));
        }
    }
    if let Some(start_idx) = cur_start {
        epochs.push(VolatileEpoch {
            start_idx,
            end_idx: entries.len(),
            ops: cur_ops,
        });
    }
    epochs
}

fn read_le_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn checked_target_range(sector: u64, nr_sectors: u64, ss: u64, idx: u64) -> Result<(u64, u64)> {
    let byte_off = sector
        .checked_mul(ss)
        .with_context(|| format!("entry {idx}: sector offset overflow"))?;
    let byte_len = nr_sectors
        .checked_mul(ss)
        .with_context(|| format!("entry {idx}: byte length overflow"))?;
    byte_off
        .checked_add(byte_len)
        .with_context(|| format!("entry {idx}: target range overflow"))?;
    Ok((byte_off, byte_len))
}

fn checked_target_range_bounded(
    sector: u64,
    nr_sectors: u64,
    ss: u64,
    out_len: u64,
    idx: usize,
) -> Result<(u64, u64)> {
    let (byte_off, byte_len) = checked_target_range(sector, nr_sectors, ss, idx as u64)?;
    let end = byte_off + byte_len;
    ensure!(
        end <= out_len,
        "entry {idx}: target range [{byte_off}..{end}) exceeds image length {out_len}"
    );
    Ok((byte_off, byte_len))
}

fn copy_range(
    src: &mut File,
    src_off: u64,
    dst: &mut File,
    dst_off: u64,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<()> {
    src.seek(SeekFrom::Start(src_off))
        .with_context(|| format!("seek log to {src_off}"))?;
    dst.seek(SeekFrom::Start(dst_off))
        .with_context(|| format!("seek out image to {dst_off}"))?;
    while remaining > 0 {
        let n = remaining.min(buf.len() as u64) as usize;
        src.read_exact(&mut buf[..n])
            .context("read payload from log")?;
        dst.write_all(&buf[..n])
            .context("write payload to out image")?;
        remaining -= n as u64;
    }
    Ok(())
}

fn zero_range(dst: &mut File, dst_off: u64, mut remaining: u64, zeros: &[u8]) -> Result<()> {
    dst.seek(SeekFrom::Start(dst_off))
        .with_context(|| format!("seek out image to {dst_off} for discard"))?;
    while remaining > 0 {
        let n = remaining.min(zeros.len() as u64) as usize;
        dst.write_all(&zeros[..n])
            .context("zero discard range in out image")?;
        remaining -= n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    struct SyntheticLog {
        sectorsize: u32,
        nr_entries: u64,
        super_pad: u32,
        body: Vec<u8>,
    }

    impl SyntheticLog {
        fn new(sectorsize: u32) -> Self {
            Self {
                sectorsize,
                nr_entries: 0,
                super_pad: 0,
                body: Vec::new(),
            }
        }

        fn push_header(
            &mut self,
            sector: u64,
            nr_sectors: u64,
            flags: u64,
            data_len: u64,
            inline: &[u8],
        ) {
            let ss = self.sectorsize as usize;
            let mut blk = vec![0u8; ss];
            blk[0..8].copy_from_slice(&sector.to_le_bytes());
            blk[8..16].copy_from_slice(&nr_sectors.to_le_bytes());
            blk[16..24].copy_from_slice(&flags.to_le_bytes());
            blk[24..32].copy_from_slice(&data_len.to_le_bytes());
            blk[32..32 + inline.len()].copy_from_slice(inline);
            self.body.extend_from_slice(&blk);
            self.nr_entries += 1;
        }

        fn write_data(&mut self, sector: u64, flags: u64, payload: &[u8]) {
            let ss = self.sectorsize as usize;
            assert_eq!(payload.len() % ss, 0);
            let nr_sectors = (payload.len() / ss) as u64;
            self.push_header(sector, nr_sectors, flags, 0, &[]);
            self.body.extend_from_slice(payload);
        }

        fn discard(&mut self, sector: u64, nr_sectors: u64) {
            self.push_header(sector, nr_sectors, LOG_DISCARD_FLAG, 0, &[]);
        }

        fn barrier(&mut self, flags: u64) {
            self.push_header(0, 0, flags, 0, &[]);
        }

        fn mark(&mut self, label: &str) {
            let mut bytes = label.as_bytes().to_vec();
            bytes.push(0); // Linux dm-log-writes includes trailing NUL
            self.push_header(0, 0, LOG_MARK_FLAG, bytes.len() as u64, &bytes);
        }

        fn write_to(&self, path: &Path) -> Result<()> {
            let ss = self.sectorsize as usize;
            let mut super_blk = vec![0u8; ss];
            super_blk[0..8].copy_from_slice(&WRITE_LOG_MAGIC.to_le_bytes());
            super_blk[8..16].copy_from_slice(&WRITE_LOG_VERSION.to_le_bytes());
            super_blk[16..24].copy_from_slice(&self.nr_entries.to_le_bytes());
            super_blk[24..28].copy_from_slice(&self.sectorsize.to_le_bytes());
            super_blk[28..32].copy_from_slice(&self.super_pad.to_le_bytes());
            let mut f = File::create(path)?;
            f.write_all(&super_blk)?;
            f.write_all(&self.body)?;
            f.sync_all()?;
            Ok(())
        }
    }

    #[test]
    fn parse_512b_all_entry_kinds() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log_path = dir.path().join("log512.bin");

        let mut syn = SyntheticLog::new(512);
        syn.write_data(1, 0, &vec![0xA1; 1024]); // idx 0: 2 sectors
        syn.write_data(4, LOG_FLUSH_FLAG | LOG_FUA_FLAG, &vec![0xB2; 512]); // idx 1: flush+FUA with data
        syn.barrier(LOG_FLUSH_FLAG); // idx 2: pure flush
        syn.discard(8, 3); // idx 3: 3-sector discard, 0 payload sectors
        syn.mark("checkpoint_1"); // idx 4: mark
        syn.write_data(12, LOG_METADATA_FLAG, &vec![0xC3; 512]); // idx 5: post-mark write
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        assert_eq!(parsed.superblock().sectorsize, 512);
        assert_eq!(parsed.superblock().nr_entries, 6);
        assert_eq!(parsed.entries().len(), 6);
        assert_eq!(parsed.find_mark("checkpoint_1"), Some(4));
        assert_eq!(parsed.find_mark("absent"), None);

        assert_eq!(
            parsed.entries()[0].kind,
            LogEntryKind::Write {
                payload_offset: 1024
            }
        );
        assert!(parsed.entries()[1].is_flush() && parsed.entries()[1].is_fua());
        assert_eq!(
            parsed.entries()[1].kind,
            LogEntryKind::Write {
                payload_offset: 2560
            }
        );
        assert_eq!(parsed.entries()[2].kind, LogEntryKind::Barrier);
        assert!(parsed.entries()[2].is_flush());
        assert_eq!(parsed.entries()[3].kind, LogEntryKind::Discard);
        assert!(parsed.entries()[3].is_discard());
        assert_eq!(parsed.entries()[3].nr_sectors, 3);
        assert_eq!(parsed.entries()[4].mark_label(), Some("checkpoint_1"));
        assert_eq!(
            parsed.entries()[5].kind,
            LogEntryKind::Write {
                payload_offset: 5120
            }
        );
        Ok(())
    }

    #[test]
    fn parse_4096b_sectorsize_and_super_padding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let log_path = dir.path().join("log4k.bin");
        let base_path = dir.path().join("base.img");
        let out_path = dir.path().join("out.img");

        std::fs::write(&base_path, vec![0x55u8; 4 * 4096])?;

        let mut syn = SyntheticLog::new(4096);
        // Non-zero garbage in superblock tail padding [28..32] must be ignored.
        syn.super_pad = 0xDEAD_BEEF;
        syn.write_data(2, 0, &vec![0x99u8; 2 * 4096]); // target bytes [8192..16384)
        syn.mark("after_write");
        syn.discard(1, 1); // target bytes [4096..8192) -> zeroed
        syn.write_data(0, LOG_FLUSH_FLAG, &vec![0x77u8; 4096]); // target bytes [0..4096)
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        assert_eq!(parsed.superblock().sectorsize, 4096);
        assert_eq!(parsed.find_mark("after_write"), Some(1));

        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let stats = replay_crash_state(
            &base_path,
            &out_path,
            &parsed,
            parsed.entries().len(),
            CrashMode::ExactBarrier,
            &mut rng,
        )?;
        assert_eq!(stats.pre_cut_writes, 2);
        assert_eq!(stats.pre_cut_discards, 1);

        let img = std::fs::read(&out_path)?;
        assert!(img[0..4096].iter().all(|&b| b == 0x77));
        assert!(img[4096..8192].iter().all(|&b| b == 0x00));
        assert!(img[8192..16384].iter().all(|&b| b == 0x99));
        Ok(())
    }

    #[test]
    fn parse_rejects_malformed_headers_and_truncation() -> Result<()> {
        let dir = tempfile::tempdir()?;

        // Bad magic
        let bad_magic = dir.path().join("bad_magic.bin");
        let mut blk = vec![0u8; 512];
        blk[0..8].copy_from_slice(&0x1234u64.to_le_bytes());
        blk[8..16].copy_from_slice(&WRITE_LOG_VERSION.to_le_bytes());
        blk[24..28].copy_from_slice(&512u32.to_le_bytes());
        std::fs::write(&bad_magic, &blk)?;
        assert!(ParsedLog::parse(&bad_magic).is_err());

        // Bad version
        let bad_ver = dir.path().join("bad_ver.bin");
        blk[0..8].copy_from_slice(&WRITE_LOG_MAGIC.to_le_bytes());
        blk[8..16].copy_from_slice(&2u64.to_le_bytes());
        std::fs::write(&bad_ver, &blk)?;
        assert!(ParsedLog::parse(&bad_ver).is_err());

        // Non-power-of-two sectorsize
        let bad_ss = dir.path().join("bad_ss.bin");
        blk[8..16].copy_from_slice(&WRITE_LOG_VERSION.to_le_bytes());
        blk[24..28].copy_from_slice(&1500u32.to_le_bytes());
        std::fs::write(&bad_ss, &blk)?;
        assert!(ParsedLog::parse(&bad_ss).is_err());

        // Truncated payload
        let trunc = dir.path().join("trunc.bin");
        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, 0, &vec![0xAA; 1024]);
        syn.write_to(&trunc)?;
        let raw = std::fs::read(&trunc)?;
        std::fs::write(&trunc, &raw[..raw.len() - 100])?;
        assert!(ParsedLog::parse(&trunc).is_err());

        // Mark data_len exceeding sector capacity
        let bad_mark = dir.path().join("bad_mark.bin");
        let mut syn = SyntheticLog::new(512);
        syn.push_header(0, 0, LOG_MARK_FLAG, 512, &[]);
        syn.write_to(&bad_mark)?;
        assert!(ParsedLog::parse(&bad_mark).is_err());
        Ok(())
    }

    #[test]
    fn replay_exact_barrier_applies_only_pre_cut_ops() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.img");
        let out_path = dir.path().join("out.img");
        let log_path = dir.path().join("log.bin");

        std::fs::write(&base_path, vec![0x11u8; 8 * 512])?;

        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, 0, &vec![0xAA; 512]);
        syn.write_data(1, LOG_FLUSH_FLAG, &vec![0xBB; 512]);
        syn.barrier(LOG_FLUSH_FLAG);
        syn.discard(2, 1);
        syn.mark("cut");
        syn.write_data(3, 0, &vec![0xCC; 512]);
        syn.discard(4, 1);
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        let cut_idx = parsed.find_mark("cut").unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let stats = replay_crash_state(
            &base_path,
            &out_path,
            &parsed,
            cut_idx,
            CrashMode::ExactBarrier,
            &mut rng,
        )?;
        assert_eq!(
            stats,
            ReplayStats {
                pre_cut_writes: 2,
                pre_cut_discards: 1,
                post_cut_applied: 0,
                post_cut_dropped: 2,
                post_cut_torn_writes: 0,
            }
        );

        let img = std::fs::read(&out_path)?;
        assert!(img[0..512].iter().all(|&b| b == 0xAA));
        assert!(img[512..1024].iter().all(|&b| b == 0xBB));
        assert!(img[1024..1536].iter().all(|&b| b == 0x00));
        assert!(img[1536..2560].iter().all(|&b| b == 0x11));
        Ok(())
    }

    #[test]
    fn replay_reordered_suffix_drops_oldest_and_applies_newest() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.img");
        let log_path = dir.path().join("log.bin");
        std::fs::write(&base_path, vec![0x22u8; 8 * 512])?;

        // Single barrier-free volatile epoch after cut: oldest prefix dropped,
        // newest suffix applied.
        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, LOG_FLUSH_FLAG, &vec![0xAA; 512]);
        syn.mark("cut");
        syn.write_data(1, 0, &vec![0xB1; 512]);
        syn.write_data(2, 0, &vec![0xB2; 512]);
        syn.write_data(3, 0, &vec![0xB3; 512]);
        syn.write_data(4, 0, &vec![0xB4; 512]);
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        let cut_idx = parsed.find_mark("cut").unwrap();

        for seed in 0..10u64 {
            let out_path = dir.path().join(format!("out_{seed}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(
                &base_path,
                &out_path,
                &parsed,
                cut_idx,
                CrashMode::ReorderedSuffix,
                &mut rng,
            )?;
            assert!((1..4).contains(&stats.post_cut_dropped));
            assert_eq!(stats.post_cut_applied, 4 - stats.post_cut_dropped);
            assert_eq!(stats.post_cut_torn_writes, 0);

            let img = std::fs::read(&out_path)?;
            assert!(img[0..512].iter().all(|&b| b == 0xAA));
            let expected_fills = [0xB1u8, 0xB2, 0xB3, 0xB4];
            for (i, &fill) in expected_fills.iter().enumerate() {
                let slice = &img[(i + 1) * 512..(i + 2) * 512];
                let want = if i < stats.post_cut_dropped {
                    0x22
                } else {
                    fill
                };
                assert!(
                    slice.iter().all(|&b| b == want),
                    "seed {seed} op {i}: expected {want:#x}"
                );
            }
        }

        // Single post-cut op (m == 1) is dropped cleanly.
        let single_log = dir.path().join("single.bin");
        let mut syn1 = SyntheticLog::new(512);
        syn1.mark("cut");
        syn1.write_data(1, 0, &vec![0xF0; 512]);
        syn1.write_to(&single_log)?;
        let parsed1 = ParsedLog::parse(&single_log)?;
        let out1 = dir.path().join("out_single.img");
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let stats1 = replay_crash_state(
            &base_path,
            &out1,
            &parsed1,
            0,
            CrashMode::ReorderedSuffix,
            &mut rng,
        )?;
        assert_eq!(stats1.post_cut_dropped, 1);
        assert_eq!(stats1.post_cut_applied, 0);
        assert!(std::fs::read(&out1)?[512..1024].iter().all(|&b| b == 0x22));
        Ok(())
    }

    #[test]
    fn replay_never_crosses_flush_or_fua_barriers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.img");
        std::fs::write(&base_path, vec![0x22u8; 16 * 512])?;

        // Case 1: ReorderedSuffix with a LOG_FLUSH_FLAG barrier between two
        // 2-op volatile epochs and a trailing single-op epoch after a FUA write.
        // Selected epoch MUST be epoch 1 (last epoch with >= 2 ops): epoch 0
        // and the closing barrier are replayed verbatim, epoch 1 is reordered,
        // and the FUA write + trailing epoch 2 are dropped.
        let log1 = dir.path().join("barriers_reorder.bin");
        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, LOG_FLUSH_FLAG, &vec![0xAA; 512]);
        syn.mark("cut");
        syn.write_data(1, 0, &vec![0xB1; 512]); // epoch 0
        syn.write_data(2, 0, &vec![0xB2; 512]); // epoch 0
        syn.barrier(LOG_FLUSH_FLAG);
        syn.write_data(3, 0, &vec![0xB3; 512]); // epoch 1 (selected)
        syn.write_data(4, 0, &vec![0xB4; 512]); // epoch 1 (selected)
        syn.write_data(5, LOG_FUA_FLAG, &vec![0xB5; 512]); // FUA barrier (after epoch 1)
        syn.write_data(6, 0, &vec![0xB6; 512]); // epoch 2 (single op -> dropped)
        syn.write_to(&log1)?;

        let parsed1 = ParsedLog::parse(&log1)?;
        let cut1 = parsed1.find_mark("cut").unwrap();
        for seed in 0..10u64 {
            let out = dir.path().join(format!("barriers_reorder_{seed}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(
                &base_path,
                &out,
                &parsed1,
                cut1,
                CrashMode::ReorderedSuffix,
                &mut rng,
            )?;
            // Epoch 0 (2 ops) + epoch 1 suffix (1 op) applied = 3;
            // epoch 1 prefix (1 op) + FUA write (1 op) + epoch 2 (1 op) dropped = 3.
            assert_eq!(stats.post_cut_applied, 3);
            assert_eq!(stats.post_cut_dropped, 3);
            assert_eq!(stats.post_cut_torn_writes, 0);

            let img = std::fs::read(&out)?;
            assert!(img[0..512].iter().all(|&b| b == 0xAA));
            // Pre-barrier epoch 0 MUST survive verbatim whenever epoch 1 survives.
            assert!(img[512..1024].iter().all(|&b| b == 0xB1));
            assert!(img[1024..1536].iter().all(|&b| b == 0xB2));
            // Epoch 1 has m == 2 -> cut == 1 -> sector 3 dropped, sector 4 applied.
            assert!(img[1536..2048].iter().all(|&b| b == 0x22));
            assert!(img[2048..2560].iter().all(|&b| b == 0xB4));
            // FUA barrier + epoch 2 MUST be dropped.
            assert!(img[2560..3072].iter().all(|&b| b == 0x22));
            assert!(img[3072..3584].iter().all(|&b| b == 0x22));
        }

        // Case 2: RandomSubsetWithTorn512B with a pre-barrier epoch, a
        // payload-carrying FLUSH|FUA barrier, a post-barrier epoch with a
        // 2048 B write, a closing FLUSH barrier, and a trailing 512 B write.
        // Selected epoch MUST be the 2048 B epoch: everything before it
        // (including the FLUSH|FUA write) survives verbatim, the 2048 B write
        // is torn at 512 B granularity, and the trailing post-FLUSH write is
        // dropped.
        let log2 = dir.path().join("barriers_torn.bin");
        let mut syn2 = SyntheticLog::new(512);
        syn2.mark("cut");
        syn2.write_data(0, 0, &vec![0xC0; 1024]); // epoch 0 (before barrier)
        syn2.write_data(2, LOG_FLUSH_FLAG | LOG_FUA_FLAG, &vec![0xC1; 512]); // barrier w/ payload
        syn2.write_data(4, 0, &vec![0xC2; 2048]); // epoch 1 (selected, >= 1024 B)
        syn2.barrier(LOG_FLUSH_FLAG);
        syn2.write_data(8, 0, &vec![0xC3; 512]); // epoch 2 (512 B only -> dropped)
        syn2.write_to(&log2)?;

        let parsed2 = ParsedLog::parse(&log2)?;
        for seed in 0..10u64 {
            let out = dir.path().join(format!("barriers_torn_{seed}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(
                &base_path,
                &out,
                &parsed2,
                0,
                CrashMode::RandomSubsetWithTorn512B,
                &mut rng,
            )?;
            // Epoch 0 (1) + barrier write (1) + single-op epoch 1 forced kept (1) = 3 applied;
            // epoch 2 (1) dropped = 1.
            assert_eq!(stats.post_cut_applied, 3);
            assert_eq!(stats.post_cut_dropped, 1);
            assert_eq!(stats.post_cut_torn_writes, 1);

            let img = std::fs::read(&out)?;
            // Pre-barrier epoch 0 and barrier write MUST be intact (never torn or dropped).
            assert!(img[0..1024].iter().all(|&b| b == 0xC0));
            assert!(img[1024..1536].iter().all(|&b| b == 0xC1));
            // Epoch 1 (2048 B at sector 4) MUST be torn at 512 B boundaries.
            let mut new_chunks = 0usize;
            let mut old_chunks = 0usize;
            for c in 0..4 {
                let s = &img[(4 + c) * 512..(5 + c) * 512];
                if s.iter().all(|&b| b == 0xC2) {
                    new_chunks += 1;
                } else if s.iter().all(|&b| b == 0x22) {
                    old_chunks += 1;
                } else {
                    panic!("torn write corrupted bytes outside 512 B chunk boundary");
                }
            }
            assert!(new_chunks >= 1 && old_chunks >= 1 && new_chunks + old_chunks == 4);
            // Post-barrier epoch 2 MUST be dropped.
            assert!(img[8 * 512..9 * 512].iter().all(|&b| b == 0x22));
        }

        // Case 3: Every post-cut op carries LOG_FUA_FLAG -> no volatile epoch
        // exists, so both ReorderedSuffix and RandomSubsetWithTorn512B cut
        // safely at cut_idx without crossing barriers.
        let log3 = dir.path().join("all_fua.bin");
        let mut syn3 = SyntheticLog::new(512);
        syn3.mark("cut");
        syn3.write_data(0, LOG_FUA_FLAG, &vec![0xD0; 1024]);
        syn3.write_data(2, LOG_FUA_FLAG, &vec![0xD1; 1024]);
        syn3.write_to(&log3)?;
        let parsed3 = ParsedLog::parse(&log3)?;
        for mode in [
            CrashMode::ReorderedSuffix,
            CrashMode::RandomSubsetOutOfOrder,
            CrashMode::RandomSubsetWithTorn512B,
        ] {
            let out = dir.path().join(format!("all_fua_{mode:?}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(1);
            let stats = replay_crash_state(&base_path, &out, &parsed3, 0, mode, &mut rng)?;
            assert_eq!(stats.post_cut_applied, 0);
            assert_eq!(stats.post_cut_dropped, 2);
            assert_eq!(stats.post_cut_torn_writes, 0);
            assert!(std::fs::read(&out)?[0..2048].iter().all(|&b| b == 0x22));
        }
        Ok(())
    }

    #[test]
    fn replay_random_subset_tears_writes_at_512b_granularity() -> Result<()> {
        let dir = tempfile::tempdir()?;

        // Case 1: 512 B sectorsize with multi-sector writes (>= 1024 B) + 512 B write + discard.
        let base512 = dir.path().join("base512.img");
        let log512 = dir.path().join("log512.bin");
        std::fs::write(&base512, vec![0x33u8; 16 * 512])?;

        let mut syn = SyntheticLog::new(512);
        syn.mark("cut");
        syn.write_data(0, 0, &vec![0xE0; 4 * 512]); // 2048 B -> torn into strict proper subset
        syn.write_data(4, 0, &vec![0xE1; 2 * 512]); // 1024 B -> torn into strict proper subset
        syn.write_data(6, 0, &vec![0xE2; 512]); // 512 B -> atomic if kept
        syn.discard(8, 2);
        syn.write_to(&log512)?;
        let parsed = ParsedLog::parse(&log512)?;

        let mut saw_torn = false;
        for seed in 0..20u64 {
            let out_a = dir.path().join(format!("torn512_{seed}_a.img"));
            let out_b = dir.path().join(format!("torn512_{seed}_b.img"));
            let mut rng_a = ChaCha8Rng::seed_from_u64(seed);
            let mut rng_b = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(
                &base512,
                &out_a,
                &parsed,
                0,
                CrashMode::RandomSubsetWithTorn512B,
                &mut rng_a,
            )?;
            let stats_b = replay_crash_state(
                &base512,
                &out_b,
                &parsed,
                0,
                CrashMode::RandomSubsetWithTorn512B,
                &mut rng_b,
            )?;
            assert_eq!(stats, stats_b);
            assert_eq!(std::fs::read(&out_a)?, std::fs::read(&out_b)?);
            assert!(stats.post_cut_applied >= 1);
            assert_eq!(stats.post_cut_applied + stats.post_cut_dropped, 4);

            let img = std::fs::read(&out_a)?;
            let mut observed_torn = 0usize;
            for (byte_off, chunks, fill) in [(0usize, 4usize, 0xE0u8), (4 * 512, 2, 0xE1)] {
                let mut new_chunks = 0usize;
                let mut old_chunks = 0usize;
                for c in 0..chunks {
                    let s = &img[byte_off + c * 512..byte_off + (c + 1) * 512];
                    if s.iter().all(|&b| b == fill) {
                        new_chunks += 1;
                    } else if s.iter().all(|&b| b == 0x33) {
                        old_chunks += 1;
                    } else {
                        panic!("chunk partially corrupted outside 512 B boundary");
                    }
                }
                if new_chunks > 0 {
                    assert!(
                        old_chunks > 0,
                        "kept write >= 1024 B must be a strict proper subset of 512 B chunks"
                    );
                    observed_torn += 1;
                    saw_torn = true;
                }
            }
            assert_eq!(observed_torn, stats.post_cut_torn_writes);
        }
        assert!(saw_torn, "expected at least one torn write across 20 seeds");

        // Case 2: 4096 B sectorsize — single 1-sector (4096 B) post-cut write
        // must be torn at 512 B sub-sector granularity (8 chunks) after scaling.
        let base4k = dir.path().join("base4k.img");
        let log4k = dir.path().join("log4k.bin");
        std::fs::write(&base4k, vec![0x44u8; 2 * 4096])?;

        let mut syn4k = SyntheticLog::new(4096);
        syn4k.mark("cut");
        syn4k.write_data(1, 0, &vec![0xD5; 4096]); // single 4096 B op -> forced kept & torn
        syn4k.write_to(&log4k)?;
        let parsed4k = ParsedLog::parse(&log4k)?;

        let out4k = dir.path().join("out4k.img");
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let stats4k = replay_crash_state(
            &base4k,
            &out4k,
            &parsed4k,
            0,
            CrashMode::RandomSubsetWithTorn512B,
            &mut rng,
        )?;
        assert_eq!(stats4k.post_cut_applied, 1);
        assert_eq!(stats4k.post_cut_dropped, 0);
        assert_eq!(stats4k.post_cut_torn_writes, 1);

        let img4k = std::fs::read(&out4k)?;
        assert!(img4k[0..4096].iter().all(|&b| b == 0x44));
        let mut new_512 = 0usize;
        let mut old_512 = 0usize;
        for c in 0..8 {
            let s = &img4k[4096 + c * 512..4096 + (c + 1) * 512];
            if s.iter().all(|&b| b == 0xD5) {
                new_512 += 1;
            } else if s.iter().all(|&b| b == 0x44) {
                old_512 += 1;
            } else {
                panic!("4K write torn outside 512 B boundaries");
            }
        }
        assert!(new_512 >= 1 && old_512 >= 1 && new_512 + old_512 == 8);
        Ok(())
    }

    #[test]
    fn copy_sparse_preserves_contents_and_holes() -> Result<()> {
        let dir = tempfile::tempdir()?;

        // 1. 0-byte file (both fresh dst and overwriting a non-empty dst).
        let empty_src = dir.path().join("empty.src");
        let empty_dst = dir.path().join("empty.dst");
        File::create(&empty_src)?;
        copy_sparse(&empty_src, &empty_dst)?;
        assert_eq!(std::fs::read(&empty_dst)?, Vec::<u8>::new());

        std::fs::write(&empty_dst, vec![0xAAu8; 4096])?;
        copy_sparse(&empty_src, &empty_dst)?;
        assert_eq!(std::fs::read(&empty_dst)?, Vec::<u8>::new());

        // 2. Leading, middle, and trailing zero regions with non-aligned tail length.
        let mut trailing_zero_data = vec![0u8; 5 * IO_BUF_BYTES + 137];
        // Chunk 0: leading zeros
        // Chunk 1: non-zero island
        trailing_zero_data[IO_BUF_BYTES..IO_BUF_BYTES + 4096].fill(0x5A);
        // Chunk 2: middle zeros
        // Chunk 3: non-zero pattern
        for (i, b) in trailing_zero_data[3 * IO_BUF_BYTES..3 * IO_BUF_BYTES + 1024]
            .iter_mut()
            .enumerate()
        {
            *b = ((i % 251) as u8).wrapping_add(1);
        }
        // Chunk 4 + 137-byte tail: trailing zeros

        let src_trailing_zero = dir.path().join("trailing_zero.src");
        let dst_trailing_zero = dir.path().join("trailing_zero.dst");
        std::fs::write(&src_trailing_zero, &trailing_zero_data)?;
        copy_sparse(&src_trailing_zero, &dst_trailing_zero)?;
        assert_eq!(std::fs::read(&dst_trailing_zero)?, trailing_zero_data);
        let tz_meta = std::fs::metadata(&dst_trailing_zero)?;
        assert_eq!(tz_meta.len(), trailing_zero_data.len() as u64);
        assert!(
            tz_meta.blocks() * 512 < tz_meta.len(),
            "expected sparse holes in dst (blocks={}, len={})",
            tz_meta.blocks(),
            tz_meta.len()
        );

        // 3. Leading + middle zeros with a non-zero non-aligned tail (3 * 64 KiB + 137 bytes).
        let mut non_zero_tail_data = vec![0u8; 3 * IO_BUF_BYTES + 137];
        non_zero_tail_data[IO_BUF_BYTES + 17..IO_BUF_BYTES + 529].fill(0xC3);
        non_zero_tail_data[3 * IO_BUF_BYTES..].fill(0x7E);

        let src_tail = dir.path().join("nonzero_tail.src");
        let dst_tail = dir.path().join("nonzero_tail.dst");
        std::fs::write(&src_tail, &non_zero_tail_data)?;
        copy_sparse(&src_tail, &dst_tail)?;
        assert_eq!(std::fs::read(&dst_tail)?, non_zero_tail_data);
        let tail_meta = std::fs::metadata(&dst_tail)?;
        assert_eq!(tail_meta.len(), non_zero_tail_data.len() as u64);
        assert!(
            tail_meta.blocks() * 512 < tail_meta.len(),
            "expected sparse holes in non-aligned tail dst (blocks={}, len={})",
            tail_meta.blocks(),
            tail_meta.len()
        );

        // 4. Overwriting an existing larger dense dst file truncates cleanly and reclaims holes.
        let overwrite_dst = dir.path().join("overwrite.dst");
        std::fs::write(&overwrite_dst, vec![0xFFu8; 6 * IO_BUF_BYTES + 999])?;
        copy_sparse(&src_tail, &overwrite_dst)?;
        assert_eq!(std::fs::read(&overwrite_dst)?, non_zero_tail_data);
        let ov_meta = std::fs::metadata(&overwrite_dst)?;
        assert_eq!(ov_meta.len(), non_zero_tail_data.len() as u64);
        assert!(
            ov_meta.blocks() * 512 < ov_meta.len(),
            "expected sparse holes after overwriting larger dst (blocks={}, len={})",
            ov_meta.blocks(),
            ov_meta.len()
        );

        // 5. Same-path copy is a clean no-op that preserves contents.
        copy_sparse(&src_tail, &src_tail)?;
        assert_eq!(std::fs::read(&src_tail)?, non_zero_tail_data);

        Ok(())
    }

    #[test]
    fn replay_epoch_crash_state_targets_specific_epoch_without_crossing_barriers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.img");
        let log_path = dir.path().join("epochs.bin");
        std::fs::write(&base_path, vec![0x22u8; 12 * 512])?;

        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, LOG_FLUSH_FLAG, &vec![0xAA; 512]);
        syn.mark("cut");
        syn.write_data(1, 0, &vec![0xB0; 1024]); // epoch 0: sectors 1..3
        syn.write_data(3, 0, &vec![0xB1; 512]); // epoch 0: sector 3
        syn.barrier(LOG_FLUSH_FLAG);
        syn.write_data(4, LOG_FUA_FLAG, &vec![0xBF; 512]); // FUA barrier w/ payload: sector 4
        syn.write_data(5, 0, &vec![0xC0; 1024]); // epoch 1: sectors 5..7
        syn.write_data(7, 0, &vec![0xC1; 512]); // epoch 1: sector 7
        syn.barrier(LOG_FLUSH_FLAG);
        syn.write_data(8, 0, &vec![0xD0; 512]); // epoch 2: sector 8
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        let cut_idx = parsed.find_mark("cut").unwrap();
        assert_eq!(count_volatile_epochs(&parsed, cut_idx)?, 3);
        assert_eq!(count_volatile_epochs(&parsed, parsed.entries().len())?, 0);
        assert!(count_volatile_epochs(&parsed, parsed.entries().len() + 1).is_err());

        // Out-of-range epoch_idx is rejected.
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        assert!(
            replay_epoch_crash_state(
                &base_path,
                &dir.path().join("oob.img"),
                &parsed,
                cut_idx,
                3,
                CrashMode::ExactBarrier,
                &mut rng,
            )
            .is_err()
        );

        // Epoch 0: pre-cut survives; FUA barrier + epoch 1 + epoch 2 are always dropped.
        for mode in [
            CrashMode::ExactBarrier,
            CrashMode::ReorderedSuffix,
            CrashMode::RandomSubsetOutOfOrder,
            CrashMode::RandomSubsetWithTorn512B,
        ] {
            let out = dir.path().join(format!("ep0_{mode:?}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(11);
            let stats =
                replay_epoch_crash_state(&base_path, &out, &parsed, cut_idx, 0, mode, &mut rng)?;
            assert_eq!(stats.pre_cut_writes, 1);
            assert_eq!(stats.post_cut_applied + stats.post_cut_dropped, 6);

            let img = std::fs::read(&out)?;
            assert!(img[0..512].iter().all(|&b| b == 0xAA));
            assert!(img[4 * 512..9 * 512].iter().all(|&b| b == 0x22));
            match mode {
                CrashMode::ExactBarrier => {
                    assert_eq!(stats.post_cut_applied, 0);
                    assert_eq!(stats.post_cut_dropped, 6);
                    assert!(img[512..4 * 512].iter().all(|&b| b == 0x22));
                }
                CrashMode::ReorderedSuffix => {
                    assert_eq!(stats.post_cut_applied, 1);
                    assert_eq!(stats.post_cut_dropped, 5);
                    assert!(img[512..3 * 512].iter().all(|&b| b == 0x22));
                    assert!(img[3 * 512..4 * 512].iter().all(|&b| b == 0xB1));
                }
                CrashMode::RandomSubsetOutOfOrder => {
                    assert_eq!(stats.post_cut_applied, 1);
                    assert_eq!(stats.post_cut_dropped, 5);
                }
                CrashMode::RandomSubsetWithTorn512B => {
                    assert!((1..=2).contains(&stats.post_cut_applied));
                }
            }
        }

        // Epoch 1: epoch 0 + FUA barrier survive verbatim; epoch 2 is always dropped.
        for mode in [
            CrashMode::ExactBarrier,
            CrashMode::ReorderedSuffix,
            CrashMode::RandomSubsetOutOfOrder,
            CrashMode::RandomSubsetWithTorn512B,
        ] {
            let out = dir.path().join(format!("ep1_{mode:?}.img"));
            let mut rng = ChaCha8Rng::seed_from_u64(29);
            let stats =
                replay_epoch_crash_state(&base_path, &out, &parsed, cut_idx, 1, mode, &mut rng)?;
            assert_eq!(stats.pre_cut_writes, 1);
            assert_eq!(stats.post_cut_applied + stats.post_cut_dropped, 6);

            let img = std::fs::read(&out)?;
            assert!(img[0..512].iter().all(|&b| b == 0xAA));
            // Earlier epoch 0 and FUA barrier MUST survive verbatim.
            assert!(img[512..3 * 512].iter().all(|&b| b == 0xB0));
            assert!(img[3 * 512..4 * 512].iter().all(|&b| b == 0xB1));
            assert!(img[4 * 512..5 * 512].iter().all(|&b| b == 0xBF));
            // Later epoch 2 MUST be dropped.
            assert!(img[8 * 512..9 * 512].iter().all(|&b| b == 0x22));
            match mode {
                CrashMode::ExactBarrier => {
                    assert_eq!(stats.post_cut_applied, 3);
                    assert_eq!(stats.post_cut_dropped, 3);
                    assert!(img[5 * 512..8 * 512].iter().all(|&b| b == 0x22));
                }
                CrashMode::ReorderedSuffix => {
                    assert_eq!(stats.post_cut_applied, 4);
                    assert_eq!(stats.post_cut_dropped, 2);
                    assert!(img[5 * 512..7 * 512].iter().all(|&b| b == 0x22));
                    assert!(img[7 * 512..8 * 512].iter().all(|&b| b == 0xC1));
                }
                CrashMode::RandomSubsetOutOfOrder => {
                    assert_eq!(stats.post_cut_applied, 4);
                    assert_eq!(stats.post_cut_dropped, 2);
                }
                CrashMode::RandomSubsetWithTorn512B => {
                    assert!((4..=5).contains(&stats.post_cut_applied));
                    let s5 = &img[5 * 512..6 * 512];
                    let s6 = &img[6 * 512..7 * 512];
                    let c0_new = usize::from(s5.iter().all(|&b| b == 0xC0))
                        + usize::from(s6.iter().all(|&b| b == 0xC0));
                    if c0_new > 0 {
                        assert_eq!(c0_new, 1, "kept 1024 B write must be torn to 1 of 2 chunks");
                        assert_eq!(stats.post_cut_torn_writes, 1);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn replay_random_subset_out_of_order_drops_and_applies_subset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let base_path = dir.path().join("base.img");
        let log_path = dir.path().join("ooo.bin");
        std::fs::write(&base_path, vec![0x22u8; 8 * 512])?;

        // 4-op volatile epoch with an overlapping pair (op0 touches sectors 1..3,
        // op1 touches sectors 2..4) plus disjoint write + discard.
        let mut syn = SyntheticLog::new(512);
        syn.write_data(0, LOG_FLUSH_FLAG, &vec![0xAA; 512]);
        syn.mark("cut");
        syn.write_data(1, 0, &vec![0xB0; 1024]); // op0: sectors 1, 2
        syn.write_data(2, 0, &vec![0xB1; 1024]); // op1: sectors 2, 3
        syn.write_data(4, 0, &vec![0xB2; 512]); // op2: sector 4
        syn.discard(5, 1); // op3: sector 5 -> 0x00
        syn.write_to(&log_path)?;

        let parsed = ParsedLog::parse(&log_path)?;
        let cut_idx = parsed.find_mark("cut").unwrap();

        let mut saw_non_contiguous = false;
        let mut saw_reordered_overlap = false;
        let mut saw_in_order_overlap = false;

        for seed in 0..64u64 {
            let out_a = dir.path().join(format!("ooo_{seed}_a.img"));
            let out_b = dir.path().join(format!("ooo_{seed}_b.img"));
            let mut rng_a = ChaCha8Rng::seed_from_u64(seed);
            let mut rng_b = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(
                &base_path,
                &out_a,
                &parsed,
                cut_idx,
                CrashMode::RandomSubsetOutOfOrder,
                &mut rng_a,
            )?;
            let stats_b = replay_crash_state(
                &base_path,
                &out_b,
                &parsed,
                cut_idx,
                CrashMode::RandomSubsetOutOfOrder,
                &mut rng_b,
            )?;
            assert_eq!(stats, stats_b);
            let img = std::fs::read(&out_a)?;
            assert_eq!(img, std::fs::read(&out_b)?);

            assert_eq!(stats.pre_cut_writes, 1);
            assert!((1..=3).contains(&stats.post_cut_applied));
            assert!((1..=3).contains(&stats.post_cut_dropped));
            assert_eq!(stats.post_cut_applied + stats.post_cut_dropped, 4);
            assert_eq!(stats.post_cut_torn_writes, 0);
            assert!(img[0..512].iter().all(|&b| b == 0xAA));

            let sec = |s: usize| img[s * 512];
            for s in 1..6 {
                let b0 = sec(s);
                assert!(img[s * 512..(s + 1) * 512].iter().all(|&b| b == b0));
            }

            // op0 kept, op1 dropped, and a later op (op2 or op3) kept => non-contiguous subset.
            if sec(1) == 0xB0 && sec(3) == 0x22 && (sec(4) == 0xB2 || sec(5) == 0x00) {
                saw_non_contiguous = true;
            }
            // Both op0 and op1 kept with op1 applied before op0 => sec2 overwritten by op0.
            if sec(1) == 0xB0 && sec(2) == 0xB0 && sec(3) == 0xB1 {
                saw_reordered_overlap = true;
            }
            if sec(1) == 0xB0 && sec(2) == 0xB1 && sec(3) == 0xB1 {
                saw_in_order_overlap = true;
            }
        }
        assert!(
            saw_non_contiguous,
            "expected at least one non-contiguous subset across 64 seeds"
        );
        assert!(
            saw_reordered_overlap,
            "expected at least one cross-op reordered overlap across 64 seeds"
        );
        assert!(
            saw_in_order_overlap,
            "expected at least one in-order overlap across 64 seeds"
        );

        // Single-op volatile epoch (m == 1) is dropped cleanly.
        let single_log = dir.path().join("ooo_single.bin");
        let mut syn1 = SyntheticLog::new(512);
        syn1.mark("cut");
        syn1.write_data(1, 0, &vec![0xF0; 512]);
        syn1.write_to(&single_log)?;
        let parsed1 = ParsedLog::parse(&single_log)?;
        let out1 = dir.path().join("ooo_single.img");
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let stats1 = replay_crash_state(
            &base_path,
            &out1,
            &parsed1,
            0,
            CrashMode::RandomSubsetOutOfOrder,
            &mut rng,
        )?;
        assert_eq!(stats1.post_cut_applied, 0);
        assert_eq!(stats1.post_cut_dropped, 1);
        assert!(std::fs::read(&out1)?[512..1024].iter().all(|&b| b == 0x22));
        Ok(())
    }
}
