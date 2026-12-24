//! Per-disk activity counters, owned by each disk manager
//! (`DataDiskManager` / [`super::ParityDiskManager`]) and summed on demand by
//! `ArrayCore::stats()`. Every counter is attributed to the disk that produced
//! it; an array-level total is a sum across disks, never a separately-maintained
//! global.
//!
//! All types here are pure, deterministic, clock-free, and `Copy` (no heap
//! allocations, no wall-clock reads) so `ferraid-sim` exercises the exact same
//! counters as production.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::blockdev::DevError;

/// Which low-level IO operation produced a [`CoreDiskError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoOpKind {
    Read,
    Write,
    Flush,
    IntentRead,
    IntentWrite,
    IntentFlush,
}

impl IoOpKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Flush => "flush",
            Self::IntentRead => "intent_read",
            Self::IntentWrite => "intent_write",
            Self::IntentFlush => "intent_flush",
        }
    }
}

impl fmt::Display for IoOpKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Classification of a [`DevError`] carried by [`CoreDiskError`].
///
/// Mirrors [`DevError::is_fatal`] without collapsing [`DevError::InvalidRange`]
/// (a non-fatal caller/alignment error) into [`DevErrorClass::Fatal`] (a hard
/// media or dead-device failure).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevErrorClass {
    /// Permanent media/device failure (`DevError::Io { transient: false }` or
    /// `DevError::Dead`).
    Fatal,
    /// Retryable transient IO error (`DevError::Io { transient: true }`).
    Transient,
    /// Non-fatal caller/bounds/alignment rejection (`DevError::InvalidRange`).
    InvalidRange,
}

impl DevErrorClass {
    /// True iff this error class represents a fatal media/device failure
    /// (agrees identically with [`DevError::is_fatal`]).
    pub fn is_fatal(self) -> bool {
        matches!(self, DevErrorClass::Fatal)
    }

    /// True iff this error class represents a retryable transient IO error.
    pub(crate) fn is_transient(self) -> bool {
        matches!(self, DevErrorClass::Transient)
    }
}

/// Pure, clock-free record of the most recent device or intent-log IO error
/// observed on a disk. Wall-clock age (`last_error_age_ms`) is tracked outside
/// `ferraid-core` at the OS boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDiskError {
    pub op: IoOpKind,
    pub offset: u64,
    /// Raw OS errno when available; `None` for `DevError::Dead` / `InvalidRange`.
    pub errno: Option<i32>,
    /// Failure classification matching [`DevError::is_fatal`].
    pub class: DevErrorClass,
}

impl CoreDiskError {
    /// Classify a [`DevError`] at `(op, offset)` into a [`CoreDiskError`].
    pub(crate) fn from_dev_error(op: IoOpKind, offset: u64, err: &DevError) -> Self {
        match *err {
            DevError::Io { errno, transient } => Self {
                op,
                offset,
                errno: Some(errno),
                class: if transient {
                    DevErrorClass::Transient
                } else {
                    DevErrorClass::Fatal
                },
            },
            DevError::Dead => Self {
                op,
                offset,
                errno: None,
                class: DevErrorClass::Fatal,
            },
            DevError::InvalidRange => Self {
                op,
                offset,
                errno: None,
                class: DevErrorClass::InvalidRange,
            },
        }
    }

    /// True iff this error represents a fatal media/device failure.
    pub fn is_fatal(&self) -> bool {
        self.class.is_fatal()
    }

    /// True iff this error represents a retryable transient IO error.
    #[cfg(test)]
    pub(crate) fn is_transient(&self) -> bool {
        self.class.is_transient()
    }
}

fn fmt_offset_bytes(f: &mut fmt::Formatter<'_>, bytes: u64) -> fmt::Result {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    const TIB: u64 = 1024 * 1024 * 1024 * 1024;

    let (unit, label) = if bytes >= TIB {
        (TIB, "TiB")
    } else if bytes >= GIB {
        (GIB, "GiB")
    } else if bytes >= MIB {
        (MIB, "MiB")
    } else if bytes >= KIB {
        (KIB, "KiB")
    } else {
        return write!(f, "{bytes} B");
    };

    if bytes.is_multiple_of(unit) {
        write!(f, "{} {label}", bytes / unit)
    } else {
        write!(f, "{:.1} {label}", bytes as f64 / unit as f64)
    }
}

impl fmt::Display for CoreDiskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if matches!(self.class, DevErrorClass::Transient) {
            f.write_str("transient ")?;
        }
        write!(f, "{} error @ ", self.op)?;
        fmt_offset_bytes(f, self.offset)?;
        match (self.class, self.errno) {
            (DevErrorClass::InvalidRange, Some(errno)) => {
                write!(f, " (invalid range, errno {errno})")
            }
            (DevErrorClass::InvalidRange, None) => f.write_str(" (invalid range)"),
            (_, Some(errno)) => write!(f, " (errno {errno})"),
            (DevErrorClass::Fatal, None) => f.write_str(" (device dead)"),
            (DevErrorClass::Transient, None) => Ok(()),
        }
    }
}

/// Cumulative per-disk activity counters across guest, physical device, and
/// write-intent log layers.
///
/// `Copy` so disk managers can update metrics via `Cell<DiskMetrics>` and
/// share it via `Rc<Cell<DiskMetrics>>` with [`super::parity::IntentMeteredDev`]
/// — no `RefCell`, hence no borrow-across-await concern on the IO path.
/// Serde value type: appears per-member in status carried over the wire.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskMetrics {
    // Guest-level (attributed on data vdevs in `ArrayCore::{read, write}`)
    /// Guest read requests issued against this data vdev (0 for parity disks).
    pub guest_reads: u64,
    /// Guest write requests issued against this data vdev (0 for parity disks).
    pub guest_writes: u64,
    /// Total guest bytes read from this data vdev (0 for parity disks).
    pub guest_read_bytes: u64,
    /// Total guest bytes written to this data vdev (0 for parity disks).
    pub guest_write_bytes: u64,
    /// Guest reads on this data disk served by reconstruction while it was
    /// unhealthy (0 for parity disks).
    pub degraded_reads: u64,
    /// Times this disk's contents were reconstructed at a granule position
    /// (degraded reads + rebuild), attributed to the missing disk.
    pub reconstructed_granules: u64,

    // Device-level (attributed inside `managed::run_metered_pinned_io`)
    /// Physical read operations issued against this disk (data and parity alike).
    pub dev_reads: u64,
    /// Physical write operations issued against this disk (data and parity alike).
    pub dev_writes: u64,
    /// Physical bytes read from this disk.
    pub dev_read_bytes: u64,
    /// Physical bytes written to this disk.
    pub dev_write_bytes: u64,
    /// Physical flush operations issued against this disk.
    pub dev_flushes: u64,

    // Intent-level (attributed via `ParityDiskManager`'s `IntentMeteredDev<D>`)
    /// Write-intent log page reads issued for this parity disk.
    pub intent_reads: u64,
    /// Write-intent log page writes issued for this parity disk.
    pub intent_writes: u64,
    /// Write-intent log bytes transferred (reads + writes) for this parity disk.
    pub intent_bytes: u64,
    /// Write-intent log bytes read for this parity disk.
    #[serde(default)]
    pub intent_read_bytes: u64,
    /// Write-intent log bytes written for this parity disk.
    #[serde(default)]
    pub intent_write_bytes: u64,
    /// Write-intent log flushes issued for this parity disk.
    pub intent_flushes: u64,

    // Live depth, failures, and error counters
    /// Currently in-flight physical + intent IO operations (RAII-guarded).
    pub inflight: u32,
    /// This disk's live->Failed/Absent transitions over its life (typically 0
    /// or 1 until it is replaced and rebuilt, after which it can fail again).
    pub failed: u64,
    /// Physical read IO errors on this disk (fatal AND transient).
    pub read_errors: u64,
    /// Physical write/flush IO errors on this disk (fatal AND transient).
    pub write_errors: u64,
    /// Transient (retryable) IO errors observed across device and intent IO.
    pub transient_errors: u64,
    /// Write-intent log IO errors (fatal AND transient).
    pub intent_errors: u64,
    /// Most recent IO error observed on this disk (device or intent log).
    pub last_error: Option<CoreDiskError>,
}

impl DiskMetrics {
    /// Record one physical device read of `bytes` bytes.
    pub(crate) fn record_dev_read(&mut self, bytes: u64) {
        self.dev_reads += 1;
        self.dev_read_bytes = self.dev_read_bytes.saturating_add(bytes);
    }

    /// Record one physical device write of `bytes` bytes.
    pub(crate) fn record_dev_write(&mut self, bytes: u64) {
        self.dev_writes += 1;
        self.dev_write_bytes = self.dev_write_bytes.saturating_add(bytes);
    }

    /// Record one physical device flush.
    pub(crate) fn record_dev_flush(&mut self) {
        self.dev_flushes += 1;
    }

    /// Record one intent-log read of `bytes` bytes.
    pub(crate) fn record_intent_read(&mut self, bytes: u64) {
        self.intent_reads += 1;
        self.intent_read_bytes = self.intent_read_bytes.saturating_add(bytes);
        self.intent_bytes = self.intent_bytes.saturating_add(bytes);
    }

    /// Record one intent-log write of `bytes` bytes.
    pub(crate) fn record_intent_write(&mut self, bytes: u64) {
        self.intent_writes += 1;
        self.intent_write_bytes = self.intent_write_bytes.saturating_add(bytes);
        self.intent_bytes = self.intent_bytes.saturating_add(bytes);
    }

    /// Extract and zero all physical-device counters (`dev_*`, `intent_*`,
    /// `*_errors`, `failed`, and `last_error`) for archival into
    /// `ArrayCore::retired_stats` on disk replacement, while preserving
    /// vdev-scoped guest counters (`guest_*`, `degraded_reads`,
    /// `reconstructed_granules`) and the live `inflight` gauge.
    pub(crate) fn take_physical_metrics(&mut self) -> DiskMetrics {
        DiskMetrics {
            dev_reads: std::mem::take(&mut self.dev_reads),
            dev_writes: std::mem::take(&mut self.dev_writes),
            dev_read_bytes: std::mem::take(&mut self.dev_read_bytes),
            dev_write_bytes: std::mem::take(&mut self.dev_write_bytes),
            dev_flushes: std::mem::take(&mut self.dev_flushes),
            intent_reads: std::mem::take(&mut self.intent_reads),
            intent_writes: std::mem::take(&mut self.intent_writes),
            intent_bytes: std::mem::take(&mut self.intent_bytes),
            intent_read_bytes: std::mem::take(&mut self.intent_read_bytes),
            intent_write_bytes: std::mem::take(&mut self.intent_write_bytes),
            intent_flushes: std::mem::take(&mut self.intent_flushes),
            failed: std::mem::take(&mut self.failed),
            read_errors: std::mem::take(&mut self.read_errors),
            write_errors: std::mem::take(&mut self.write_errors),
            transient_errors: std::mem::take(&mut self.transient_errors),
            intent_errors: std::mem::take(&mut self.intent_errors),
            last_error: self.last_error.take(),
            ..DiskMetrics::default()
        }
    }

    /// Record one intent-log flush.
    pub(crate) fn record_intent_flush(&mut self) {
        self.intent_flushes += 1;
    }

    /// Classify and record a device or intent-log IO error (`read_errors` /
    /// `write_errors` / `intent_errors`, `transient_errors`, and `last_error`),
    /// returning the classified [`CoreDiskError`].
    pub(crate) fn record_io_error(
        &mut self,
        op: IoOpKind,
        offset: u64,
        err: &DevError,
    ) -> CoreDiskError {
        let core_err = CoreDiskError::from_dev_error(op, offset, err);
        match op {
            IoOpKind::Read => self.read_errors += 1,
            IoOpKind::Write | IoOpKind::Flush => self.write_errors += 1,
            IoOpKind::IntentRead | IoOpKind::IntentWrite | IoOpKind::IntentFlush => {
                self.intent_errors += 1;
            }
        }
        if core_err.class.is_transient() {
            self.transient_errors += 1;
        }
        self.last_error = Some(core_err);
        core_err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_error_class_matches_dev_error_fatality_across_all_variants() {
        let cases = [
            (
                DevError::Io {
                    errno: 5,
                    transient: false,
                },
                Some(5),
                DevErrorClass::Fatal,
                true,
                false,
                "\"fatal\"",
            ),
            (
                DevError::Io {
                    errno: 11,
                    transient: true,
                },
                Some(11),
                DevErrorClass::Transient,
                false,
                true,
                "\"transient\"",
            ),
            (
                DevError::Dead,
                None,
                DevErrorClass::Fatal,
                true,
                false,
                "\"fatal\"",
            ),
            (
                DevError::InvalidRange,
                None,
                DevErrorClass::InvalidRange,
                false,
                false,
                "\"invalid_range\"",
            ),
        ];

        for (
            dev_err,
            expected_errno,
            expected_class,
            expected_fatal,
            expected_transient,
            json_tag,
        ) in cases
        {
            let ce = CoreDiskError::from_dev_error(IoOpKind::Read, 4096, &dev_err);
            assert_eq!(ce.op, IoOpKind::Read);
            assert_eq!(ce.offset, 4096);
            assert_eq!(ce.errno, expected_errno);
            assert_eq!(ce.class, expected_class);
            assert_eq!(ce.is_fatal(), expected_fatal);
            assert_eq!(ce.is_fatal(), dev_err.is_fatal());
            assert_eq!(ce.is_transient(), expected_transient);

            let class_json = serde_json::to_string(&ce.class).unwrap();
            assert_eq!(class_json, json_tag);
            let roundtrip: CoreDiskError =
                serde_json::from_str(&serde_json::to_string(&ce).unwrap()).unwrap();
            assert_eq!(roundtrip, ce);
        }

        assert_eq!(IoOpKind::Read.to_string(), "read");
        assert_eq!(IoOpKind::Write.to_string(), "write");
        assert_eq!(IoOpKind::Flush.to_string(), "flush");
        assert_eq!(IoOpKind::IntentRead.to_string(), "intent_read");
        assert_eq!(IoOpKind::IntentWrite.to_string(), "intent_write");
        assert_eq!(IoOpKind::IntentFlush.to_string(), "intent_flush");
    }

    #[test]
    fn core_disk_error_display_formats_offset_class_and_errno() {
        let fatal_errno = CoreDiskError {
            op: IoOpKind::Read,
            offset: 64 * 1024,
            errno: Some(5),
            class: DevErrorClass::Fatal,
        };
        assert_eq!(fatal_errno.to_string(), "read error @ 64 KiB (errno 5)");

        let transient_errno = CoreDiskError {
            op: IoOpKind::Read,
            offset: 64 * 1024,
            errno: Some(11),
            class: DevErrorClass::Transient,
        };
        assert_eq!(
            transient_errno.to_string(),
            "transient read error @ 64 KiB (errno 11)"
        );

        let dead = CoreDiskError {
            op: IoOpKind::Write,
            offset: 3 * 512 * 1024,
            errno: None,
            class: DevErrorClass::Fatal,
        };
        assert_eq!(dead.to_string(), "write error @ 1.5 MiB (device dead)");

        let invalid = CoreDiskError {
            op: IoOpKind::IntentWrite,
            offset: 512,
            errno: None,
            class: DevErrorClass::InvalidRange,
        };
        assert_eq!(
            invalid.to_string(),
            "intent_write error @ 512 B (invalid range)"
        );

        let exact_gib = CoreDiskError {
            op: IoOpKind::Flush,
            offset: 2 * 1024 * 1024 * 1024,
            errno: Some(5),
            class: DevErrorClass::Fatal,
        };
        assert_eq!(exact_gib.to_string(), "flush error @ 2 GiB (errno 5)");

        let zero_off = CoreDiskError {
            op: IoOpKind::Read,
            offset: 0,
            errno: None,
            class: DevErrorClass::Fatal,
        };
        assert_eq!(zero_off.to_string(), "read error @ 0 B (device dead)");
    }
}
