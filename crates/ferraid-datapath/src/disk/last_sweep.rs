//! Host POSIX persistence for off-array `<intent_dir>/<pool_id>/last_sweep.json`.
//!
//! Stores a minimal JSON summary of the most recently completed `scrub` or
//! `verify` sweep so operators retain last-sweep visibility across daemon
//! restarts without mutating `ConfigPage`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_proto::status::LastSweepSummary;

use crate::disk::fs_atomic::{atomic_write_with_group, ensure_dir_mode_with_group, mon_group_gid};

pub const LAST_SWEEP_FILENAME: &str = "last_sweep.json";
const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Path to a pool's off-array last scrub/verify summary file:
/// `<intent_dir>/<pool_id>/last_sweep.json`.
pub fn last_sweep_path(intent_dir: &Path, pool_id: &str) -> PathBuf {
    intent_dir.join(pool_id).join(LAST_SWEEP_FILENAME)
}

/// Read `<intent_dir>/<pool_id>/last_sweep.json` locklessly.
///
/// Missing files and corrupt JSON return `Ok(None)` (corrupt observability
/// files must never prevent pool startup). Unexpected I/O errors propagate.
pub fn read_last_sweep(path: &Path) -> Result<Option<LastSweepSummary>> {
    match fs::read(path) {
        Ok(bytes) => match serde_json::from_slice(&bytes) {
            Ok(summary) => Ok(Some(summary)),
            Err(e) => {
                log::warn!(
                    "ignoring corrupt last_sweep summary at {}: {e}",
                    path.display()
                );
                Ok(None)
            }
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read last_sweep summary {}", path.display())),
    }
}

/// Atomically persist `<intent_dir>/<pool_id>/last_sweep.json` (`0o640`),
/// ensuring its parent directory exists (`0o750`).
pub fn write_last_sweep(path: &Path, summary: &LastSweepSummary) -> Result<()> {
    let gid = mon_group_gid();
    if let Some(parent) = path.parent() {
        ensure_dir_mode_with_group(parent, DIR_MODE, gid)
            .with_context(|| format!("create last_sweep dir {}", parent.display()))?;
    }
    let mut bytes = serde_json::to_vec_pretty(summary)
        .with_context(|| format!("serialize last_sweep summary for {}", path.display()))?;
    bytes.push(b'\n');
    atomic_write_with_group(path, &bytes, FILE_MODE, gid)
        .with_context(|| format!("write last_sweep summary {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::OpKind;
    use ferraid_proto::status::JobTerminalState;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::TempDir;

    fn sample_summary() -> LastSweepSummary {
        LastSweepSummary {
            op: OpKind::Scrub,
            finished_at_unix_ms: 1_750_000_000_000,
            duration_ms: 42_500,
            clean_bytes: 128 << 20,
            mismatched_bytes: 0,
            repaired_parity: 2,
            repaired_bytes: 512 << 10,
            terminal: JobTerminalState::Succeeded,
        }
    }

    #[test]
    fn roundtrip_permissions_and_corrupt_fallback() {
        let tmp = TempDir::new().unwrap();
        let path = last_sweep_path(tmp.path(), "00112233445566778899aabbccddeeff");
        assert_eq!(read_last_sweep(&path).unwrap(), None);

        let summary = sample_summary();
        write_last_sweep(&path, &summary).unwrap();
        assert_eq!(read_last_sweep(&path).unwrap(), Some(summary));
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE);

        // Corrupt JSON gracefully falls back to Ok(None).
        fs::write(&path, b"{not valid json").unwrap();
        assert_eq!(read_last_sweep(&path).unwrap(), None);
    }
}
