//! Host POSIX persistence for unified `<intent_dir>/<pool_id>/checkpoints.state`.
//!
//! Stored as a preallocated `1 MiB` contiguous A/B container
//! ([`CHECKPOINTS_MIN_BYTES`], `512 KiB` per slot) holding active background
//! task checkpoints and the most recent `scrub`/`verify` [`LastSweepSummary`].
//! Once created, `checkpoints.state` stays on disk for the pool's lifetime
//! (preserving `last_sweep` even when `entries` is empty).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use ferraid_core::array::status::LastSweepSummary;
use ferraid_core::checkpoints::{
    CHECKPOINTS_MIN_BYTES, TaskCheckpoint, TaskCheckpoints, read_checkpoints_dev,
    read_checkpoints_dev_lockless, write_checkpoints_dev,
};
use ferraid_core::meta::{PayloadPartUuid, PoolGuid};

use crate::disk::device::{
    InspectBacking, ReadWrite, is_not_found, open_exclusive_backing, open_inspect_backing,
};
use crate::disk::fs_atomic::{ensure_sized_regular_file, mon_group_gid, remove_file_synced};

pub const CHECKPOINTS_FILENAME: &str = "checkpoints.state";
const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Serializes same-process read-modify-write updates to `checkpoints.state`
/// across coordinator background offload tasks (`write_last_sweep`,
/// `upsert_checkpoints`, `remove_checkpoint_for_member`).
static CHECKPOINTS_FILE_LOCK: Mutex<()> = Mutex::new(());

/// Path to a pool's off-array unified task checkpoints container:
/// `<intent_dir>/<pool_id>/checkpoints.state`.
pub fn checkpoints_path(intent_dir: &Path, pool_id: &str) -> PathBuf {
    intent_dir.join(pool_id).join(CHECKPOINTS_FILENAME)
}

/// Read and authenticate `<intent_dir>/<pool_id>/checkpoints.state` locklessly
/// (safe concurrently against a live daemon, with 1 bounded ABA retry).
///
/// Missing, blank, and corrupt/invalid payloads return `Ok(None)`. Unexpected
/// I/O errors propagate.
pub fn read_checkpoints(path: &Path) -> Result<Option<TaskCheckpoints>> {
    let dev = match open_inspect_backing(path).and_then(InspectBacking::into_file_dev) {
        Ok(d) => d,
        Err(e) if is_not_found(&e) => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("open checkpoints {}", path.display())),
    };
    let (decoded, both_blank) = smol::block_on(read_checkpoints_dev_lockless(&dev, None))
        .with_context(|| format!("read checkpoints {}", path.display()))?;
    if decoded.is_none() && !both_blank {
        log::warn!(
            "ignoring corrupt or invalid task checkpoints at {}",
            path.display()
        );
    }
    Ok(decoded.map(|(_, d)| d.state))
}

fn open_checkpoints_rw(
    path: &Path,
    create_if_missing: bool,
) -> Result<Option<ferraid_core::file_dev::FileDev>> {
    if create_if_missing || path.exists() {
        let gid = mon_group_gid();
        ensure_sized_regular_file(
            path,
            CHECKPOINTS_MIN_BYTES,
            FILE_MODE,
            DIR_MODE,
            gid,
            gid,
            true,
        )
        .with_context(|| format!("ensure checkpoints container {}", path.display()))?;
    }
    match open_exclusive_backing::<ReadWrite>(path) {
        Ok(b) => Ok(Some(b.into_file_dev()?)),
        Err(e) if !create_if_missing && is_not_found(&e) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("lock checkpoints {}", path.display())),
    }
}

/// Durably write `state` into `<intent_dir>/<pool_id>/checkpoints.state`
/// (`1 MiB` preallocated A/B container, `0o640`). Never unlinks on empty `entries`.
pub fn write_checkpoints(path: &Path, state: &TaskCheckpoints) -> Result<()> {
    let _guard = CHECKPOINTS_FILE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dev = open_checkpoints_rw(path, true)?.expect("create_if_missing guarantees container");
    smol::block_on(write_checkpoints_dev(&dev, state))
        .with_context(|| format!("write checkpoints {}", path.display()))?;
    Ok(())
}

/// Remove `<intent_dir>/<pool_id>/checkpoints.state`, ignoring `NotFound`.
pub fn remove_checkpoints(path: &Path) -> Result<()> {
    let _guard = CHECKPOINTS_FILE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    remove_file_synced(path).with_context(|| format!("remove checkpoints {}", path.display()))?;
    Ok(())
}

/// Serialized read-modify-write helper for `checkpoints.state` (ensures the
/// container exists, acquires exclusive lock, loads any existing state for
/// `array_guid`, applies `f`, and commits if `f` returns `true`).
fn update_checkpoints(
    path: &Path,
    array_guid: PoolGuid,
    create_if_missing: bool,
    f: impl FnOnce(&mut TaskCheckpoints) -> bool,
) -> Result<bool> {
    let _guard = CHECKPOINTS_FILE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(dev) = open_checkpoints_rw(path, create_if_missing)? else {
        return Ok(false);
    };
    let mut state = match smol::block_on(read_checkpoints_dev(&dev, Some(array_guid)))
        .with_context(|| format!("read checkpoints {}", path.display()))?
    {
        Some((_, d)) => d.state,
        None => TaskCheckpoints::empty(array_guid),
    };
    if !f(&mut state) {
        return Ok(false);
    }
    smol::block_on(write_checkpoints_dev(&dev, &state))
        .with_context(|| format!("write checkpoints {}", path.display()))?;
    Ok(true)
}

/// Replace or insert `updates` (keyed by `old_part_uuid`) in `path`, preserving
/// compatible entries and `last_sweep`.
pub fn upsert_checkpoints(
    path: &Path,
    array_guid: PoolGuid,
    updates: &[TaskCheckpoint],
) -> Result<()> {
    if updates.is_empty() {
        return Ok(());
    }
    update_checkpoints(path, array_guid, true, |state| {
        let incoming_is_replacement = updates.iter().any(|u| u.task_kind.is_replacement());
        let incoming_is_clear_or_sync = updates.iter().any(|u| !u.task_kind.is_replacement());
        if incoming_is_replacement && !incoming_is_clear_or_sync {
            state.entries.retain(|e| e.task_kind.is_replacement());
        } else if incoming_is_clear_or_sync && !incoming_is_replacement {
            state.entries.retain(|e| !e.task_kind.is_replacement());
        }
        for upd in updates {
            if let Some(slot) = state
                .entries
                .iter_mut()
                .find(|e| e.old_part_uuid == upd.old_part_uuid)
            {
                *slot = upd.clone();
            } else {
                state.entries.push(upd.clone());
            }
        }
        true
    })?;
    Ok(())
}

/// Remove any entry matching `old_part_uuid` for `array_guid` from `path`,
/// preserving `last_sweep` (and never unlinking `path`). Returns `true` if an
/// entry was removed.
pub fn remove_checkpoint_for_member(
    path: &Path,
    array_guid: PoolGuid,
    old_part_uuid: PayloadPartUuid,
) -> Result<bool> {
    update_checkpoints(path, array_guid, false, |state| {
        let before = state.entries.len();
        state.entries.retain(|e| e.old_part_uuid != old_part_uuid);
        state.entries.len() != before
    })
}

/// Persist the most recently completed `scrub`/`verify` summary inside
/// `checkpoints.state` while preserving any active task checkpoint entries.
pub fn write_last_sweep(
    path: &Path,
    array_guid: PoolGuid,
    summary: &LastSweepSummary,
) -> Result<()> {
    update_checkpoints(path, array_guid, true, |state| {
        state.last_sweep = Some(summary.clone());
        true
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::OpKind;
    use ferraid_core::array::status::JobTerminalState;
    use ferraid_core::checkpoints::TaskKind;
    use ferraid_core::meta::{IntentPartUuid, MetaPartUuid};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::TempDir;

    fn sample_sync(seed: u8, cursor_bytes: u64, clean_pause: bool) -> TaskCheckpoint {
        let pu = PayloadPartUuid::from_bytes([seed; 16]).unwrap();
        TaskCheckpoint {
            task_kind: TaskKind::SyncParity,
            clean_pause,
            phase: 0,
            old_part_uuid: pu,
            new_part_uuid: pu,
            new_meta_part_uuid: Some(
                MetaPartUuid::from_bytes([seed.wrapping_add(0x40); 16]).unwrap(),
            ),
            new_intent_part_uuid: Some(
                IntentPartUuid::from_bytes([seed.wrapping_add(0x80); 16]).unwrap(),
            ),
            cursor_bytes,
            parity_epoch: 3,
        }
    }

    fn sample_sweep(op: OpKind) -> LastSweepSummary {
        LastSweepSummary {
            op,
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
    fn roundtrip_upsert_remove_member_last_sweep_and_corrupt() {
        let tmp = TempDir::new().unwrap();
        let path = checkpoints_path(tmp.path(), "pool-abc");
        assert_eq!(path, tmp.path().join("pool-abc").join(CHECKPOINTS_FILENAME));
        assert_eq!(read_checkpoints(&path).unwrap(), None);

        let pool_guid = PoolGuid::from_bytes([0x12; 16]).unwrap();
        let s1 = sample_sync(0x34, 42 * 4096, false);
        let s2 = sample_sync(0x56, 84 * 4096, true);
        let sweep = sample_sweep(OpKind::Scrub);
        let table = TaskCheckpoints {
            array_guid: pool_guid,
            entries: vec![s1.clone(), s2.clone()],
            last_sweep: None,
        };
        write_checkpoints(&path, &table).unwrap();
        assert_eq!(read_checkpoints(&path).unwrap(), Some(table));
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            FILE_MODE
        );
        assert_eq!(fs::metadata(&path).unwrap().len(), CHECKPOINTS_MIN_BYTES);

        // write_last_sweep preserves active entries.
        write_last_sweep(&path, pool_guid, &sweep).unwrap();
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![s1.clone(), s2.clone()]);
        assert_eq!(loaded.last_sweep, Some(sweep.clone()));

        // Upsert updates existing entry without dropping peer or last_sweep.
        let s1_updated = sample_sync(0x34, 128 * 4096, true);
        upsert_checkpoints(&path, pool_guid, std::slice::from_ref(&s1_updated)).unwrap();
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![s1_updated.clone(), s2.clone()]);
        assert_eq!(loaded.last_sweep, Some(sweep.clone()));

        // Removing all entries preserves file + last_sweep (never unlinks).
        assert!(remove_checkpoint_for_member(&path, pool_guid, s1.old_part_uuid).unwrap());
        assert!(remove_checkpoint_for_member(&path, pool_guid, s2.old_part_uuid).unwrap());
        assert!(path.exists());
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert!(loaded.entries.is_empty());
        assert_eq!(loaded.last_sweep, Some(sweep));
        assert!(!remove_checkpoint_for_member(&path, pool_guid, s2.old_part_uuid).unwrap());

        // Corrupting both A/B slots yields Ok(None).
        fs::write(&path, vec![0xAAu8; CHECKPOINTS_MIN_BYTES as usize]).unwrap();
        assert_eq!(read_checkpoints(&path).unwrap(), None);

        remove_checkpoints(&path).unwrap();
        assert!(!path.exists());
        remove_checkpoints(&path).unwrap();
    }

    #[test]
    fn upsert_switches_replacement_and_clear_sync_groups_and_handles_blank_or_dir_paths() {
        let tmp = TempDir::new().unwrap();
        let path = checkpoints_path(tmp.path(), "pool-switch");
        let pool_guid = PoolGuid::from_bytes([0x24; 16]).unwrap();

        // Empty updates slice is a no-op and does not create the file.
        upsert_checkpoints(&path, pool_guid, &[]).unwrap();
        assert!(!path.exists());

        // Removing from a non-existent file returns Ok(false) without creating it.
        let pu_sync = PayloadPartUuid::from_bytes([0x31; 16]).unwrap();
        assert!(!remove_checkpoint_for_member(&path, pool_guid, pu_sync).unwrap());
        assert!(!path.exists());

        // Blank preallocated 1 MiB file (`both_blank == true`) reads as Ok(None).
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, vec![0u8; CHECKPOINTS_MIN_BYTES as usize]).unwrap();
        assert_eq!(read_checkpoints(&path).unwrap(), None);

        // Passing a directory to read_checkpoints propagates an error (not NotFound).
        assert!(read_checkpoints(tmp.path()).is_err());

        // Seed with a SyncParity entry, then upsert a RebuildData replacement entry:
        // replacement upsert must evict the non-replacement SyncParity entry.
        let sync_entry = sample_sync(0x31, 4096, false);
        upsert_checkpoints(&path, pool_guid, std::slice::from_ref(&sync_entry)).unwrap();
        let rebuild_entry = TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: PayloadPartUuid::from_bytes([0x41; 16]).unwrap(),
            new_part_uuid: PayloadPartUuid::from_bytes([0x42; 16]).unwrap(),
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 8192,
            parity_epoch: 0,
        };
        upsert_checkpoints(&path, pool_guid, std::slice::from_ref(&rebuild_entry)).unwrap();
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![rebuild_entry.clone()]);

        // Upserting a Clear / SyncParity entry evicts the replacement entry.
        upsert_checkpoints(&path, pool_guid, std::slice::from_ref(&sync_entry)).unwrap();
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![sync_entry]);
    }
}
