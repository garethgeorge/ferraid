//! Host POSIX persistence for unified `<intent_dir>/<pool_id>/checkpoints.state`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints};
use ferraid_core::meta::{PayloadPartUuid, PoolGuid};

use crate::disk::fs_atomic::{
    atomic_write_with_group, ensure_dir_mode_with_group, mon_group_gid, remove_file_synced,
};

pub const CHECKPOINTS_FILENAME: &str = "checkpoints.state";
const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Path to a pool's off-array unified task checkpoints file:
/// `<intent_dir>/<pool_id>/checkpoints.state`.
pub fn checkpoints_path(intent_dir: &Path, pool_id: &str) -> PathBuf {
    intent_dir.join(pool_id).join(CHECKPOINTS_FILENAME)
}

/// Read and authenticate `<intent_dir>/<pool_id>/checkpoints.state`.
///
/// Missing files and corrupt/invalid `SealedFrame` payloads return `Ok(None)`.
/// Other unexpected I/O errors are propagated.
pub fn read_checkpoints(path: &Path) -> Result<Option<TaskCheckpoints>> {
    match fs::read(path) {
        Ok(bytes) => {
            let decoded = TaskCheckpoints::decode_bytes(&bytes);
            if decoded.is_none() {
                log::warn!(
                    "ignoring corrupt or invalid task checkpoints at {}",
                    path.display()
                );
            }
            Ok(decoded)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read checkpoints {}", path.display())),
    }
}

/// Atomically persist `<intent_dir>/<pool_id>/checkpoints.state` (`0o640`),
/// ensuring its parent directory exists (`0o750`). Writes an unpadded v2
/// sealed CBOR frame (`32 + cbor_len` bytes) and unlinks the file if
/// `state.entries` is empty.
pub fn write_checkpoints(path: &Path, state: &TaskCheckpoints) -> Result<()> {
    if state.entries.is_empty() {
        return remove_checkpoints(path);
    }
    let Some(bytes) = state.encode_bytes() else {
        bail!(
            "refusing to write invalid task checkpoints to {}",
            path.display()
        );
    };
    let gid = mon_group_gid();
    if let Some(parent) = path.parent() {
        ensure_dir_mode_with_group(parent, DIR_MODE, gid)
            .with_context(|| format!("create checkpoints dir {}", parent.display()))?;
    }
    atomic_write_with_group(path, &bytes, FILE_MODE, gid)
        .with_context(|| format!("write checkpoints {}", path.display()))
}

/// Remove `<intent_dir>/<pool_id>/checkpoints.state`, ignoring `NotFound`.
pub fn remove_checkpoints(path: &Path) -> Result<()> {
    remove_file_synced(path).with_context(|| format!("remove checkpoints {}", path.display()))?;
    Ok(())
}

/// Replace or insert `updates` (keyed by `old_part_uuid`) in `path`, keeping
/// any existing compatible entries belonging to `array_guid` (e.g., preserving
/// `ClearData` entries while updating `SyncParity` entries). Unlinks `path` if
/// the resulting table is empty.
pub fn upsert_checkpoints(
    path: &Path,
    array_guid: PoolGuid,
    updates: &[TaskCheckpoint],
) -> Result<()> {
    let mut entries = match read_checkpoints(path)? {
        Some(existing) if existing.array_guid == array_guid => existing.entries,
        _ => Vec::new(),
    };
    // Enforce table mutual exclusion (`Rebuild*` vs `ClearData`/`SyncParity`).
    let incoming_is_rebuild = updates.iter().any(|u| u.task_kind.is_rebuild());
    let incoming_is_clear_or_sync = updates.iter().any(|u| !u.task_kind.is_rebuild());
    if incoming_is_rebuild && !incoming_is_clear_or_sync {
        entries.retain(|e| e.task_kind.is_rebuild());
    } else if incoming_is_clear_or_sync && !incoming_is_rebuild {
        entries.retain(|e| !e.task_kind.is_rebuild());
    }
    for upd in updates {
        if let Some(slot) = entries
            .iter_mut()
            .find(|e| e.old_part_uuid == upd.old_part_uuid)
        {
            *slot = upd.clone();
        } else {
            entries.push(upd.clone());
        }
    }
    write_checkpoints(
        path,
        &TaskCheckpoints {
            array_guid,
            entries,
        },
    )
}

/// Remove any entry matching `old_part_uuid` for `array_guid` from `path`,
/// atomically rewriting the remaining entries or unlinking `path` when empty.
/// Returns `true` if an entry was removed.
pub fn remove_checkpoint_for_member(
    path: &Path,
    array_guid: PoolGuid,
    old_part_uuid: PayloadPartUuid,
) -> Result<bool> {
    let Some(mut existing) = read_checkpoints(path)? else {
        return Ok(false);
    };
    if existing.array_guid != array_guid {
        return Ok(false);
    }
    let before = existing.entries.len();
    existing
        .entries
        .retain(|e| e.old_part_uuid != old_part_uuid);
    if existing.entries.len() == before {
        return Ok(false);
    }
    write_checkpoints(path, &existing)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::checkpoints::TaskKind;
    use ferraid_core::meta::{IntentPartUuid, MetaPartUuid, PayloadPartUuid, PoolGuid};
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

    #[test]
    fn roundtrip_upsert_remove_member_and_corrupt() {
        let tmp = TempDir::new().unwrap();
        let path = checkpoints_path(tmp.path(), "pool-abc");
        assert_eq!(path, tmp.path().join("pool-abc").join(CHECKPOINTS_FILENAME));
        assert_eq!(read_checkpoints(&path).unwrap(), None);

        let pool_guid = PoolGuid::from_bytes([0x12; 16]).unwrap();
        let s1 = sample_sync(0x34, 42 * 4096, false);
        let s2 = sample_sync(0x56, 84 * 4096, true);
        let table = TaskCheckpoints {
            array_guid: pool_guid,
            entries: vec![s1.clone(), s2.clone()],
        };
        write_checkpoints(&path, &table).unwrap();
        assert_eq!(read_checkpoints(&path).unwrap(), Some(table));
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE);

        // Upsert updates existing entry in place without dropping peer.
        let s1_updated = sample_sync(0x34, 128 * 4096, true);
        upsert_checkpoints(&path, pool_guid, std::slice::from_ref(&s1_updated)).unwrap();
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![s1_updated.clone(), s2.clone()]);

        // Remove first member leaves second intact.
        assert!(remove_checkpoint_for_member(&path, pool_guid, s1.old_part_uuid).unwrap());
        let loaded = read_checkpoints(&path).unwrap().unwrap();
        assert_eq!(loaded.entries, vec![s2.clone()]);

        // Remove last member unlinks file cleanly.
        assert!(remove_checkpoint_for_member(&path, pool_guid, s2.old_part_uuid).unwrap());
        assert!(!path.exists());
        assert!(!remove_checkpoint_for_member(&path, pool_guid, s2.old_part_uuid).unwrap());

        // Corrupting the file makes decode return Ok(None).
        write_checkpoints(&path, &TaskCheckpoints::single(pool_guid, s1_updated)).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        bytes[100] ^= 0x01;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(read_checkpoints(&path).unwrap(), None);

        remove_checkpoints(&path).unwrap();
        assert!(!path.exists());
        remove_checkpoints(&path).unwrap();
    }
}
