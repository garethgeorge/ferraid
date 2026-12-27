//! Host POSIX persistence for off-array `<intent_dir>/<pool_id>/rebuild.state`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_core::rebuild_state::RebuildState;

use crate::disk::fs_atomic::{
    atomic_write_with_group, ensure_dir_mode_with_group, mon_group_gid, remove_file_synced,
};

pub const REBUILD_STATE_FILENAME: &str = "rebuild.state";
const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Path to a pool's off-array rebuild checkpoint file:
/// `<intent_dir>/<pool_id>/rebuild.state`.
pub fn rebuild_state_path(intent_dir: &Path, pool_id: &str) -> PathBuf {
    intent_dir.join(pool_id).join(REBUILD_STATE_FILENAME)
}

/// Read and authenticate `<intent_dir>/<pool_id>/rebuild.state`.
///
/// Missing files and corrupt `SealedPage` payloads return `Ok(None)`. Other
/// unexpected I/O errors are propagated.
pub fn read_rebuild_state(path: &Path) -> Result<Option<RebuildState>> {
    match fs::read(path) {
        Ok(bytes) => {
            let decoded = RebuildState::decode_page(&bytes);
            if decoded.is_none() {
                log::warn!(
                    "ignoring corrupt or invalid rebuild checkpoint at {}",
                    path.display()
                );
            }
            Ok(decoded)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read rebuild state {}", path.display())),
    }
}

/// Atomically persist `<intent_dir>/<pool_id>/rebuild.state` (`0o640`), ensuring
/// its parent directory exists (`0o750`).
pub fn write_rebuild_state(path: &Path, state: &RebuildState) -> Result<()> {
    let gid = mon_group_gid();
    if let Some(parent) = path.parent() {
        ensure_dir_mode_with_group(parent, DIR_MODE, gid)
            .with_context(|| format!("create rebuild state dir {}", parent.display()))?;
    }
    let page = state.encode_page();
    atomic_write_with_group(path, &page, FILE_MODE, gid)
        .with_context(|| format!("write rebuild state {}", path.display()))
}

/// Remove `<intent_dir>/<pool_id>/rebuild.state`, ignoring `NotFound`.
pub fn remove_rebuild_state(path: &Path) -> Result<()> {
    remove_file_synced(path).with_context(|| format!("remove rebuild state {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{IntentPartUuid, MemberRole, MetaPartUuid, PayloadPartUuid, PoolGuid};
    use std::os::unix::fs::PermissionsExt;
    use tempfile::TempDir;

    fn sample_state() -> RebuildState {
        RebuildState {
            array_guid: PoolGuid::from_bytes([0x12; 16]).unwrap(),
            member_role: MemberRole::Parity,
            clean_pause: false,
            old_part_uuid: PayloadPartUuid::from_bytes([0x34; 16]).unwrap(),
            new_part_uuid: PayloadPartUuid::from_bytes([0x56; 16]).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x78; 16]).unwrap()),
            new_intent_part_uuid: Some(IntentPartUuid::from_bytes([0x9a; 16]).unwrap()),
            cursor_bytes: 42 * 4096,
            parity_epoch: 3,
        }
    }

    #[test]
    fn roundtrip_corrupt_and_remove() {
        let tmp = TempDir::new().unwrap();
        let path = rebuild_state_path(tmp.path(), "pool-abc");
        assert_eq!(
            path,
            tmp.path().join("pool-abc").join(REBUILD_STATE_FILENAME)
        );

        assert_eq!(read_rebuild_state(&path).unwrap(), None);

        let st = sample_state();
        write_rebuild_state(&path, &st).unwrap();
        assert_eq!(read_rebuild_state(&path).unwrap(), Some(st));
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE);

        // Corrupting the file makes decode return Ok(None).
        let mut bytes = fs::read(&path).unwrap();
        bytes[100] ^= 0x01;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(read_rebuild_state(&path).unwrap(), None);

        remove_rebuild_state(&path).unwrap();
        assert!(!path.exists());
        // Idempotent when already missing.
        remove_rebuild_state(&path).unwrap();
    }
}
