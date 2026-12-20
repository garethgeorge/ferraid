//! Host POSIX persistence for off-array `<intent_dir>/<pool_id>/rebuild.state`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_core::meta::{Guid, MemberMeta};
use ferraid_core::rebuild_state::RebuildState;

use crate::disk::fs_atomic::{
    atomic_write_with_group, ensure_dir_mode_with_group, mon_group_gid, remove_file_synced,
};

pub const REBUILD_STATE_FILENAME: &str = "rebuild.state";
const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Return the canonical partition UUID for a config member when
/// recording/matching `rebuild.state`.
pub fn member_part_uuid(m: &MemberMeta) -> Guid {
    m.part_uuid.as_guid()
}

/// Check whether `m` matches a partition UUID stored in `rebuild.state`.
pub fn member_matches_part_uuid(m: &MemberMeta, uuid: Guid) -> bool {
    m.part_uuid.as_guid() == uuid
}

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
    use ferraid_core::meta::MemberRole;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::TempDir;

    fn sample_state() -> RebuildState {
        RebuildState {
            array_guid: Guid([0x12; 16]),
            member_role: MemberRole::Parity,
            clean_pause: false,
            old_part_uuid: Guid([0x34; 16]),
            new_part_uuid: Guid([0x56; 16]),
            new_meta_part_uuid: Guid([0x78; 16]),
            new_intent_part_uuid: Guid([0x9a; 16]),
            cursor_granule: 42,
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
