use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::PartUuid;

use super::AssembleError;
use crate::disk::device::{
    AccessMode, AnyExclusiveBacking, BackingOpenError, DeviceKey, lookup_kernel_partition_for_dev,
    open_exclusive_backing_any, open_inspect_backing,
};
use crate::disk::gpt::{GptTable, try_read_gpt_any_lbs};
use crate::disk::identity_bind::guid_eq;
use crate::io::uring_dev::UringDev;

pub(super) fn is_kernel_ebusy(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<BackingOpenError>())
        .any(BackingOpenError::is_kernel_ebusy)
}

pub(super) fn is_lock_contention(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<BackingOpenError>())
        .any(BackingOpenError::is_lock_contention)
}

// ---- Shared single-open backing store --------------------------------------

#[derive(Clone, Copy)]
pub(super) struct SliceCoord {
    pub(super) key: DeviceKey,
    pub(super) off: u64,
    pub(super) len: u64,
}

pub(super) struct BackingStore {
    pub(super) exclusive: BTreeMap<DeviceKey, AnyExclusiveBacking>,
    inspect: BTreeMap<DeviceKey, FileDev>,
    /// Cached UEFI GPT table parsed directly from each exclusively claimed
    /// backing fd (`None` for non-GPT backings such as kernel partition leaves
    /// or host `config.img` files).
    verified_gpts: BTreeMap<DeviceKey, Option<GptTable>>,
}

impl BackingStore {
    pub(super) fn new() -> Self {
        Self {
            exclusive: BTreeMap::new(),
            inspect: BTreeMap::new(),
            verified_gpts: BTreeMap::new(),
        }
    }

    pub(super) fn open_file_dev(
        &mut self,
        key: DeviceKey,
        path: &Path,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<(FileDev, u64)> {
        if let Some(b) = self.exclusive.get(&key) {
            if access == AccessMode::ReadWrite && b.access() == AccessMode::ReadOnly {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "device {} ({key}) was already opened exclusively read-only; cannot upgrade cached handle to read-write",
                        path.display()
                    ),
                }
                .into());
            }
            return Ok((b.clone_file_dev()?, b.len_bytes()));
        }
        if let Some(f) = self.inspect.get(&key) {
            if exclusive {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "device {} was already opened non-exclusively; cannot upgrade to exclusive handle",
                        path.display()
                    ),
                }
                .into());
            }
            return Ok((f.clone(), f.len_bytes()));
        }
        if exclusive {
            let b = match open_exclusive_backing_any(path, access) {
                Ok(b) => b,
                Err(e) => match e.downcast::<BackingOpenError>() {
                    Ok(boe) if boe.is_lock_contention() => {
                        return Err(AssembleError::LockContention(boe).into());
                    }
                    Ok(boe) => return Err(boe.into()),
                    Err(other) => return Err(other),
                },
            };
            if b.key() != key {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "device identity changed while claiming {} (expected {key}, opened {}); retry assembly",
                        path.display(),
                        b.key()
                    ),
                }
                .into());
            }
            let len = b.len_bytes();
            let fdev = b.clone_file_dev()?;
            self.exclusive.insert(key, b);
            Ok((fdev, len))
        } else {
            let b = open_inspect_backing(path)?;
            if b.key() != key {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "device identity changed while inspecting {} (expected {key}, opened {}); retry assembly",
                        path.display(),
                        b.key()
                    ),
                }
                .into());
            }
            let fdev = b.into_file_dev()?;
            let len = fdev.len_bytes();
            self.inspect.insert(key, fdev.clone());
            Ok((fdev, len))
        }
    }

    pub(super) fn slice_file_dev(
        &mut self,
        key: DeviceKey,
        path: &Path,
        off: u64,
        len: u64,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<FileDev> {
        let (base, _) = self.open_file_dev(key, path, access, exclusive)?;
        base.slice(off, len)
            .with_context(|| format!("file slice [{}..{})", off, off.saturating_add(len)))
    }

    fn verified_gpt(&mut self, key: DeviceKey) -> Option<&GptTable> {
        if !self.verified_gpts.contains_key(&key) {
            let parsed = self.exclusive.get(&key).and_then(|b| {
                try_read_gpt_any_lbs(
                    b.as_file(),
                    b.len_bytes(),
                    u64::from(b.logical_bs()),
                    b.is_block(),
                )
            });
            self.verified_gpts.insert(key, parsed);
        }
        self.verified_gpts.get(&key).and_then(Option::as_ref)
    }

    /// Re-verify a Phase 2 claimed slice directly against the held exclusive fd
    /// (preventing GPT/partition layout TOCTOU between lockless Phase 1 probe
    /// and exclusive Phase 2 claim).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_claimed_slice(
        &mut self,
        key: DeviceKey,
        path: &Path,
        expected_part_uuid: PartUuid,
        expected_off: u64,
        expected_len: u64,
        expected_type_guid: Option<&str>,
        whole_container: bool,
    ) -> Result<()> {
        let (is_part, dev_num, dev_len) = {
            let b = self.exclusive.get(&key).ok_or_else(|| {
                anyhow::anyhow!(
                    "internal error: slice {} ({key}) not held exclusively during verification",
                    path.display()
                )
            })?;
            (b.is_partition(), b.dev_num(), b.len_bytes())
        };

        if whole_container {
            if is_part {
                let id = lookup_kernel_partition_for_dev(dev_num).ok_or_else(|| {
                    AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} ({expected_part_uuid}) lost verified parent GPT entry; retry assembly",
                            path.display()
                        ),
                    }
                })?;
                if id.part_uuid != expected_part_uuid {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} PARTUUID changed after probe (expected {expected_part_uuid}, got {}); retry assembly",
                            path.display(),
                            id.part_uuid
                        ),
                    }
                    .into());
                }
                if let Some(ty) = expected_type_guid
                    && !guid_eq(&id.gpt_type_guid, ty)
                {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} GPT type changed after probe (expected {ty}, got {}); retry assembly",
                            path.display(),
                            id.gpt_type_guid
                        ),
                    }
                    .into());
                }
                if expected_off != 0 || dev_len != expected_len {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} bounds changed after probe (expected [0..+{expected_len}], got [0..+{dev_len}]); retry assembly",
                            path.display()
                        ),
                    }
                    .into());
                }
            } else if !expected_off
                .checked_add(expected_len)
                .is_some_and(|end| end <= dev_len)
            {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "claimed backing {} shrank after probe ({dev_len} B < {} B); retry assembly",
                        path.display(),
                        expected_off.saturating_add(expected_len)
                    ),
                }
                .into());
            }
            return Ok(());
        }

        let gpt = self
            .verified_gpt(key)
            .ok_or_else(|| AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} lost valid UEFI GPT after probe; retry assembly",
                    path.display()
                ),
            })?;
        let part = gpt
            .find_by_part_uuid(expected_part_uuid)
            .ok_or_else(|| AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} GPT no longer contains partition {expected_part_uuid}; retry assembly",
                    path.display()
                ),
            })?;
        let actual_off = part.start_bytes(gpt.logical_bs);
        let actual_len = part.len_bytes(gpt.logical_bs);
        if actual_off != expected_off || actual_len != expected_len {
            return Err(AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} partition {expected_part_uuid} layout shifted after probe \
                     (probed [{expected_off}..+{expected_len}], held GPT [{actual_off}..+{actual_len}]); retry assembly",
                    path.display()
                ),
            }
            .into());
        }
        if let Some(ty) = expected_type_guid {
            let actual_ty = part.type_guid_str();
            if !guid_eq(&actual_ty, ty) {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "claimed disk {} partition {expected_part_uuid} GPT type changed after probe \
                         (expected {ty}, got {actual_ty}); retry assembly",
                        path.display()
                    ),
                }
                .into());
            }
        }
        Ok(())
    }
}

pub(super) fn slice_uring(
    devs: &BTreeMap<DeviceKey, UringDev>,
    coord: SliceCoord,
) -> Result<UringDev> {
    let base = devs
        .get(&coord.key)
        .ok_or_else(|| anyhow::anyhow!("missing UringDev for key {}", coord.key))?;
    base.slice(coord.off, coord.len).map_err(|e| {
        anyhow::anyhow!(
            "uring slice [{}..{}): {e}",
            coord.off,
            coord.off.saturating_add(coord.len)
        )
    })
}
