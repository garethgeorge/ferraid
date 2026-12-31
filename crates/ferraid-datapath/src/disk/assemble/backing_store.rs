use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{MetaPartUuid, PartUuid};

use super::AssembleError;
use crate::disk::device::{
    AccessMode, AnyExclusiveBacking, BackingOpenError, BackingRef, DeviceKey,
    KernelPartVerifyError, open_exclusive_backing_any, open_inspect_backing, stat_device_key,
    verified_kernel_partition,
};
use crate::disk::fs_atomic::{CreatedPathsGuard, EnsureFileResult};
use crate::disk::gpt::{FERRAID_META_TYPE_GUID, GptTable, try_read_gpt_any_lbs};
use crate::disk::host_config::create_or_ensure_config_img;
use crate::disk::identity_bind::guid_eq;
use crate::disk::member_format::ensure_external_intent_file;
use crate::disk::probe::ProbedConfigSlice;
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

pub(super) fn is_device_drift(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<AssembleError>())
        .any(|e| matches!(e, AssembleError::DeviceDrift { .. }))
}

fn identity_drift(
    path: &Path,
    action: &str,
    expected: DeviceKey,
    actual: DeviceKey,
) -> anyhow::Error {
    AssembleError::DeviceDrift {
        path: path.to_path_buf(),
        detail: format!(
            "device identity changed while {action} {} (expected {expected}, opened {actual}); retry assembly",
            path.display()
        ),
    }
    .into()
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
            let b = open_exclusive_backing_any(path, access).map_err(|e| match e
                .downcast::<BackingOpenError>()
            {
                Ok(boe) if boe.is_lock_contention() => AssembleError::LockContention(boe).into(),
                Ok(boe) => boe.into(),
                Err(other) => other,
            })?;
            if b.key() != key {
                return Err(identity_drift(path, "claiming", key, b.key()));
            }
            let len = b.len_bytes();
            let fdev = b.clone_file_dev()?;
            self.exclusive.insert(key, b);
            Ok((fdev, len))
        } else {
            let b = open_inspect_backing(path)?;
            if b.key() != key {
                return Err(identity_drift(path, "inspecting", key, b.key()));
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
        slice_dev(&base, off, len)
    }

    pub(super) fn slice_exclusive(&self, c: SliceCoord) -> Result<FileDev> {
        let base = self
            .exclusive
            .get(&c.key)
            .ok_or_else(|| anyhow::anyhow!("missing exclusive FileDev for key {}", c.key))?
            .clone_file_dev()?;
        slice_dev(&base, c.off, c.len)
    }

    /// Canonicalize, stat, and open a host config or intent file through the
    /// backing store, returning `(FileDev, SliceCoord)`.
    pub(super) fn open_host_config(
        &mut self,
        path: &Path,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<(FileDev, SliceCoord)> {
        let canon = std::fs::canonicalize(path)
            .with_context(|| format!("canonicalize host file {}", path.display()))?;
        let key = stat_device_key(&canon)?;
        let (hdev, len) = self.open_file_dev(key, &canon, access, exclusive)?;
        Ok((hdev, SliceCoord { key, off: 0, len }))
    }

    fn verified_gpt(&mut self, key: DeviceKey) -> Option<&GptTable> {
        let exclusive = &self.exclusive;
        self.verified_gpts
            .entry(key)
            .or_insert_with(|| {
                exclusive.get(&key).and_then(|b| {
                    try_read_gpt_any_lbs(
                        b.as_file(),
                        b.len_bytes(),
                        u64::from(b.logical_bs()),
                        b.is_block(),
                    )
                })
            })
            .as_ref()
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

        let drift = |detail: String| -> anyhow::Error {
            AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!("{detail}; retry assembly"),
            }
            .into()
        };

        if whole_container {
            if is_part {
                verified_kernel_partition(dev_num, expected_type_guid, Some(expected_part_uuid))
                    .map_err(|err| {
                        let reason = match err {
                            KernelPartVerifyError::MissingParentGpt => {
                                format!("({expected_part_uuid}) lost verified parent GPT entry")
                            }
                            KernelPartVerifyError::PartUuidMismatch { expected, got } => format!(
                                "PARTUUID changed after probe (expected {expected}, got {got})"
                            ),
                            KernelPartVerifyError::TypeMismatch { expected, got } => format!(
                                "GPT type changed after probe (expected {expected}, got {got})"
                            ),
                        };
                        drift(format!(
                            "claimed kernel partition {} {reason}",
                            path.display()
                        ))
                    })?;
                if expected_off != 0 || dev_len != expected_len {
                    return Err(drift(format!(
                        "claimed kernel partition {} bounds changed after probe (expected [0..+{expected_len}], got [0..+{dev_len}])",
                        path.display()
                    )));
                }
            } else if !expected_off
                .checked_add(expected_len)
                .is_some_and(|end| end <= dev_len)
            {
                return Err(drift(format!(
                    "claimed backing {} shrank after probe ({dev_len} B < {} B)",
                    path.display(),
                    expected_off.saturating_add(expected_len)
                )));
            }
            return Ok(());
        }

        let gpt = self.verified_gpt(key).ok_or_else(|| {
            drift(format!(
                "claimed disk {} lost valid UEFI GPT after probe",
                path.display()
            ))
        })?;
        let part = gpt.find_by_part_uuid(expected_part_uuid).ok_or_else(|| {
            drift(format!(
                "claimed disk {} GPT no longer contains partition {expected_part_uuid}",
                path.display()
            ))
        })?;
        let actual_off = part.start_bytes(gpt.logical_bs);
        let actual_len = part.len_bytes(gpt.logical_bs);
        if actual_off != expected_off || actual_len != expected_len {
            return Err(drift(format!(
                "claimed disk {} partition {expected_part_uuid} layout shifted after probe \
                 (probed [{expected_off}..+{expected_len}], held GPT [{actual_off}..+{actual_len}])",
                path.display()
            )));
        }
        if let Some(ty) = expected_type_guid {
            let actual_ty = part.type_guid_str();
            if !guid_eq(&actual_ty, ty) {
                return Err(drift(format!(
                    "claimed disk {} partition {expected_part_uuid} GPT type changed after probe \
                     (expected {ty}, got {actual_ty})",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

fn slice_dev(base: &FileDev, off: u64, len: u64) -> Result<FileDev> {
    base.slice(off, len)
        .with_context(|| format!("file slice [{}..{})", off, off.saturating_add(len)))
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

// ---- Imperative RAII ClaimSession<L> ---------------------------------------

/// Imperative RAII claim and host-staging session enforcing drop order in the
/// type system: `store` (closes fds) -> `host_staging` (unlinks newly staged
/// host files unless disarmed) -> `pool_lock` (releases `pool.lock` last).
pub struct ClaimSession<L> {
    pub(super) store: BackingStore,
    host_staging: CreatedPathsGuard,
    pool_lock: L,
}

impl<L> ClaimSession<L> {
    /// Start a claim session owning `pool_lock`.
    pub fn new(pool_lock: L) -> Self {
        Self {
            store: BackingStore::new(),
            host_staging: CreatedPathsGuard::new(),
            pool_lock,
        }
    }

    /// Exclusively claim and TOCTOU-verify a probed GPT Partition 2 config
    /// slice (`FERRAID_META_TYPE_GUID`, `meta_uuid`, and slice bounds).
    pub fn claim_config_slice(
        &mut self,
        rep: &ProbedConfigSlice,
        meta_uuid: MetaPartUuid,
        access: AccessMode,
    ) -> Result<FileDev> {
        let slice = self.store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            access,
            true,
        )?;
        self.store.verify_claimed_slice(
            rep.key,
            &rep.path,
            meta_uuid.into(),
            rep.slice_off,
            rep.slice_len,
            Some(FERRAID_META_TYPE_GUID),
            rep.is_whole_container(),
        )?;
        Ok(slice)
    }

    /// Borrow an already-claimed exclusive backing handle by [`DeviceKey`].
    pub fn claimed_backing(&self, key: DeviceKey) -> Option<BackingRef<'_>> {
        self.store
            .exclusive
            .get(&key)
            .map(AnyExclusiveBacking::as_backing_ref)
    }

    fn stage_host_file(
        &mut self,
        path: &Path,
        res: EnsureFileResult,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<(FileDev, SliceCoord)> {
        let mut entry = CreatedPathsGuard::new();
        entry.record(path, res);
        let opened = self.store.open_host_config(path, access, exclusive)?;
        self.host_staging.absorb(entry);
        Ok(opened)
    }

    pub(super) fn stage_host_config_coord(
        &mut self,
        cfg_path: &Path,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<(FileDev, SliceCoord)> {
        let res = create_or_ensure_config_img(cfg_path)
            .with_context(|| format!("stage host config {}", cfg_path.display()))?;
        self.stage_host_file(cfg_path, res, access, exclusive)
    }

    /// Create/ensure host `config.img` (armed for rollback) and open RW.
    pub fn stage_host_config(&mut self, cfg_path: &Path) -> Result<FileDev> {
        self.stage_host_config_coord(cfg_path, AccessMode::ReadWrite, true)
            .map(|(dev, _)| dev)
    }

    /// Create/ensure a host parity intent file (`>= min_len` B, armed for rollback) and open RW.
    pub fn stage_host_intent(&mut self, ipath: &Path, min_len: u64) -> Result<FileDev> {
        let res = ensure_external_intent_file(ipath, min_len)?;
        self.stage_host_file(ipath, res, AccessMode::ReadWrite, true)
            .with_context(|| format!("lock host intent file {}", ipath.display()))
            .map(|(dev, _)| dev)
    }

    /// Disarm host-file rollback after durable commits succeed.
    pub fn disarm_host_staging(&mut self) {
        self.host_staging.disarm();
    }

    /// Disarm rollback and return `(exclusive_locks, pool_lock)`.
    pub fn commit_into_parts(mut self) -> (BTreeMap<DeviceKey, AnyExclusiveBacking>, L) {
        self.host_staging.disarm();
        (self.store.exclusive, self.pool_lock)
    }
}
