use std::collections::BTreeSet;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use ferraid_core::meta::{Guid, MetaPartUuid};

use super::{MemberDisk, ResumeCandidate};
use crate::disk::device::{DeviceKey, collect_related_block_devs_in, device_key_for};
use crate::disk::gpt::{guid_to_gpt_bytes, is_system_or_ferraid_meta_gpt_type};
use crate::disk::probe::ProbedDisk;
use crate::io::uring_dev::UringDev;

/// True when `gpt_type_guid` is a Ferraid meta/intent type OR a firmware /
/// non-payload system partition (ESP, BIOS Boot, MSR, Linux Swap) that must
/// never be emitted as a resume spare payload candidate. Allows both data
/// partitions and `FERRAID_PARITY_TYPE_GUID` partitions.
fn is_non_payload_resume_gpt_type(gpt_type_guid: Option<&str>) -> bool {
    let Some(raw) = gpt_type_guid else {
        return false;
    };
    let Ok(parsed) = raw.parse::<Guid>() else {
        return false;
    };
    is_system_or_ferraid_meta_gpt_type(&guid_to_gpt_bytes(parsed))
}

/// Set of physical backing devices — and for Linux block devices, their full
/// sysfs parent-disk / child-partition closure — claimed by active payload,
/// metadata, or dedicated intent handles.
#[derive(Debug, Default)]
pub(super) struct ClaimedDeviceSet {
    keys: BTreeSet<DeviceKey>,
    block_devs: BTreeSet<(u32, u32)>,
    inodes: BTreeSet<(u64, u64)>,
    paths: BTreeSet<PathBuf>,
}

impl ClaimedDeviceSet {
    pub(crate) fn claim_block_dev_in(&mut self, sysfs_root: &Path, major: u32, minor: u32) {
        for (maj, min) in collect_related_block_devs_in(sysfs_root, major, minor) {
            self.block_devs.insert((maj, min));
            self.keys.insert(DeviceKey::Block(maj, min));
        }
    }

    pub(crate) fn claim_device_key_in(&mut self, sysfs_root: &Path, key: DeviceKey) {
        self.keys.insert(key);
        if let DeviceKey::Block(maj, min) = key {
            self.claim_block_dev_in(sysfs_root, maj, min);
        }
    }

    pub(crate) fn claim_inode(&mut self, ino: (u64, u64)) {
        self.inodes.insert(ino);
    }

    pub(crate) fn claim_path_in(&mut self, sysfs_root: &Path, path: &Path) {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Ok(m) = std::fs::metadata(&canon) {
            self.inodes.insert((m.dev(), m.ino()));
            if let Some((k, _, _)) = device_key_for(&m) {
                self.claim_device_key_in(sysfs_root, k);
            }
        }
        self.paths.insert(canon);
    }

    pub(crate) fn claim_probed_parents(&mut self, disks: &[ProbedDisk]) {
        for disk in disks {
            if self.keys.contains(&disk.key)
                && let Some((pmaj, pmin)) = disk.parent_dev_num
            {
                self.block_devs.insert((pmaj, pmin));
                self.keys.insert(DeviceKey::Block(pmaj, pmin));
            }
        }
    }

    pub(crate) fn is_path_claimed(&self, path: &Path) -> bool {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.paths.contains(&canon)
            || std::fs::metadata(&canon).is_ok_and(|m| {
                self.inodes.contains(&(m.dev(), m.ino()))
                    || device_key_for(&m).is_some_and(|(k, _, _)| self.keys.contains(&k))
            })
    }

    pub(crate) fn is_disk_claimed(&self, disk: &ProbedDisk) -> bool {
        self.keys.contains(&disk.key)
            || (disk.is_block && self.block_devs.contains(&disk.dev_num))
            || self.is_path_claimed(&disk.path)
    }
}

pub(super) fn collect_resume_candidates_with_claimed(
    claimed: &ClaimedDeviceSet,
    disks: &[ProbedDisk],
) -> Vec<ResumeCandidate> {
    let mut out: Vec<ResumeCandidate> = Vec::new();
    for disk in disks {
        if claimed.is_disk_claimed(disk) {
            continue;
        }
        let disk_meta_uuid = (disk.config_slices.len() == 1)
            .then(|| disk.config_slices[0].part_uuid)
            .flatten();
        for slice in &disk.slices {
            if is_non_payload_resume_gpt_type(slice.gpt_type_guid.as_deref())
                || claimed.is_path_claimed(&slice.path)
            {
                continue;
            }
            if let Some(pu) = slice.part_uuid {
                let already = out
                    .iter()
                    .any(|c| c.spare_path == slice.path && c.part_uuid == Some(pu));
                if !already {
                    out.push(ResumeCandidate {
                        spare_path: slice.path.clone(),
                        part_uuid: Some(pu),
                        meta_part_uuid: disk_meta_uuid.map(MetaPartUuid::as_guid),
                    });
                }
            }
        }
    }
    out
}

pub(super) fn collect_resume_candidates(
    claimed_keys: &[DeviceKey],
    data: &[MemberDisk<UringDev>],
    parity: &[MemberDisk<UringDev>],
    disks: &[ProbedDisk],
) -> Vec<ResumeCandidate> {
    let sysfs_root = Path::new("/sys");
    let mut claimed = ClaimedDeviceSet::default();
    for &key in claimed_keys {
        claimed.claim_device_key_in(sysfs_root, key);
    }
    for md in data.iter().chain(parity.iter()) {
        if let Some(ref dev) = md.dev
            && let Some(ino) = dev.dev_inode()
        {
            claimed.claim_inode(ino);
        }
        if md.dev.is_none() {
            continue;
        }
        for p in std::iter::once(&md.path).chain(md.meta_path.iter()) {
            claimed.claim_path_in(sysfs_root, p);
        }
    }
    claimed.claim_probed_parents(disks);
    collect_resume_candidates_with_claimed(&claimed, disks)
}
