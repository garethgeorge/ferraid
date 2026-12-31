//! Pure-Rust UEFI GPT reader, writer, validator, and Ferraid layout planners.
//!
//! Zero external crates:
//! - Table-driven IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`)
//! - Protective MBR (LBA 0) + Primary GPT (LBA 1..) + Backup GPT (last LBAs)
//! - 1 MiB-aligned GPT planning ([`plan_member_gpt`]: payload partition +
//!   optional 1 MiB tail config replica partition)
//! - Safe `BLKRRPART` partition-table reread helper (no-op on regular files)

mod codec;
mod plan;
#[cfg(test)]
mod tests;

use anyhow::Result;
use ferraid_core::meta::{Guid, IntentPartUuid, MetaPartUuid, PartUuid, PayloadPartUuid};

#[cfg(any(test, feature = "test-utils"))]
pub use codec::read_gpt_at;
#[cfg(test)]
pub use codec::usable_lba_bounds;
pub use codec::{
    GptProbe, ReadAt, crc32_ieee, probe_gpt, probe_gpt_from, read_gpt, read_gpt_any_lbs,
    read_gpt_at_from, read_gpt_from, reread_partition_table, try_read_gpt_any_lbs,
    write_gpt_layout, write_gpt_to_slice,
};
pub use plan::{
    DEFAULT_INTENT_PARTITION_BYTES, DEFAULT_META_PARTITION_BYTES, MemberGptBounds,
    NotAdoptableError, PlannedFreshGpt, plan_member_gpt, plan_member_gpt_bounds,
};

/// Standard UEFI GPT signature (`"EFI PART"`).
pub(crate) const GPT_SIGNATURE: [u8; 8] = *b"EFI PART";

/// UEFI GPT revision 1.0 (`0x0001_0000`).
pub(crate) const GPT_REVISION_1_0: u32 = 0x0001_0000;

/// Standard UEFI GPT header size in bytes.
pub(crate) const GPT_HEADER_SIZE: u32 = 92;

/// Standard UEFI GPT partition entry size in bytes.
pub(crate) const GPT_ENTRY_SIZE: u32 = 128;

/// Standard UEFI GPT partition entry count (`128 * 128 = 16 KiB`).
pub(crate) const GPT_ENTRY_COUNT: u32 = 128;

/// Standard 1 MiB partition alignment boundary.
pub(crate) const GPT_ALIGN_1MIB: u64 = 1 << 20;

/// Maximum partition-entry array size accepted by [`read_gpt`] (4 MiB safety cap).
pub(super) const MAX_ENTRY_ARRAY_BYTES: u64 = 4 << 20;

/// Linux filesystem data GPT partition type GUID (`0FC63DAF-8483-4772-8E79-3D69D8477DE4`).
#[cfg(any(test, feature = "test-utils"))]
pub const LINUX_FILESYSTEM_TYPE_GUID: &str = "0FC63DAF-8483-4772-8E79-3D69D8477DE4";

/// Mixed-endian on-disk UEFI GPT bytes for `LINUX_FILESYSTEM_TYPE_GUID`.
pub const LINUX_FILESYSTEM_TYPE_GUID_BYTES: [u8; 16] = [
    0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
];

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for parity Partition 1
/// (positional parity payload).
pub const FERRAID_PARITY_TYPE_GUID: &str = "66657272-6169-4470-8000-706172697479";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for dedicated member
/// Partition 2 (ConfigPage A/B).
pub const FERRAID_META_TYPE_GUID: &str = "66657272-6169-446D-8000-6D6574610001";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for a dedicated parity
/// write-intent partition.
pub const FERRAID_INTENT_TYPE_GUID: &str = "66657272-6169-4469-8000-696e74656e74";

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_PARITY_TYPE_GUID`].
pub const FERRAID_PARITY_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x70, 0x44, 0x80, 0x00, 0x70, 0x61, 0x72, 0x69, 0x74, 0x79,
];

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_META_TYPE_GUID`].
pub const FERRAID_META_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x6D, 0x44, 0x80, 0x00, 0x6D, 0x65, 0x74, 0x61, 0x00, 0x01,
];

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_INTENT_TYPE_GUID`].
pub const FERRAID_INTENT_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x69, 0x44, 0x80, 0x00, 0x69, 0x6e, 0x74, 0x65, 0x6e, 0x74,
];

/// EFI System Partition (ESP) GPT type GUID (`C12A7328-F81F-11D2-BA4B-00A0C93EC93B`).
#[cfg(test)]
pub(crate) const EFI_SYSTEM_TYPE_GUID: &str = "C12A7328-F81F-11D2-BA4B-00A0C93EC93B";

/// Mixed-endian on-disk UEFI GPT bytes for EFI System Partition (`C12A7328-F81F-11D2-BA4B-00A0C93EC93B`).
pub(crate) const EFI_SYSTEM_TYPE_GUID_BYTES: [u8; 16] = [
    0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
];

/// BIOS Boot Partition GPT type GUID (`21686148-6449-6E6F-744E-656564454649`).
#[cfg(test)]
pub(crate) const BIOS_BOOT_TYPE_GUID: &str = "21686148-6449-6E6F-744E-656564454649";

/// Mixed-endian on-disk UEFI GPT bytes for BIOS Boot Partition (`21686148-6449-6E6F-744E-656564454649`).
pub(crate) const BIOS_BOOT_TYPE_GUID_BYTES: [u8; 16] = [
    0x48, 0x61, 0x68, 0x21, 0x49, 0x64, 0x6F, 0x6E, 0x74, 0x4E, 0x65, 0x65, 0x64, 0x45, 0x46, 0x49,
];

/// Microsoft Reserved Partition (MSR) GPT type GUID (`E3C9E316-0B5C-4DB8-817D-F92DF00215AE`).
#[cfg(test)]
pub(crate) const MICROSOFT_RESERVED_TYPE_GUID: &str = "E3C9E316-0B5C-4DB8-817D-F92DF00215AE";

/// Mixed-endian on-disk UEFI GPT bytes for Microsoft Reserved Partition (`E3C9E316-0B5C-4DB8-817D-F92DF00215AE`).
pub(crate) const MICROSOFT_RESERVED_TYPE_GUID_BYTES: [u8; 16] = [
    0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02, 0x15, 0xAE,
];

/// Linux Swap Partition GPT type GUID (`0657FD6D-A4AB-43C4-84E5-0933C84B4F4F`).
#[cfg(test)]
pub(crate) const LINUX_SWAP_TYPE_GUID: &str = "0657FD6D-A4AB-43C4-84E5-0933C84B4F4F";

/// Mixed-endian on-disk UEFI GPT bytes for Linux Swap Partition (`0657FD6D-A4AB-43C4-84E5-0933C84B4F4F`).
pub(crate) const LINUX_SWAP_TYPE_GUID_BYTES: [u8; 16] = [
    0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F, 0x4F,
];

/// True when `type_guid` is a Ferraid metadata/intent type or a
/// firmware/non-data system partition type (ESP, BIOS Boot, MSR, Linux Swap).
pub(crate) fn is_system_or_ferraid_meta_gpt_type(type_guid: &[u8; 16]) -> bool {
    *type_guid == FERRAID_META_TYPE_GUID_BYTES
        || *type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
        || *type_guid == EFI_SYSTEM_TYPE_GUID_BYTES
        || *type_guid == BIOS_BOOT_TYPE_GUID_BYTES
        || *type_guid == MICROSOFT_RESERVED_TYPE_GUID_BYTES
        || *type_guid == LINUX_SWAP_TYPE_GUID_BYTES
}

/// True when `type_guid` is a Ferraid internal type (parity/meta/intent) or a
/// firmware/non-data system partition type (ESP, BIOS Boot, MSR, Linux Swap)
/// that must never be auto-selected as an adoptable data payload.
pub(crate) fn is_non_adoptable_gpt_type(type_guid: &[u8; 16]) -> bool {
    *type_guid == FERRAID_PARITY_TYPE_GUID_BYTES || is_system_or_ferraid_meta_gpt_type(type_guid)
}

/// Parse a canonical hyphenated GUID (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`)
/// into its 16-byte UEFI GPT mixed-endian representation (first three groups
/// little-endian, last two big-endian).
#[cfg(test)]
pub(super) fn parse_gpt_guid(s: &str) -> Option<[u8; 16]> {
    Guid::parse(s).ok().map(guid_to_gpt_bytes)
}

/// Format a 16-byte UEFI GPT mixed-endian GUID into canonical lowercase
/// hyphenated form (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
pub(crate) fn format_gpt_guid(bytes: &[u8; 16]) -> String {
    gpt_bytes_to_guid(bytes).to_string()
}

/// Convert a 16-byte UEFI GPT mixed-endian GUID to a [`Guid`] (canonical big-endian).
pub(crate) fn gpt_bytes_to_guid(bytes: &[u8; 16]) -> Guid {
    let mut g = *bytes;
    g[0..4].reverse();
    g[4..6].reverse();
    g[6..8].reverse();
    Guid(g)
}

/// Convert a canonical big-endian [`Guid`] to its 16-byte UEFI GPT mixed-endian
/// representation (symmetric byte-swap with [`gpt_bytes_to_guid`]).
pub(crate) fn guid_to_gpt_bytes(guid: Guid) -> [u8; 16] {
    gpt_bytes_to_guid(&guid.0).0
}

/// Generate a fresh RFC 4122 v4 / variant 1 GUID in UEFI GPT mixed-endian byte
/// order using `getrandom(2)`.
pub fn generate_gpt_uuid() -> Result<[u8; 16]> {
    let mut raw = [0u8; 16];
    crate::disk::device::fill_random_bytes(&mut raw)?;
    // In GPT mixed-endian layout, group 3 (bytes 6..8) is little-endian so the
    // high version byte sits at index 7; group 4 (bytes 8..10) is big-endian so
    // the variant byte sits at index 8.
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    Ok(raw)
}

// ---- Public GPT types ----------------------------------------------------

/// One GPT partition entry parsed from or passed to a UEFI GPT table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptPartition {
    /// 1-based GPT partition slot index (`1..=128` for standard tables).
    pub part_num: u32,
    /// PartitionTypeGUID in UEFI mixed-endian byte order.
    pub type_guid: [u8; 16],
    /// UniquePartitionGUID in UEFI mixed-endian byte order.
    pub part_uuid: [u8; 16],
    /// Starting LBA (inclusive).
    pub first_lba: u64,
    /// Ending LBA (inclusive, per UEFI spec).
    pub last_lba: u64,
    /// UEFI partition attribute bitmask (preserved verbatim on table updates).
    pub attributes: u64,
    /// Partition name (UTF-16LE encoded, up to 36 UTF-16 code units).
    pub name: String,
}

impl GptPartition {
    /// Number of logical blocks spanned by this partition.
    pub(crate) fn len_lbas(&self) -> u64 {
        self.last_lba - self.first_lba + 1
    }

    /// Byte offset of partition start for a disk with `logical_bs` bytes/sector.
    pub fn start_bytes(&self, logical_bs: u64) -> u64 {
        self.first_lba * logical_bs
    }

    /// Exact byte length of this partition for a disk with `logical_bs` bytes/sector.
    pub fn len_bytes(&self, logical_bs: u64) -> u64 {
        self.len_lbas() * logical_bs
    }

    /// Checked `(start_bytes, len_bytes)` for a disk of `dev_len` bytes with
    /// `logical_bs` bytes/sector, returning `None` on arithmetic overflow,
    /// inverted LBA bounds, or if `start + len > dev_len`.
    pub fn bounded_byte_range(&self, logical_bs: u64, dev_len: u64) -> Option<(u64, u64)> {
        let lbas = self.last_lba.checked_sub(self.first_lba)?.checked_add(1)?;
        let start = self.first_lba.checked_mul(logical_bs)?;
        let len = lbas.checked_mul(logical_bs)?;
        (start.checked_add(len)? <= dev_len).then_some((start, len))
    }

    /// Canonical lowercase hyphenated PartitionTypeGUID string.
    pub fn type_guid_str(&self) -> String {
        format_gpt_guid(&self.type_guid)
    }

    /// Canonical lowercase hyphenated UniquePartitionGUID string.
    pub fn part_uuid_str(&self) -> String {
        format_gpt_guid(&self.part_uuid)
    }

    /// UniquePartitionGUID converted to canonical [`Guid`].
    pub fn part_uuid_guid(&self) -> Guid {
        gpt_bytes_to_guid(&self.part_uuid)
    }

    /// UniquePartitionGUID converted to a validated non-zero [`PartUuid`].
    pub fn part_uuid_typed(&self) -> Option<PartUuid> {
        PartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`PayloadPartUuid`] when this partition is not a
    /// `FERRAID_META_TYPE_GUID` or `FERRAID_INTENT_TYPE_GUID` partition and is non-zero.
    pub fn payload_part_uuid(&self) -> Option<PayloadPartUuid> {
        if self.type_guid == FERRAID_META_TYPE_GUID_BYTES
            || self.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
        {
            return None;
        }
        PayloadPartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`MetaPartUuid`] only when `type_guid` matches
    /// [`FERRAID_META_TYPE_GUID_BYTES`] and is non-zero.
    pub fn meta_part_uuid(&self) -> Option<MetaPartUuid> {
        if self.type_guid != FERRAID_META_TYPE_GUID_BYTES {
            return None;
        }
        MetaPartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`IntentPartUuid`] only when `type_guid` matches
    /// [`FERRAID_INTENT_TYPE_GUID_BYTES`] and is non-zero.
    pub fn intent_part_uuid(&self) -> Option<IntentPartUuid> {
        if self.type_guid != FERRAID_INTENT_TYPE_GUID_BYTES {
            return None;
        }
        IntentPartUuid::try_new(self.part_uuid_guid())
    }
}

/// Validated UEFI GPT table read from or written to a disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptTable {
    /// Logical sector size in bytes (`512` or `4096`).
    pub logical_bs: u64,
    /// DiskGUID in UEFI mixed-endian byte order.
    pub disk_guid: [u8; 16],
    /// First usable LBA for partitions (`34` on 512 B, `6` on 4Kn for 128 entries).
    pub first_usable_lba: u64,
    /// Last usable LBA for partitions (inclusive).
    pub last_usable_lba: u64,
    /// Non-empty partitions ordered by `part_num`.
    pub partitions: Vec<GptPartition>,
}

impl GptTable {
    /// Canonical lowercase hyphenated DiskGUID string.
    pub fn disk_guid_str(&self) -> String {
        format_gpt_guid(&self.disk_guid)
    }

    /// Look up a partition by its 1-based kernel slot index.
    ///
    /// Restricted to `pub(crate)` and intended ONLY for
    /// [`crate::disk::device::verify_kernel_partition_in_gpt`], which
    /// cross-checks the kernel's sysfs `start`/`size` (512-byte sectors)
    /// against the GPT partition bounds.
    pub(crate) fn partition_for_kernel_slot(&self, part_num: u32) -> Option<&GptPartition> {
        self.partitions.iter().find(|p| p.part_num == part_num)
    }

    /// Look up a partition by its canonical [`PartUuid`] or [`Guid`].
    /// Returns `None` for the all-zero [`Guid`].
    pub fn find_by_part_uuid(&self, uuid: impl Into<Guid>) -> Option<&GptPartition> {
        let guid = uuid.into();
        if guid.is_zero() {
            return None;
        }
        self.partitions.iter().find(|p| p.part_uuid_guid() == guid)
    }

    /// Return all partitions carrying the given mixed-endian type GUID.
    pub fn find_by_type(&self, type_guid: &[u8; 16]) -> Vec<&GptPartition> {
        self.partitions
            .iter()
            .filter(|p| p.type_guid == *type_guid)
            .collect()
    }

    /// Return the unique partition carrying the given mixed-endian type GUID,
    /// or `None` if zero or multiple partitions match.
    pub fn find_unique_by_type(&self, type_guid: &[u8; 16]) -> Option<&GptPartition> {
        let mut matches = self.partitions.iter().filter(|p| p.type_guid == *type_guid);
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(first)
    }
}
