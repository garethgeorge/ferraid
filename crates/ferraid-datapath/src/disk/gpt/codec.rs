use std::collections::BTreeSet;
use std::fs::File;
use std::os::unix::fs::{FileExt, FileTypeExt};
use std::os::unix::io::AsRawFd;

use anyhow::{Context, Result, ensure};
use ferraid_core::blockdev::AlignedBuf;

use super::{
    GPT_ENTRY_COUNT, GPT_ENTRY_SIZE, GPT_HEADER_SIZE, GPT_REVISION_1_0, GPT_SIGNATURE,
    GptPartition, GptTable, MAX_ENTRY_ARRAY_BYTES,
};

/// Linux `BLKRRPART` ioctl (`_IO(0x12, 95)`): instruct kernel to re-read partition table.
const BLKRRPART: libc::Ioctl = 0x125f;

// ---- IEEE 802.3 CRC32 (table-driven, zero external deps) -----------------

const CRC32_POLY: u32 = 0xEDB8_8320;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = CRC32_POLY ^ (c >> 1);
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Compute the IEEE 802.3 (Ethernet / UEFI GPT) CRC32 of `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

// ---- Geometry helpers ----------------------------------------------------

pub(super) fn validate_logical_bs(logical_bs: u64) -> Result<()> {
    ensure!(
        (512..=4096).contains(&logical_bs) && logical_bs.is_power_of_two(),
        "unsupported logical block size {logical_bs} (expected 512 or 4096)"
    );
    Ok(())
}

/// Compute `(total_lbas, array_lbas, first_usable_lba, last_usable_lba)` for a
/// standard 128-entry UEFI GPT disk.
pub(super) fn standard_gpt_bounds(dev_len: u64, logical_bs: u64) -> Result<(u64, u64, u64, u64)> {
    validate_logical_bs(logical_bs)?;
    let total_lbas = dev_len / logical_bs;
    let array_bytes = u64::from(GPT_ENTRY_COUNT) * u64::from(GPT_ENTRY_SIZE);
    let array_lbas = array_bytes.div_ceil(logical_bs);
    // Primary: LBA 0 (PMBR) + LBA 1 (header) + array_lbas.
    // Backup:  array_lbas + 1 (header) at the tail.
    let first_usable_lba = 2 + array_lbas;
    let min_lbas = first_usable_lba + array_lbas + 2; // at least 1 usable LBA
    ensure!(
        total_lbas >= min_lbas,
        "device too small for GPT ({dev_len} bytes / {total_lbas} LBAs @ {logical_bs} B)"
    );
    let last_usable_lba = total_lbas - 2 - array_lbas;
    Ok((total_lbas, array_lbas, first_usable_lba, last_usable_lba))
}

/// Compute `(first_usable_lba, last_usable_lba)` for a standard 128-entry GPT.
#[cfg(test)]
pub fn usable_lba_bounds(dev_len: u64, logical_bs: u64) -> Result<(u64, u64)> {
    let (_, _, first, last) = standard_gpt_bounds(dev_len, logical_bs)?;
    Ok((first, last))
}

// ---- UTF-16LE partition name codec ---------------------------------------

fn encode_gpt_name(name: &str) -> [u8; 72] {
    let mut out = [0u8; 72];
    let mut units = 0usize;
    let mut tmp = [0u16; 2];
    for ch in name.chars() {
        let enc = ch.encode_utf16(&mut tmp);
        if units + enc.len() > 36 {
            break;
        }
        for &u in enc.iter() {
            let off = units * 2;
            out[off..off + 2].copy_from_slice(&u.to_le_bytes());
            units += 1;
        }
    }
    out
}

fn decode_gpt_name(raw: &[u8; 72]) -> String {
    let mut units = Vec::with_capacity(36);
    for &chunk in raw.as_chunks::<2>().0 {
        let u = u16::from_le_bytes(chunk);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

// ---- Binary header / PMBR / entry codecs ---------------------------------

fn build_protective_mbr(total_lbas: u64, logical_bs: u64) -> Vec<u8> {
    let mut sector = vec![0u8; logical_bs as usize];
    // Partition entry 0 at offset 446..462: type 0xEE spanning LBA 1..end.
    sector[446] = 0x00; // non-bootable
    sector[447] = 0x00; // starting head
    sector[448] = 0x02; // starting sector = 2 (CHS 0/0/2 = LBA 1)
    sector[449] = 0x00; // starting cylinder
    sector[450] = 0xEE; // GPT Protective MBR OS type
    sector[451] = 0xFF; // ending head
    sector[452] = 0xFF; // ending sector/cyl
    sector[453] = 0xFF; // ending cylinder
    sector[454..458].copy_from_slice(&1u32.to_le_bytes());
    let size_lbas = total_lbas.saturating_sub(1).min(u64::from(u32::MAX)) as u32;
    sector[458..462].copy_from_slice(&size_lbas.to_le_bytes());
    sector[510] = 0x55;
    sector[511] = 0xAA;
    sector
}

#[allow(clippy::too_many_arguments)]
fn build_gpt_header(
    logical_bs: u64,
    my_lba: u64,
    alternate_lba: u64,
    first_usable_lba: u64,
    last_usable_lba: u64,
    disk_guid: [u8; 16],
    partition_entry_lba: u64,
    entries_crc32: u32,
) -> Vec<u8> {
    let mut sector = vec![0u8; logical_bs as usize];
    sector[0..8].copy_from_slice(&GPT_SIGNATURE);
    sector[8..12].copy_from_slice(&GPT_REVISION_1_0.to_le_bytes());
    sector[12..16].copy_from_slice(&GPT_HEADER_SIZE.to_le_bytes());
    // bytes 16..20 = HeaderCRC32 (zeroed while computing CRC)
    // bytes 20..24 = Reserved (zero)
    sector[24..32].copy_from_slice(&my_lba.to_le_bytes());
    sector[32..40].copy_from_slice(&alternate_lba.to_le_bytes());
    sector[40..48].copy_from_slice(&first_usable_lba.to_le_bytes());
    sector[48..56].copy_from_slice(&last_usable_lba.to_le_bytes());
    sector[56..72].copy_from_slice(&disk_guid);
    sector[72..80].copy_from_slice(&partition_entry_lba.to_le_bytes());
    sector[80..84].copy_from_slice(&GPT_ENTRY_COUNT.to_le_bytes());
    sector[84..88].copy_from_slice(&GPT_ENTRY_SIZE.to_le_bytes());
    sector[88..92].copy_from_slice(&entries_crc32.to_le_bytes());

    let hdr_crc = crc32_ieee(&sector[..GPT_HEADER_SIZE as usize]);
    sector[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
    sector
}

pub(super) fn encode_partition_entry(part: &GptPartition, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), GPT_ENTRY_SIZE as usize);
    dst.fill(0);
    dst[0..16].copy_from_slice(&part.type_guid);
    dst[16..32].copy_from_slice(&part.part_uuid);
    dst[32..40].copy_from_slice(&part.first_lba.to_le_bytes());
    dst[40..48].copy_from_slice(&part.last_lba.to_le_bytes());
    dst[48..56].copy_from_slice(&part.attributes.to_le_bytes());
    dst[56..128].copy_from_slice(&encode_gpt_name(&part.name));
}

// ---- Reader / Validator --------------------------------------------------

/// Positioned exact-read abstraction for zero-syscall in-memory GPT parsing
/// (e.g. libFuzzer `fuzz_gpt` over `&[u8]`) alongside real [`std::fs::File`]
/// handles (`F7`).
pub trait ReadAt {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
}

impl ReadAt for File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        FileExt::read_exact_at(self, buf, offset)
    }
}

impl ReadAt for [u8] {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        let start = usize::try_from(offset).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "GPT read offset overflows usize",
            )
        })?;
        let end = start.checked_add(buf.len()).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "GPT read range overflows usize",
            )
        })?;
        if end > self.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of GPT slice",
            ));
        }
        buf.copy_from_slice(&self[start..end]);
        Ok(())
    }
}

impl ReadAt for &[u8] {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        <[u8] as ReadAt>::read_exact_at(*self, buf, offset)
    }
}

impl ReadAt for Vec<u8> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        <[u8] as ReadAt>::read_exact_at(self.as_slice(), buf, offset)
    }
}

/// Single-pass GPT header presence and parsed table probe result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptProbe {
    /// True if `"EFI PART"` signature is present at Primary LBA 1.
    pub primary_sig: bool,
    /// True if `"EFI PART"` signature is present at Backup last LBA (`!= 1`).
    pub backup_sig: bool,
    /// Validated primary (or fallback backup) GPT table, if any.
    pub table: Option<GptTable>,
}

fn read_gpt_header_sector<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<AlignedBuf>> {
    let total_lbas = dev_len / logical_bs;
    if header_lba >= total_lbas {
        return Ok(None);
    }
    let Some(hdr_off) = header_lba.checked_mul(logical_bs) else {
        return Ok(None);
    };
    if hdr_off.saturating_add(logical_bs) > dev_len {
        return Ok(None);
    }

    let mut hdr = AlignedBuf::new(logical_bs as usize);
    reader
        .read_exact_at(hdr.as_mut_slice(), hdr_off)
        .with_context(|| format!("read GPT header at LBA {header_lba}"))?;

    if hdr[0..8] != GPT_SIGNATURE {
        return Ok(None);
    }
    Ok(Some(hdr))
}

fn parse_gpt_from_header<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
    hdr: &[u8],
) -> Result<Option<GptTable>> {
    let total_lbas = dev_len / logical_bs;
    if header_lba == 0 || header_lba >= total_lbas {
        return Ok(None);
    }

    let revision = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if revision != GPT_REVISION_1_0 {
        return Ok(None);
    }

    let header_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    if header_size < GPT_HEADER_SIZE || u64::from(header_size) > logical_bs {
        return Ok(None);
    }
    if hdr[20..24] != [0u8; 4] {
        return Ok(None);
    }
    let stored_hdr_crc = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let mut crc_buf = hdr[..header_size as usize].to_vec();
    crc_buf[16..20].fill(0);
    if crc32_ieee(&crc_buf) != stored_hdr_crc {
        return Ok(None);
    }

    let my_lba = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    if my_lba != header_lba {
        return Ok(None);
    }
    let alternate_lba = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    if alternate_lba == 0 || alternate_lba >= total_lbas || alternate_lba == my_lba {
        return Ok(None);
    }

    let first_usable_lba = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let last_usable_lba = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
    if first_usable_lba < 2 || first_usable_lba > last_usable_lba || last_usable_lba >= total_lbas {
        return Ok(None);
    }
    if header_lba == 1 {
        if alternate_lba <= last_usable_lba {
            return Ok(None);
        }
    } else if alternate_lba != 1 || last_usable_lba >= header_lba {
        return Ok(None);
    }

    let mut disk_guid = [0u8; 16];
    disk_guid.copy_from_slice(&hdr[56..72]);

    let entry_lba = u64::from_le_bytes(hdr[72..80].try_into().unwrap());
    let num_entries = u32::from_le_bytes(hdr[80..84].try_into().unwrap());
    let entry_size = u32::from_le_bytes(hdr[84..88].try_into().unwrap());
    let stored_entries_crc = u32::from_le_bytes(hdr[88..92].try_into().unwrap());

    if num_entries == 0 || entry_size < GPT_ENTRY_SIZE || !entry_size.is_power_of_two() {
        return Ok(None);
    }
    let Some(entries_bytes) = u64::from(num_entries).checked_mul(u64::from(entry_size)) else {
        return Ok(None);
    };
    if entries_bytes > MAX_ENTRY_ARRAY_BYTES {
        return Ok(None);
    }
    let entry_lbas = entries_bytes.div_ceil(logical_bs);
    let Some(entry_last_lba) = entry_lba.checked_add(entry_lbas - 1) else {
        return Ok(None);
    };
    if entry_lba == 0 || entry_last_lba >= total_lbas {
        return Ok(None);
    }
    if header_lba == 1 {
        if entry_lba < 2 || entry_last_lba >= first_usable_lba {
            return Ok(None);
        }
    } else if entry_lba <= last_usable_lba || entry_last_lba >= header_lba {
        return Ok(None);
    }

    let Some(entries_off) = entry_lba.checked_mul(logical_bs) else {
        return Ok(None);
    };
    let Some(entries_end) = entries_off.checked_add(entries_bytes) else {
        return Ok(None);
    };
    if entries_end > dev_len {
        return Ok(None);
    }

    let Some(entries_aligned_len) = entry_lbas.checked_mul(logical_bs) else {
        return Ok(None);
    };
    if entries_off
        .checked_add(entries_aligned_len)
        .is_none_or(|e| e > dev_len)
    {
        return Ok(None);
    }
    let mut entries_raw = AlignedBuf::new(entries_aligned_len as usize);
    reader
        .read_exact_at(entries_raw.as_mut_slice(), entries_off)
        .with_context(|| format!("read GPT partition entries at LBA {entry_lba}"))?;
    let entries_buf = &entries_raw.as_slice()[..entries_bytes as usize];

    if crc32_ieee(entries_buf) != stored_entries_crc {
        return Ok(None);
    }

    let mut partitions = Vec::new();
    let mut seen_part_uuids = BTreeSet::new();
    let esz = entry_size as usize;
    for idx in 0..(num_entries as usize) {
        let raw = &entries_buf[idx * esz..(idx + 1) * esz];
        if raw[0..16] == [0u8; 16] {
            continue;
        }
        let mut type_guid = [0u8; 16];
        type_guid.copy_from_slice(&raw[0..16]);
        let mut part_uuid = [0u8; 16];
        part_uuid.copy_from_slice(&raw[16..32]);
        if part_uuid == [0u8; 16] || !seen_part_uuids.insert(part_uuid) {
            return Ok(None);
        }
        let first_lba = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let last_lba = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        if first_lba > last_lba || first_lba < first_usable_lba || last_lba > last_usable_lba {
            return Ok(None);
        }
        let attributes = u64::from_le_bytes(raw[48..56].try_into().unwrap());
        let mut name_raw = [0u8; 72];
        name_raw.copy_from_slice(&raw[56..128]);
        let name = decode_gpt_name(&name_raw);
        partitions.push(GptPartition {
            part_num: (idx + 1) as u32,
            type_guid,
            part_uuid,
            first_lba,
            last_lba,
            attributes,
            name,
        });
    }

    let mut intervals: Vec<(u64, u64)> = partitions
        .iter()
        .map(|p| (p.first_lba, p.last_lba))
        .collect();
    intervals.sort_unstable_by_key(|&(start, _)| start);
    for pair in intervals.windows(2) {
        if pair[0].1 >= pair[1].0 {
            return Ok(None);
        }
    }

    Ok(Some(GptTable {
        logical_bs,
        disk_guid,
        first_usable_lba,
        last_usable_lba,
        partitions,
    }))
}

/// Try to read and fully validate one GPT header + partition entry array at
/// `header_lba` from any [`ReadAt`] source. Returns `Ok(None)` if no valid GPT
/// is present at `header_lba`. Genuine reader IO errors are returned as `Err`.
pub fn read_gpt_at_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    let Some(hdr) = read_gpt_header_sector(reader, dev_len, logical_bs, header_lba)? else {
        return Ok(None);
    };
    parse_gpt_from_header(reader, dev_len, logical_bs, header_lba, &hdr)
}

/// Try to read and fully validate one GPT header + partition entry array at
/// `header_lba`. Returns `Ok(None)` if no valid GPT is present at `header_lba`
/// (wrong magic, bad header CRC32, bad array CRC32, or malformed bounds).
/// Genuine OS IO errors are returned as `Err`.
#[cfg(any(test, feature = "test-utils"))]
pub fn read_gpt_at(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<GptTable>> {
    read_gpt_at_from(file, dev_len, logical_bs, header_lba)
}

fn read_or_probe_gpt<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    probe_backup_sig: bool,
) -> Result<GptProbe> {
    let total_lbas = dev_len / logical_bs;
    if total_lbas < 2 {
        return Ok(GptProbe {
            primary_sig: false,
            backup_sig: false,
            table: None,
        });
    }

    let primary_hdr = read_gpt_header_sector(reader, dev_len, logical_bs, 1)?;
    let primary_sig = primary_hdr.is_some();
    let mut table = if total_lbas >= 6
        && let Some(ref hdr) = primary_hdr
    {
        parse_gpt_from_header(reader, dev_len, logical_bs, 1, hdr)?
    } else {
        None
    };

    let backup_lba = total_lbas - 1;
    let need_backup = backup_lba != 1 && (probe_backup_sig || (table.is_none() && total_lbas >= 6));
    let backup_hdr = if need_backup {
        read_gpt_header_sector(reader, dev_len, logical_bs, backup_lba)?
    } else {
        None
    };
    let backup_sig = backup_hdr.is_some();
    if table.is_none()
        && total_lbas >= 6
        && let Some(ref hdr) = backup_hdr
    {
        table = parse_gpt_from_header(reader, dev_len, logical_bs, backup_lba, hdr)?;
        if table.is_some() {
            log::warn!(
                "primary GPT at LBA 1 missing or invalid; using valid backup GPT at LBA {backup_lba}"
            );
        }
    }

    Ok(GptProbe {
        primary_sig,
        backup_sig,
        table,
    })
}

/// Read and validate the UEFI GPT from any [`ReadAt`] source (`File`, `&[u8]`,
/// `[u8]`, `Vec<u8>`), validating signature (`"EFI PART"`), header CRC32, and
/// partition-entry array CRC32.
///
/// Checks the Primary GPT at LBA 1 first; if missing or corrupt, cleanly falls
/// back to the Backup GPT at `total_lbas - 1`. Returns `Ok(None)` if neither
/// holds a valid GPT.
pub fn read_gpt_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    if dev_len / logical_bs < 6 {
        return Ok(None);
    }
    Ok(read_or_probe_gpt(reader, dev_len, logical_bs, false)?.table)
}

/// Read and validate the UEFI GPT from `file`, validating signature
/// (`"EFI PART"`), header CRC32, and partition-entry array CRC32.
///
/// Checks the Primary GPT at LBA 1 first; if missing or corrupt, cleanly falls
/// back to the Backup GPT at `total_lbas - 1`. Returns `Ok(None)` if neither
/// holds a valid GPT.
pub fn read_gpt(file: &File, dev_len: u64, logical_bs: u64) -> Result<Option<GptTable>> {
    read_gpt_from(file, dev_len, logical_bs)
}

/// Single-pass GPT probe over any [`ReadAt`] source: checks Primary (LBA 1) and
/// Backup (last LBA) `"EFI PART"` signatures and validates Primary (falling back
/// to Backup) without re-reading either header sector.
pub fn probe_gpt_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
) -> Result<GptProbe> {
    if validate_logical_bs(logical_bs).is_err() {
        return Ok(GptProbe {
            primary_sig: false,
            backup_sig: false,
            table: None,
        });
    }
    read_or_probe_gpt(reader, dev_len, logical_bs, true)
}

/// Single-pass GPT probe: checks Primary (LBA 1) and Backup (last LBA)
/// `"EFI PART"` signatures and validates Primary (falling back to Backup)
/// without re-reading either header sector.
pub fn probe_gpt(file: &File, dev_len: u64, logical_bs: u64) -> Result<GptProbe> {
    probe_gpt_from(file, dev_len, logical_bs)
}

// ---- Writer --------------------------------------------------------------

struct EncodedGptLayout {
    pmbr: AlignedBuf,
    primary_hdr: AlignedBuf,
    backup_hdr: AlignedBuf,
    entries_buf: AlignedBuf,
    backup_entries_off: u64,
    backup_hdr_off: u64,
    primary_entries_off: u64,
    primary_hdr_off: u64,
    table: GptTable,
}

fn encode_gpt_layout_parts(
    dev_len: u64,
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<EncodedGptLayout> {
    let (total_lbas, array_lbas, first_usable_lba, last_usable_lba) =
        standard_gpt_bounds(dev_len, logical_bs)?;

    let mut seen_nums = BTreeSet::new();
    let mut seen_uuids = BTreeSet::new();
    let mut intervals: Vec<(u64, u64, u32)> = Vec::with_capacity(partitions.len());
    for part in partitions {
        ensure!(
            part.part_num >= 1 && part.part_num <= GPT_ENTRY_COUNT,
            "partition number {} out of range 1..={GPT_ENTRY_COUNT}",
            part.part_num
        );
        ensure!(
            seen_nums.insert(part.part_num),
            "duplicate partition number {}",
            part.part_num
        );
        ensure!(
            part.type_guid != [0u8; 16],
            "partition {} has all-zero type GUID",
            part.part_num
        );
        ensure!(
            part.part_uuid != [0u8; 16],
            "partition {} has all-zero unique partition GUID",
            part.part_num
        );
        ensure!(
            seen_uuids.insert(part.part_uuid),
            "duplicate partition GUID {}",
            part.part_uuid_str()
        );
        ensure!(
            part.first_lba <= part.last_lba,
            "partition {} has inverted LBA range {}..={}",
            part.part_num,
            part.first_lba,
            part.last_lba
        );
        ensure!(
            part.first_lba >= first_usable_lba && part.last_lba <= last_usable_lba,
            "partition {} LBA range {}..={} outside usable bounds {}..={}",
            part.part_num,
            part.first_lba,
            part.last_lba,
            first_usable_lba,
            last_usable_lba
        );
        intervals.push((part.first_lba, part.last_lba, part.part_num));
    }
    intervals.sort_unstable_by_key(|&(s, _, _)| s);
    for pair in intervals.windows(2) {
        let (s1, e1, n1) = pair[0];
        let (s2, e2, n2) = pair[1];
        ensure!(
            e1 < s2,
            "partitions {n1} ({s1}..={e1}) and {n2} ({s2}..={e2}) overlap"
        );
    }

    let array_bytes = (GPT_ENTRY_COUNT * GPT_ENTRY_SIZE) as usize;
    let mut entries_buf = AlignedBuf::new(array_bytes);
    let esz = GPT_ENTRY_SIZE as usize;
    for part in partitions {
        let slot = (part.part_num - 1) as usize;
        encode_partition_entry(
            part,
            &mut entries_buf.as_mut_slice()[slot * esz..(slot + 1) * esz],
        );
    }
    let entries_crc = crc32_ieee(entries_buf.as_slice());

    let backup_hdr_lba = total_lbas - 1;
    let backup_entries_lba = backup_hdr_lba - array_lbas;

    let mut pmbr = AlignedBuf::new(logical_bs as usize);
    pmbr.as_mut_slice()
        .copy_from_slice(&build_protective_mbr(total_lbas, logical_bs));
    let mut primary_hdr = AlignedBuf::new(logical_bs as usize);
    primary_hdr
        .as_mut_slice()
        .copy_from_slice(&build_gpt_header(
            logical_bs,
            1,
            backup_hdr_lba,
            first_usable_lba,
            last_usable_lba,
            disk_guid,
            2,
            entries_crc,
        ));
    let mut backup_hdr = AlignedBuf::new(logical_bs as usize);
    backup_hdr.as_mut_slice().copy_from_slice(&build_gpt_header(
        logical_bs,
        backup_hdr_lba,
        1,
        first_usable_lba,
        last_usable_lba,
        disk_guid,
        backup_entries_lba,
        entries_crc,
    ));

    let mut out_parts: Vec<GptPartition> = partitions
        .iter()
        .cloned()
        .map(|mut p| {
            p.name = decode_gpt_name(&encode_gpt_name(&p.name));
            p
        })
        .collect();
    out_parts.sort_by_key(|p| p.part_num);

    Ok(EncodedGptLayout {
        pmbr,
        primary_hdr,
        backup_hdr,
        entries_buf,
        backup_entries_off: backup_entries_lba * logical_bs,
        backup_hdr_off: backup_hdr_lba * logical_bs,
        primary_entries_off: 2 * logical_bs,
        primary_hdr_off: logical_bs,
        table: GptTable {
            logical_bs,
            disk_guid,
            first_usable_lba,
            last_usable_lba,
            partitions: out_parts,
        },
    })
}

/// Write a complete UEFI-compliant Protective MBR (LBA 0), Primary GPT
/// (LBA 1..), and Backup GPT (last LBAs) into an in-memory disk image buffer
/// (zero syscalls — used by in-memory tests, `fuzz_gpt`, and seed emission).
pub fn write_gpt_to_slice(
    buf: &mut [u8],
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<GptTable> {
    let encoded = encode_gpt_layout_parts(buf.len() as u64, logical_bs, disk_guid, partitions)?;
    let write_at = |dst: &mut [u8], src: &[u8], off: u64| {
        let start = off as usize;
        dst[start..start + src.len()].copy_from_slice(src);
    };
    write_at(
        buf,
        encoded.entries_buf.as_slice(),
        encoded.backup_entries_off,
    );
    write_at(buf, encoded.backup_hdr.as_slice(), encoded.backup_hdr_off);
    write_at(
        buf,
        encoded.entries_buf.as_slice(),
        encoded.primary_entries_off,
    );
    write_at(buf, encoded.primary_hdr.as_slice(), encoded.primary_hdr_off);
    write_at(buf, encoded.pmbr.as_slice(), 0);
    Ok(encoded.table)
}

/// Write a complete UEFI-compliant Backup GPT (last LBAs), flush durably
/// (`sync_data`), then write Primary GPT (LBA 1..), Protective MBR (LBA 0,
/// skipped when already identical), and flush durably again (`sync_data`).
pub fn write_gpt_layout(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<GptTable> {
    let encoded = encode_gpt_layout_parts(dev_len, logical_bs, disk_guid, partitions)?;

    // Make Backup GPT durable BEFORE touching Primary GPT so a power cut
    // mid-update always leaves at least one intact GPT copy on disk.
    file.write_all_at(encoded.entries_buf.as_slice(), encoded.backup_entries_off)
        .context("write backup GPT partition entry array")?;
    file.write_all_at(encoded.backup_hdr.as_slice(), encoded.backup_hdr_off)
        .context("write backup GPT header")?;
    file.sync_data().context("sync backup GPT to disk")?;

    file.write_all_at(encoded.entries_buf.as_slice(), encoded.primary_entries_off)
        .context("write primary GPT partition entry array")?;
    file.write_all_at(encoded.primary_hdr.as_slice(), encoded.primary_hdr_off)
        .context("write primary GPT header")?;

    // Read existing LBA 0 using an O_DIRECT-safe 4096-aligned buffer and only
    // rewrite Protective MBR if reading fails/short or bytes differ (avoids
    // touching LBA 0 unnecessarily during `--keep-existing-data` adoption).
    let mut existing_pmbr = AlignedBuf::new(encoded.pmbr.len());
    let pmbr_matches = FileExt::read_exact_at(file, existing_pmbr.as_mut_slice(), 0).is_ok()
        && existing_pmbr.as_slice() == encoded.pmbr.as_slice();
    if !pmbr_matches {
        file.write_all_at(encoded.pmbr.as_slice(), 0)
            .context("write protective MBR")?;
    }
    file.sync_data()
        .context("sync primary GPT layout to disk")?;

    Ok(encoded.table)
}

// ---- Kernel partition table reread ---------------------------------------

/// Ask the Linux kernel to re-read the partition table of `file` via
/// `BLKRRPART`. Safe no-op on regular files (e.g. host unit tests).
pub fn reread_partition_table(file: &File) -> Result<()> {
    let meta = file.metadata().context("stat device for BLKRRPART")?;
    if !meta.file_type().is_block_device() {
        return Ok(());
    }
    // Safety: BLKRRPART takes no pointer arguments and operates on our valid block-device fd.
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), BLKRRPART) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error()).context("BLKRRPART ioctl failed");
    }
    Ok(())
}

// ---- Shared GPT probe helpers --------------------------------------------

/// Fallibly read a UEFI GPT table using `logical_bs`, with a 4096 B fallback
/// for regular `.img` files whose `backing_geometry` defaults to 512 B.
/// Propagates underlying I/O errors instead of swallowing them.
pub fn read_gpt_any_lbs(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
) -> Result<Option<GptTable>> {
    if let Some(g) = read_gpt(file, dev_len, logical_bs)? {
        return Ok(Some(g));
    }
    if !is_block && logical_bs == 512 {
        return read_gpt(file, dev_len, 4096);
    }
    Ok(None)
}

/// Best-effort read of a UEFI GPT table using `logical_bs`, with a 4096 B
/// fallback for regular `.img` files whose `backing_geometry` defaults to 512 B.
pub fn try_read_gpt_any_lbs(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
) -> Option<GptTable> {
    read_gpt_any_lbs(file, dev_len, logical_bs, is_block)
        .ok()
        .flatten()
}
