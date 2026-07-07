//! Self-verifying pages (SVP): the universal 4 KiB metadata container.
//!
//! Every persistent ferraid metadata record — blocksum superblocks and tables
//! now, intent-log and parity superblocks in later milestones — is stored in an
//! SVP page. A page is a fixed 64-byte header (magic, format version, page
//! role, array UUID, epoch, payload length), a payload, and a 16-byte XXH3-128
//! trailer computed over the *entire page with the trailer bytes zeroed*.
//!
//! The trailer is what makes the abstraction earn its name: flip any bit
//! anywhere in the page and [`open_page`] fails. A torn write (only some of the
//! page's device sectors survived a crash) is just a special case of that — the
//! mixed old/new bytes will not match the stored hash. Metadata corruption is
//! therefore *always* attributable to the metadata file itself and never
//! confused with data-disk corruption.
//!
//! ```text
//! offset  size  field
//!    0      8    magic            u64  (little-endian)
//!    8      2    format version   u16
//!   10      1    page role        u8   (see PageRole)
//!   11      1    reserved (zero)
//!   12     16    array UUID       [u8; 16]
//!   28      8    epoch            u64
//!   36      2    payload length   u16
//!   38     26    reserved (zero)
//!   64   4016    payload          (PAYLOAD_CAPACITY bytes; unused tail zeroed)
//! 4080     16    trailer          XXH3-128 of the page, trailer zeroed (LE)
//! ```

use xxhash_rust::xxh3::Xxh3;

/// Size of every SVP page, in bytes. Matches the metadata IO unit.
pub const PAGE_SIZE: usize = 4096;
/// Size of the fixed page header, in bytes.
pub const HEADER_LEN: usize = 64;
/// Size of the XXH3-128 trailer, in bytes.
pub const TRAILER_LEN: usize = 16;
/// Bytes of payload a page can carry (`PAGE_SIZE - HEADER_LEN - TRAILER_LEN`).
pub const PAYLOAD_CAPACITY: usize = PAGE_SIZE - HEADER_LEN - TRAILER_LEN;

// Field offsets within the header.
const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_ROLE: usize = 10;
const OFF_UUID: usize = 12;
const OFF_EPOCH: usize = 28;
const OFF_PAYLOAD_LEN: usize = 36;

/// Magic marking an SVP page: the ASCII bytes `FERSVP01`.
pub const SVP_MAGIC: u64 = u64::from_le_bytes(*b"FERSVP01");
/// Current SVP format version.
pub const SVP_VERSION: u16 = 1;

/// The kind of record a page carries. Serialized as its `u8` discriminant.
///
/// `IntentLog` and `ParitySuperblock` are reserved for later milestones; they
/// occupy fixed discriminants now so old pages remain unambiguous once those
/// roles are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageRole {
    /// RETIRED (was: blocksum-file superblock). The discriminant is reserved
    /// forever — never reuse it, or old pages would silently reinterpret.
    BlocksumSuperblock = 1,
    /// RETIRED (was: blocksum table page). Reserved forever, never reuse.
    BlocksumTable = 2,
    /// Write-intent-log *header* page (array UUID, region geometry,
    /// clean-shutdown flag). Stored in the A/B slots at pages 0 and 1.
    IntentLog = 3,
    /// Reserved, never written (a parity-disk superblock was planned but the
    /// tail anchor page superseded it). Reserved forever, never reuse.
    ParitySuperblock = 4,
    /// Write-intent-log *bitmap* page: a run of dirty-region bits. Distinct
    /// from [`PageRole::IntentLog`] so a header page can never be mistaken for
    /// a bitmap page (and vice versa) even if a device offset were confused.
    IntentBitmap = 5,
    /// Tail metadata-region anchor page: array + disk GUIDs, region length,
    /// role hint. Written once at format/adopt time, at a fixed offset from
    /// the device end so discovery can find it knowing nothing else.
    MetaAnchor = 6,
    /// Config-slot header page: seqno + length + XXH3-128 of the raw JSON
    /// blob that follows it inside the slot.
    ConfigHeader = 7,
}

impl PageRole {
    /// The serialized discriminant.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parse a discriminant back into a role, or `None` if unrecognized.
    pub const fn from_u8(v: u8) -> Option<PageRole> {
        match v {
            1 => Some(PageRole::BlocksumSuperblock),
            2 => Some(PageRole::BlocksumTable),
            3 => Some(PageRole::IntentLog),
            4 => Some(PageRole::ParitySuperblock),
            5 => Some(PageRole::IntentBitmap),
            6 => Some(PageRole::MetaAnchor),
            7 => Some(PageRole::ConfigHeader),
            _ => None,
        }
    }
}

/// Why opening a page failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvpError {
    /// The page length is not exactly [`PAGE_SIZE`].
    BadLength,
    /// The stored trailer does not match the recomputed hash: the page is torn
    /// or corrupt. This is the catch-all for any bit change in the page.
    BadHash,
    /// The magic word is not [`SVP_MAGIC`] (not an SVP page at all).
    BadMagic,
    /// The format version is not understood.
    BadVersion,
    /// The page role is not the one the caller expected.
    BadRole,
    /// The page belongs to a different array UUID.
    BadUuid,
    /// `seal_page` was given a payload larger than [`PAYLOAD_CAPACITY`].
    PayloadTooLarge,
}

impl std::fmt::Display for SvpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            SvpError::BadLength => "page is not 4096 bytes",
            SvpError::BadHash => "page failed self-verification (torn or corrupt)",
            SvpError::BadMagic => "not an SVP page (bad magic)",
            SvpError::BadVersion => "unsupported SVP format version",
            SvpError::BadRole => "unexpected page role",
            SvpError::BadUuid => "page belongs to a different array",
            SvpError::PayloadTooLarge => "payload exceeds page capacity",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for SvpError {}

/// The decoded, hash-verified header of a page (see [`read_page`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvpHeader {
    /// Raw role discriminant; compare against [`PageRole::as_u8`].
    pub role: u8,
    /// The array UUID the page was sealed for.
    pub uuid: [u8; 16],
    /// The monotonic epoch stamped at seal time.
    pub epoch: u64,
    /// Length of the valid payload prefix.
    pub payload_len: u16,
}

/// XXH3-128 (seed 0) of `page` with the trailer region treated as zero.
///
/// Hashing the first `PAGE_SIZE - TRAILER_LEN` bytes followed by
/// `TRAILER_LEN` zero bytes is exactly "the whole page with the trailer
/// zeroed", without mutating the caller's buffer.
fn page_hash(page: &[u8]) -> u128 {
    debug_assert_eq!(page.len(), PAGE_SIZE);
    let mut h = Xxh3::new();
    h.update(&page[..PAGE_SIZE - TRAILER_LEN]);
    h.update(&[0u8; TRAILER_LEN]);
    h.digest128()
}

/// Serialize a record into `out_page` (which must be exactly [`PAGE_SIZE`]).
///
/// Zeros the whole page first (so reserved and unused-payload bytes are
/// deterministic and covered by the hash), writes the header and payload, then
/// computes and stores the trailer. Fails only if `payload` is too large.
pub fn seal_page(
    role: PageRole,
    uuid: &[u8; 16],
    epoch: u64,
    payload: &[u8],
    out_page: &mut [u8],
) -> Result<(), SvpError> {
    if out_page.len() != PAGE_SIZE {
        return Err(SvpError::BadLength);
    }
    if payload.len() > PAYLOAD_CAPACITY {
        return Err(SvpError::PayloadTooLarge);
    }
    out_page.fill(0);
    out_page[OFF_MAGIC..OFF_MAGIC + 8].copy_from_slice(&SVP_MAGIC.to_le_bytes());
    out_page[OFF_VERSION..OFF_VERSION + 2].copy_from_slice(&SVP_VERSION.to_le_bytes());
    out_page[OFF_ROLE] = role.as_u8();
    out_page[OFF_UUID..OFF_UUID + 16].copy_from_slice(uuid);
    out_page[OFF_EPOCH..OFF_EPOCH + 8].copy_from_slice(&epoch.to_le_bytes());
    out_page[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 2]
        .copy_from_slice(&(payload.len() as u16).to_le_bytes());
    out_page[HEADER_LEN..HEADER_LEN + payload.len()].copy_from_slice(payload);
    let hash = page_hash(out_page);
    out_page[PAGE_SIZE - TRAILER_LEN..].copy_from_slice(&hash.to_le_bytes());
    Ok(())
}

/// Verify a page's trailer, magic, and version, returning its header and
/// payload slice. Does *not* check role or UUID — that is [`open_page`]'s job.
///
/// Once this returns `Ok`, the header fields are trustworthy: a valid hash
/// means every byte is exactly as sealed.
pub fn read_page(page: &[u8]) -> Result<(SvpHeader, &[u8]), SvpError> {
    if page.len() != PAGE_SIZE {
        return Err(SvpError::BadLength);
    }
    // Integrity first: nothing in the header can be trusted until the hash
    // matches. A torn/corrupt page fails here.
    let stored = &page[PAGE_SIZE - TRAILER_LEN..];
    if page_hash(page).to_le_bytes() != stored {
        return Err(SvpError::BadHash);
    }
    let magic = u64::from_le_bytes(page[OFF_MAGIC..OFF_MAGIC + 8].try_into().unwrap());
    if magic != SVP_MAGIC {
        return Err(SvpError::BadMagic);
    }
    let version = u16::from_le_bytes(page[OFF_VERSION..OFF_VERSION + 2].try_into().unwrap());
    if version != SVP_VERSION {
        return Err(SvpError::BadVersion);
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&page[OFF_UUID..OFF_UUID + 16]);
    let epoch = u64::from_le_bytes(page[OFF_EPOCH..OFF_EPOCH + 8].try_into().unwrap());
    let payload_len = u16::from_le_bytes(
        page[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 2]
            .try_into()
            .unwrap(),
    );
    let plen = (payload_len as usize).min(PAYLOAD_CAPACITY);
    let header = SvpHeader {
        role: page[OFF_ROLE],
        uuid,
        epoch,
        payload_len,
    };
    Ok((header, &page[HEADER_LEN..HEADER_LEN + plen]))
}

/// Verify a page and check it is the expected role for the expected array.
///
/// Returns the sealed epoch and the payload slice. Distinct errors let callers
/// tell a legitimate role/uuid mismatch (a valid page of the wrong kind) apart
/// from corruption ([`SvpError::BadHash`]).
pub fn open_page<'p>(
    expected_role: PageRole,
    expected_uuid: &[u8; 16],
    page: &'p [u8],
) -> Result<(u64, &'p [u8]), SvpError> {
    let (header, payload) = read_page(page)?;
    if header.role != expected_role.as_u8() {
        return Err(SvpError::BadRole);
    }
    if &header.uuid != expected_uuid {
        return Err(SvpError::BadUuid);
    }
    Ok((header.epoch, payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];

    #[test]
    fn geometry_constants() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(HEADER_LEN, 64);
        assert_eq!(TRAILER_LEN, 16);
        assert_eq!(PAYLOAD_CAPACITY, 4016);
    }

    #[test]
    fn seal_open_roundtrip() {
        let payload: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(PageRole::BlocksumTable, &UUID, 42, &payload, &mut page).unwrap();
        let (epoch, got) = open_page(PageRole::BlocksumTable, &UUID, &page).unwrap();
        assert_eq!(epoch, 42, "epoch preserved");
        assert_eq!(got, &payload[..]);
    }

    #[test]
    fn empty_and_full_payloads() {
        for len in [0usize, 1, PAYLOAD_CAPACITY] {
            let payload = vec![0xABu8; len];
            let mut page = vec![0u8; PAGE_SIZE];
            seal_page(PageRole::BlocksumSuperblock, &UUID, 7, &payload, &mut page).unwrap();
            let (_, got) = open_page(PageRole::BlocksumSuperblock, &UUID, &page).unwrap();
            assert_eq!(got.len(), len);
            assert!(got.iter().all(|&b| b == 0xAB));
        }
    }

    #[test]
    fn payload_too_large_rejected() {
        let payload = vec![0u8; PAYLOAD_CAPACITY + 1];
        let mut page = vec![0u8; PAGE_SIZE];
        assert_eq!(
            seal_page(PageRole::BlocksumTable, &UUID, 0, &payload, &mut page),
            Err(SvpError::PayloadTooLarge)
        );
    }

    // The signature property: a single bit flipped ANYWHERE fails open_page.
    #[test]
    fn bit_flip_at_every_position_fails() {
        let payload: Vec<u8> = (0..500u32).map(|i| (i * 7) as u8).collect();
        let mut sealed = vec![0u8; PAGE_SIZE];
        seal_page(PageRole::BlocksumTable, &UUID, 99, &payload, &mut sealed).unwrap();
        // Sanity: the pristine page opens.
        assert!(open_page(PageRole::BlocksumTable, &UUID, &sealed).is_ok());

        for pos in 0..PAGE_SIZE {
            for bit in 0..8u32 {
                let mut page = sealed.clone();
                page[pos] ^= 1u8 << bit;
                assert!(
                    open_page(PageRole::BlocksumTable, &UUID, &page).is_err(),
                    "flip at byte {pos} bit {bit} must fail",
                );
            }
        }
    }

    #[test]
    fn role_mismatch() {
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(PageRole::BlocksumTable, &UUID, 1, b"x", &mut page).unwrap();
        assert_eq!(
            open_page(PageRole::BlocksumSuperblock, &UUID, &page),
            Err(SvpError::BadRole)
        );
    }

    #[test]
    fn uuid_mismatch() {
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(PageRole::BlocksumTable, &UUID, 1, b"x", &mut page).unwrap();
        let mut other = UUID;
        other[0] ^= 1;
        assert_eq!(
            open_page(PageRole::BlocksumTable, &other, &page),
            Err(SvpError::BadUuid)
        );
    }

    #[test]
    fn wrong_length_is_rejected() {
        let short = vec![0u8; PAGE_SIZE - 1];
        assert_eq!(read_page(&short), Err(SvpError::BadLength));
        let mut page = vec![0u8; PAGE_SIZE];
        assert_eq!(
            seal_page(PageRole::BlocksumTable, &UUID, 0, b"", &mut page[..10]),
            Err(SvpError::BadLength)
        );
    }

    #[test]
    fn all_zero_page_fails_as_bad_hash() {
        // A never-written device region reads as zeros; it must not validate.
        let page = vec![0u8; PAGE_SIZE];
        assert_eq!(read_page(&page), Err(SvpError::BadHash));
    }

    #[test]
    fn role_roundtrips_through_u8() {
        for r in [
            PageRole::BlocksumSuperblock,
            PageRole::BlocksumTable,
            PageRole::IntentLog,
            PageRole::ParitySuperblock,
            PageRole::IntentBitmap,
            PageRole::MetaAnchor,
            PageRole::ConfigHeader,
        ] {
            assert_eq!(PageRole::from_u8(r.as_u8()), Some(r));
        }
        assert_eq!(PageRole::from_u8(0), None);
        assert_eq!(PageRole::from_u8(8), None);
        assert_eq!(PageRole::from_u8(255), None);
    }
}
