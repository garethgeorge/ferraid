//! Zero-unsafe 4 KiB self-verifying page container backed by `zerocopy`.
//!
//! Every persistent v2 metadata page has a fixed 4096-byte layout:
//!
//! ```text
//! [0..4080)     T          (`SEALED_BODY_LEN` bytes, `zerocopy` repr(C), zero padding)
//! [4080..4096)  XXH3-128   (16-byte little-endian checksum of bytes `[0..4080)`)
//! ```
//!
//! Any single bit flip anywhere in the 4096 bytes — or a torn write mixing old
//! and new sectors — invalidates the trailer so [`SealedPage::open`] returns
//! `None`.

use xxhash_rust::xxh3::xxh3_128;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::blockdev::AlignedBuf;

/// Size of every sealed metadata page, in bytes.
pub const PAGE_SIZE: usize = 4096;

/// Size of the trailing XXH3-128 checksum, in bytes.
pub(crate) const TRAILER_LEN: usize = 16;

/// Exact byte length of every typed page body (`PAGE_SIZE - TRAILER_LEN`).
pub const SEALED_BODY_LEN: usize = PAGE_SIZE - TRAILER_LEN;

/// Magic bytes identifying v2 `SealedPage` payloads (`FERRMD02`).
pub const FORMAT_MAGIC: [u8; 8] = *b"FERRMD02";

/// Format version stamped in all v2 `SealedPage` page headers.
pub const FORMAT_VERSION: u32 = 2;

/// Discriminant identifying the typed record carried inside a [`SealedPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageRole {
    /// Mirrored pool configuration page (`ConfigPage`).
    Config = 1,
    /// Write-intent-log header page (`IntentHeaderPage`).
    IntentHeader = 2,
    /// Write-intent-log bitmap page (`IntentBitmapPage`).
    IntentBitmap = 3,
    /// Host-side rebuild checkpoint state (`rebuild.state`).
    RebuildState = 4,
}

impl PageRole {
    /// Parse a raw discriminant back into a [`PageRole`], or `None` if unknown.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Config),
            2 => Some(Self::IntentHeader),
            3 => Some(Self::IntentBitmap),
            4 => Some(Self::RebuildState),
            _ => None,
        }
    }
}

/// Returns `true` iff every byte in `bytes` is `0`.
#[inline]
pub fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

/// Validate the common `[magic, format_version, role]` prefix shared by every
/// v2 [`SealedPage`] record.
#[inline]
pub fn check_common_header(
    magic: [u8; 8],
    format_version: u32,
    role: u8,
    expected_role: PageRole,
) -> bool {
    magic == FORMAT_MAGIC && format_version == FORMAT_VERSION && role == expected_role as u8
}

/// Unified decode contract for every typed 4080-byte [`SealedPage`] record.
///
/// Every structural invariant (magic, format version, [`PageRole`], zeroed
/// reserved bytes, non-zero GUIDs, geometry, and backing `dev_len`) MUST be
/// enforced inside [`Self::parse_wire`] so callers never inspect raw
/// unvalidated wire bytes — especially before A/B slot epoch selection in
/// `AbPair::open_parsed`.
pub trait SealedRecord: Sized {
    /// Exact 4080-byte `zerocopy` wire representation.
    type Wire: FromBytes + IntoBytes + Immutable + KnownLayout + Copy;
    /// Caller-supplied validation context (e.g. `dev_len: u64`, expected
    /// `array_guid: &[u8; 16]`, or `()`).
    type Context<'a>;

    /// Expected [`PageRole`] discriminant for this record type.
    const ROLE: PageRole;

    /// Strictly validate `wire` under `ctx` and construct the parsed domain
    /// record, returning `None` on any malformed or out-of-bounds field.
    fn parse_wire(wire: &Self::Wire, ctx: Self::Context<'_>) -> Option<Self>;

    /// Verify the 16-byte XXH3-128 trailer of a 4096-byte page and parse it
    /// strictly via [`Self::parse_wire`].
    fn decode_page(buf: &[u8], ctx: Self::Context<'_>) -> Option<Self> {
        const { assert!(size_of::<Self::Wire>() == SEALED_BODY_LEN) };
        let wire = SealedPage::open::<Self::Wire>(buf)?;
        Self::parse_wire(wire, ctx)
    }
}

/// Extension of [`SealedRecord`] for records stored in an A/B slot pair
/// (`AbPair`) that carry a strictly positive monotonic `epoch` (`>= 1`) used to
/// select the newest valid slot.
pub trait EpochSealedRecord: SealedRecord {
    /// Strictly positive monotonic A/B slot epoch (`>= 1`) of this already
    /// validated record.
    fn epoch(&self) -> u64;
}

/// Zero-unsafe codec for 4 KiB `[T (4080 B) | XXH3-128 (16 B)]` pages.
pub struct SealedPage;

impl SealedPage {
    /// Serialize `val` into `buf[..SEALED_BODY_LEN]` and stamp its XXH3-128
    /// trailer into `buf[SEALED_BODY_LEN..PAGE_SIZE]`.
    pub fn seal_into<T: IntoBytes + Immutable>(val: &T, buf: &mut AlignedBuf) {
        const { assert!(size_of::<T>() == SEALED_BODY_LEN) };
        assert_eq!(buf.len(), PAGE_SIZE);
        Self::seal_into_slice(val, buf.as_mut_slice());
    }

    /// Serialize `val` and its XXH3-128 trailer into a fresh 4096-byte array.
    pub fn seal_to_bytes<T: IntoBytes + Immutable>(val: &T) -> [u8; PAGE_SIZE] {
        const { assert!(size_of::<T>() == SEALED_BODY_LEN) };
        let mut page = [0u8; PAGE_SIZE];
        Self::seal_into_slice(val, &mut page);
        page
    }

    fn seal_into_slice<T: IntoBytes + Immutable>(val: &T, dst: &mut [u8]) {
        assert_eq!(size_of::<T>(), SEALED_BODY_LEN);
        assert_eq!(dst.len(), PAGE_SIZE);
        dst[..SEALED_BODY_LEN].copy_from_slice(val.as_bytes());
        let trailer = xxh3_128(&dst[..SEALED_BODY_LEN]).to_le_bytes();
        dst[SEALED_BODY_LEN..PAGE_SIZE].copy_from_slice(&trailer);
    }

    /// Verify `buf` is [`PAGE_SIZE`] bytes with a valid XXH3-128 trailer over
    /// `[..SEALED_BODY_LEN]`, then zero-copy cast the body to `&T`.
    pub fn open<T: FromBytes + Immutable + KnownLayout>(buf: &[u8]) -> Option<&T> {
        if buf.len() != PAGE_SIZE || size_of::<T>() != SEALED_BODY_LEN {
            return None;
        }
        let expected = xxh3_128(&buf[..SEALED_BODY_LEN]).to_le_bytes();
        if expected != buf[SEALED_BODY_LEN..PAGE_SIZE] {
            return None;
        }
        T::ref_from_bytes(&buf[..SEALED_BODY_LEN]).ok()
    }
}

#[cfg(test)]
mod tests {
    use zerocopy::little_endian::{U32, U64};

    use super::*;

    #[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
    #[repr(C)]
    struct TestBody {
        magic: [u8; 8],
        version: U32,
        role: u8,
        pad: [u8; 3],
        epoch: U64,
        data: [u8; SEALED_BODY_LEN - 24],
    }

    const _: () = assert!(size_of::<TestBody>() == SEALED_BODY_LEN);

    fn sample_body() -> TestBody {
        let mut data = [0u8; SEALED_BODY_LEN - 24];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i.wrapping_mul(13).wrapping_add(7)) as u8;
        }
        TestBody {
            magic: FORMAT_MAGIC,
            version: U32::new(FORMAT_VERSION),
            role: PageRole::IntentHeader as u8,
            pad: [0; 3],
            epoch: U64::new(42),
            data,
        }
    }

    #[test]
    fn constants_match_spec() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(TRAILER_LEN, 16);
        assert_eq!(SEALED_BODY_LEN, 4080);
        assert_eq!(&FORMAT_MAGIC, b"FERRMD02");
        assert_eq!(FORMAT_VERSION, 2);
    }

    #[test]
    fn roundtrip_seal_into_and_seal_to_bytes() {
        let body = sample_body();

        let bytes = SealedPage::seal_to_bytes(&body);
        let opened = SealedPage::open::<TestBody>(&bytes).expect("valid sealed page");
        assert_eq!(opened, &body);

        let mut aligned = AlignedBuf::new(PAGE_SIZE);
        SealedPage::seal_into(&body, &mut aligned);
        assert_eq!(aligned.as_slice(), &bytes);
        let opened2 = SealedPage::open::<TestBody>(aligned.as_slice()).expect("valid aligned page");
        assert_eq!(opened2, &body);
    }

    #[test]
    fn single_bit_flip_anywhere_fails_open() {
        let body = sample_body();
        let sealed = SealedPage::seal_to_bytes(&body);
        assert!(SealedPage::open::<TestBody>(&sealed).is_some());

        for pos in 0..PAGE_SIZE {
            for bit in 0..8u8 {
                let mut mutated = sealed;
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    SealedPage::open::<TestBody>(&mutated).is_none(),
                    "flip at byte {pos} bit {bit} must fail open"
                );
            }
        }
    }

    #[test]
    fn wrong_slice_length_and_wrong_type_size_fail_open() {
        let body = sample_body();
        let sealed = SealedPage::seal_to_bytes(&body);

        assert!(SealedPage::open::<TestBody>(&[]).is_none());
        assert!(SealedPage::open::<TestBody>(&sealed[..PAGE_SIZE - 1]).is_none());

        let mut extended = sealed.to_vec();
        extended.push(0);
        assert!(SealedPage::open::<TestBody>(&extended).is_none());

        assert!(SealedPage::open::<[u8; 64]>(&sealed).is_none());
        assert!(SealedPage::open::<[u8; PAGE_SIZE]>(&sealed).is_none());
    }

    #[test]
    fn all_zeros_fails_open() {
        let zeros = [0u8; PAGE_SIZE];
        assert!(SealedPage::open::<TestBody>(&zeros).is_none());
    }

    #[test]
    fn page_role_from_u8_roundtrip() {
        for role in [
            PageRole::Config,
            PageRole::IntentHeader,
            PageRole::IntentBitmap,
            PageRole::RebuildState,
        ] {
            assert_eq!(PageRole::from_u8(role as u8), Some(role));
        }
        assert_eq!(PageRole::from_u8(0), None);
        assert_eq!(PageRole::from_u8(5), None);
        assert_eq!(PageRole::from_u8(255), None);
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ParsedTestBody {
        epoch: u64,
    }

    impl SealedRecord for ParsedTestBody {
        type Wire = TestBody;
        type Context<'a> = ();
        const ROLE: PageRole = PageRole::IntentHeader;

        fn parse_wire(wire: &TestBody, _ctx: ()) -> Option<Self> {
            if !check_common_header(wire.magic, wire.version.get(), wire.role, Self::ROLE)
                || !is_all_zero(&wire.pad)
            {
                return None;
            }
            let epoch = wire.epoch.get();
            (epoch > 0).then_some(Self { epoch })
        }
    }

    impl EpochSealedRecord for ParsedTestBody {
        fn epoch(&self) -> u64 {
            self.epoch
        }
    }

    #[test]
    fn is_all_zero_and_sealed_record_reject_malformed_fields() {
        assert!(is_all_zero(&[]));
        assert!(is_all_zero(&[0u8; 32]));
        assert!(!is_all_zero(&[0, 0, 1, 0]));

        let body = sample_body();
        let sealed = SealedPage::seal_to_bytes(&body);
        let parsed = ParsedTestBody::decode_page(&sealed, ()).expect("valid record");
        assert_eq!(parsed.epoch(), 42);

        // Validly-sealed page with non-zero reserved pad must fail parse_wire.
        let mut bad_pad = body;
        bad_pad.pad[1] = 1;
        let bad_sealed = SealedPage::seal_to_bytes(&bad_pad);
        assert!(SealedPage::open::<TestBody>(&bad_sealed).is_some());
        assert_eq!(ParsedTestBody::decode_page(&bad_sealed, ()), None);

        // Wrong role must fail parse_wire.
        let mut bad_role = body;
        bad_role.role = PageRole::Config as u8;
        assert_eq!(
            ParsedTestBody::decode_page(&SealedPage::seal_to_bytes(&bad_role), ()),
            None
        );

        // Zero epoch must fail parse_wire.
        let mut zero_ep = body;
        zero_ep.epoch = U64::new(0);
        assert_eq!(
            ParsedTestBody::decode_page(&SealedPage::seal_to_bytes(&zero_ep), ()),
            None
        );
    }
}
