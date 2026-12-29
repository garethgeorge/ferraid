//! Zero-unsafe v2 self-verifying variable-length frame container backed by
//! `zerocopy` and streaming `XXH3-128`.
//!
//! Every persistent v2 metadata record shares one universal 32-byte header
//! ([`SealedHeader`]):
//!
//! ```text
//! [0..8)                  magic:       *b"FERRAID\0"
//! [8..10)                 version:     u16 LE (2)
//! [10..11)                role:        u8 (PageRole)
//! [11..12)                pad:         u8 (must be 0)
//! [12..16)                payload_len: u32 LE (exact payload byte length)
//! [16..32)                checksum:    [u8; 16] (streaming XXH3-128 over
//!                                      header[0..16] || payload[0..payload_len])
//! [32..32 + payload_len)  payload:     record bytes (CBOR or raw zerocopy)
//! ```
//!
//! Two framing modes share the exact same header and checksum rules:
//! - **Unpadded host POSIX files** ([`SealedFrame::encode_bytes`] /
//!   [`SealedFrame::decode_bytes`]): exact `32 + payload_len` bytes.
//! - **4 KiB-aligned block-device slots** ([`SealedFrame::encode_into_aligned`] /
//!   [`SealedFrame::encode_to_aligned`] / [`SealedFrame::decode_aligned`]):
//!   zero-padded to `align_up(32 + payload_len, 4096)`. On decode, all padding
//!   bytes `[32 + payload_len .. aligned_len)` MUST be zero so any bit flip
//!   anywhere in the written pages fails closed.

use core::fmt;
use core::mem::{align_of, offset_of, size_of};

use xxhash_rust::xxh3::Xxh3;
use zerocopy::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::blockdev::AlignedBuf;

/// Page size and block-device frame alignment unit, in bytes (4 KiB).
pub const PAGE_SIZE: usize = 4096;

/// Exact byte length of [`SealedHeader`].
pub const SEALED_HEADER_LEN: usize = 32;

/// Magic bytes identifying all v2 [`SealedFrame`] records (`FERRAID\0`).
pub const FORMAT_MAGIC: [u8; 8] = *b"FERRAID\0";

/// Format version stamped in all v2 [`SealedHeader`]s.
pub const FORMAT_VERSION: u16 = 2;

/// Discriminant identifying the typed record carried inside a [`SealedFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageRole {
    /// Mirrored pool configuration slot (`Config`).
    Config = 1,
    /// Write-intent-log header slot (`IntentHeader`).
    IntentHeader = 2,
    /// Write-intent-log raw bitmap slot (`IntentBitmap`).
    IntentBitmap = 3,
    /// Host-side unified task checkpoints (`checkpoints.state`).
    TaskCheckpoints = 4,
}

impl PageRole {
    /// Decode a wire role discriminant (`1..=4`).
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Config),
            2 => Some(Self::IntentHeader),
            3 => Some(Self::IntentBitmap),
            4 => Some(Self::TaskCheckpoints),
            _ => None,
        }
    }
}

/// Universal 32-byte v2 frame header prefixed to every persistent record.
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SealedHeader {
    pub magic: [u8; 8],
    pub version: U16,
    pub role: u8,
    pub pad: u8,
    pub payload_len: U32,
    pub checksum: [u8; 16],
}

const _: () = assert!(size_of::<SealedHeader>() == SEALED_HEADER_LEN);
const _: () = assert!(align_of::<SealedHeader>() == 1);
const _: () = assert!(offset_of!(SealedHeader, magic) == 0);
const _: () = assert!(offset_of!(SealedHeader, version) == 8);
const _: () = assert!(offset_of!(SealedHeader, role) == 10);
const _: () = assert!(offset_of!(SealedHeader, pad) == 11);
const _: () = assert!(offset_of!(SealedHeader, payload_len) == 12);
const _: () = assert!(offset_of!(SealedHeader, checksum) == 16);

/// Returns `true` iff every byte in `bytes` is `0`.
#[inline]
pub fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

/// Specific reason a [`SealedFrame`] failed framing, authentication, or payload
/// decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError<E> {
    /// Header magic did not match [`FORMAT_MAGIC`].
    BadMagic,
    /// Header version did not match [`FORMAT_VERSION`].
    UnsupportedVersion(u16),
    /// Header role did not match the expected [`PageRole`].
    BadRole(u8),
    /// Reserved header `pad` byte at offset `11` was non-zero.
    NonZeroPad,
    /// Header `payload_len` exceeded `MAX_SLOT_BYTES - SEALED_HEADER_LEN`.
    PayloadTooLarge(u32),
    /// Input buffer was shorter than the frame's required byte length.
    Truncated,
    /// Streaming XXH3-128 checksum over `header[0..16] || payload` did not match.
    ChecksumMismatch,
    /// Trailing zero-padding bytes were non-zero, or extra bytes followed the frame.
    NonZeroPadding,
    /// Inner record codec/validation error.
    Payload(E),
}

impl<E: fmt::Display> fmt::Display for FrameError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::BadMagic => f.write_str("bad sealed frame magic"),
            FrameError::UnsupportedVersion(v) => {
                write!(f, "unsupported sealed frame version: {v}")
            }
            FrameError::BadRole(r) => write!(f, "unexpected sealed frame role: {r}"),
            FrameError::NonZeroPad => f.write_str("non-zero sealed header pad byte"),
            FrameError::PayloadTooLarge(n) => {
                write!(f, "sealed frame payload_len {n} exceeds slot limit")
            }
            FrameError::Truncated => f.write_str("truncated sealed frame"),
            FrameError::ChecksumMismatch => f.write_str("sealed frame XXH3-128 checksum mismatch"),
            FrameError::NonZeroPadding => {
                f.write_str("non-zero or unexpected trailing padding bytes in sealed frame")
            }
            FrameError::Payload(e) => write!(f, "{e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for FrameError<E> {}

/// Unified encode/decode contract for every persistent v2 [`SealedFrame`]
/// record (either via [`crate::format::cbor::CborSchema`] or raw `zerocopy`).
pub trait PayloadCodec: Sized {
    /// Caller-supplied validation context (e.g. `Option<PoolGuid>`,
    /// `Option<u64>`, `[u8; 16]`, or `()`).
    type Context: Copy;
    /// Domain or serialization error returned by payload decode/encode.
    type Error;

    /// Expected [`PageRole`] discriminant for this record type.
    const ROLE: PageRole;
    /// Maximum allowed total frame size (including the 32-byte header), in bytes.
    /// For block-device A/B slots this equals the slot stride (a multiple of
    /// [`PAGE_SIZE`]).
    const MAX_SLOT_BYTES: usize;

    /// Strictly decode and validate `payload` under `ctx`.
    fn decode_payload(payload: &[u8], ctx: Self::Context) -> Result<Self, Self::Error>;

    /// Encode `self` into `dst`, returning the exact byte length written.
    fn encode_payload_into(&self, dst: &mut [u8]) -> Result<usize, Self::Error>;
}

/// Extension of [`PayloadCodec`] for records stored in an A/B slot pair
/// ([`crate::format::ab_slot::AbSlot`]) that carry a strictly positive
/// monotonic `epoch` (`>= 1`) used to select the newest valid slot.
pub trait EpochPayload: PayloadCodec {
    /// Strictly positive monotonic A/B slot epoch (`>= 1`) of this already
    /// validated record.
    fn epoch(&self) -> u64;
}

/// Compute streaming XXH3-128 over `header_prefix[0..16] || payload`.
#[inline]
fn compute_checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 16] {
    debug_assert_eq!(header_prefix.len(), 16);
    let mut hasher = Xxh3::new();
    hasher.update(header_prefix);
    hasher.update(payload);
    hasher.digest128().to_le_bytes()
}

/// Stamp `SealedHeader` at `&mut frame[..SEALED_HEADER_LEN]` using payload
/// bytes already written into `frame[SEALED_HEADER_LEN..SEALED_HEADER_LEN + payload_len]`.
fn stamp_header(frame: &mut [u8], role: PageRole, payload_len: usize) {
    let payload_len_u32 = u32::try_from(payload_len).expect("payload_len fits in u32");
    let mut hdr = SealedHeader {
        magic: FORMAT_MAGIC,
        version: U16::new(FORMAT_VERSION),
        role: role as u8,
        pad: 0,
        payload_len: U32::new(payload_len_u32),
        checksum: [0u8; 16],
    };
    let payload = &frame[SEALED_HEADER_LEN..SEALED_HEADER_LEN + payload_len];
    hdr.checksum = compute_checksum(&hdr.as_bytes()[..16], payload);
    frame[..SEALED_HEADER_LEN].copy_from_slice(hdr.as_bytes());
}

/// Test helper: wrap arbitrary raw `payload` bytes in a validly-signed unpadded
/// v2 [`SealedFrame`] for `role`.
#[cfg(test)]
pub(crate) fn seal_raw_bytes(role: PageRole, payload: &[u8]) -> Vec<u8> {
    let total = SEALED_HEADER_LEN + payload.len();
    let mut buf = vec![0u8; total];
    buf[SEALED_HEADER_LEN..total].copy_from_slice(payload);
    stamp_header(&mut buf, role, payload.len());
    buf
}

/// Test helper: wrap arbitrary raw `payload` bytes in a validly-signed 4 KiB-
/// aligned, zero-padded v2 [`SealedFrame`] for `role`.
#[cfg(test)]
pub(crate) fn seal_raw_aligned(role: PageRole, payload: &[u8]) -> Vec<u8> {
    let total = SEALED_HEADER_LEN + payload.len();
    let aligned = total.next_multiple_of(PAGE_SIZE);
    let mut buf = vec![0u8; aligned];
    buf[SEALED_HEADER_LEN..total].copy_from_slice(payload);
    stamp_header(&mut buf, role, payload.len());
    buf
}

/// Codec for variable-length v2 `[SealedHeader (32 B) | payload | optional zero pad]`
/// frames.
pub struct SealedFrame;

impl SealedFrame {
    /// Compute the 4 KiB-aligned frame size for `payload_len` bytes of payload,
    /// returning `None` on overflow.
    pub const fn aligned_len(payload_len: usize) -> Option<usize> {
        match SEALED_HEADER_LEN.checked_add(payload_len) {
            Some(total) => total.checked_next_multiple_of(PAGE_SIZE),
            None => None,
        }
    }

    /// Pre-check the 32-byte [`SealedHeader`] at the start of `buf` (e.g. Page 0
    /// of an A/B slot) without verifying the checksum or payload.
    ///
    /// Enforces `magic == FORMAT_MAGIC`, `version == FORMAT_VERSION`,
    /// `role == R::ROLE`, `pad == 0`, and
    /// `payload_len <= R::MAX_SLOT_BYTES - SEALED_HEADER_LEN`, returning
    /// `payload_len` on success.
    pub fn inspect_header<R: PayloadCodec>(buf: &[u8]) -> Result<usize, FrameError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= SEALED_HEADER_LEN);
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        if buf.len() < SEALED_HEADER_LEN {
            return Err(FrameError::Truncated);
        }
        let hdr = SealedHeader::ref_from_bytes(&buf[..SEALED_HEADER_LEN])
            .expect("32-byte align-1 SealedHeader");
        if hdr.magic != FORMAT_MAGIC {
            return Err(FrameError::BadMagic);
        }
        let ver = hdr.version.get();
        if ver != FORMAT_VERSION {
            return Err(FrameError::UnsupportedVersion(ver));
        }
        if hdr.role != R::ROLE as u8 {
            return Err(FrameError::BadRole(hdr.role));
        }
        if hdr.pad != 0 {
            return Err(FrameError::NonZeroPad);
        }
        let payload_len_u32 = hdr.payload_len.get();
        let max_payload = R::MAX_SLOT_BYTES - SEALED_HEADER_LEN;
        if (payload_len_u32 as usize) > max_payload {
            return Err(FrameError::PayloadTooLarge(payload_len_u32));
        }
        Ok(payload_len_u32 as usize)
    }

    /// Encode `val` into an unpadded byte vector of exact length
    /// `32 + payload_len` (for host POSIX files such as `checkpoints.state`).
    pub fn encode_bytes<R: PayloadCodec>(val: &R) -> Result<Vec<u8>, FrameError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= SEALED_HEADER_LEN);
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        let max_payload = R::MAX_SLOT_BYTES - SEALED_HEADER_LEN;
        let mut buf = vec![0u8; R::MAX_SLOT_BYTES];
        let payload_len = val
            .encode_payload_into(&mut buf[SEALED_HEADER_LEN..])
            .map_err(FrameError::Payload)?;
        if payload_len > max_payload {
            return Err(FrameError::PayloadTooLarge(
                payload_len.try_into().unwrap_or(u32::MAX),
            ));
        }
        let total = SEALED_HEADER_LEN + payload_len;
        stamp_header(&mut buf[..total], R::ROLE, payload_len);
        buf.truncate(total);
        buf.shrink_to_fit();
        Ok(buf)
    }

    /// Authenticate and decode an unpadded frame of exact length
    /// `32 + payload_len`.
    pub fn decode_bytes<R: PayloadCodec>(
        buf: &[u8],
        ctx: R::Context,
    ) -> Result<R, FrameError<R::Error>> {
        let payload_len = Self::inspect_header::<R>(buf)?;
        let total = SEALED_HEADER_LEN + payload_len;
        if buf.len() < total {
            return Err(FrameError::Truncated);
        }
        if buf.len() > total {
            return Err(FrameError::NonZeroPadding);
        }
        let expected = compute_checksum(&buf[..16], &buf[SEALED_HEADER_LEN..total]);
        if expected != buf[16..SEALED_HEADER_LEN] {
            return Err(FrameError::ChecksumMismatch);
        }
        R::decode_payload(&buf[SEALED_HEADER_LEN..total], ctx).map_err(FrameError::Payload)
    }

    /// Encode `val` into a 4 KiB-aligned destination slice `dst`, zero-padding
    /// `[32 + payload_len .. aligned_len)` and stamping [`SealedHeader`] +
    /// XXH3-128 checksum. Returns `aligned_len` (a non-zero multiple of
    /// [`PAGE_SIZE`]).
    ///
    /// Performs zero heap allocations when `R::encode_payload_into` is
    /// allocation-free (e.g. `IntentHeader` and `IntentBitmap` into a pooled
    /// 4 KiB [`AlignedBuf`]).
    pub fn encode_into_aligned<R: PayloadCodec>(
        val: &R,
        dst: &mut [u8],
    ) -> Result<usize, FrameError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= PAGE_SIZE && R::MAX_SLOT_BYTES.is_multiple_of(PAGE_SIZE));
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        Self::encode_into_aligned_with(R::ROLE, R::MAX_SLOT_BYTES, dst, |payload_dst| {
            val.encode_payload_into(payload_dst)
        })
    }

    /// Internal helper shared by [`Self::encode_into_aligned`] and borrowed
    /// write-only encoders (e.g. multi-replica config commits).
    pub(crate) fn encode_into_aligned_with<E>(
        role: PageRole,
        max_slot_bytes: usize,
        dst: &mut [u8],
        encode_payload: impl FnOnce(&mut [u8]) -> Result<usize, E>,
    ) -> Result<usize, FrameError<E>> {
        debug_assert!(max_slot_bytes >= PAGE_SIZE && max_slot_bytes.is_multiple_of(PAGE_SIZE));
        debug_assert!(max_slot_bytes <= u32::MAX as usize);
        if dst.len() < PAGE_SIZE || !dst.len().is_multiple_of(PAGE_SIZE) {
            return Err(FrameError::Truncated);
        }
        let max_end = dst.len().min(max_slot_bytes);
        let max_payload = max_slot_bytes - SEALED_HEADER_LEN;
        let payload_len =
            encode_payload(&mut dst[SEALED_HEADER_LEN..max_end]).map_err(FrameError::Payload)?;
        if payload_len > max_payload {
            return Err(FrameError::PayloadTooLarge(
                payload_len.try_into().unwrap_or(u32::MAX),
            ));
        }
        let total = SEALED_HEADER_LEN + payload_len;
        let aligned_len = total.next_multiple_of(PAGE_SIZE);
        if aligned_len > dst.len() {
            return Err(FrameError::Truncated);
        }
        dst[total..aligned_len].fill(0);
        stamp_header(&mut dst[..aligned_len], role, payload_len);
        Ok(aligned_len)
    }

    /// Encode `val` into a freshly allocated 4 KiB-aligned [`AlignedBuf`] whose
    /// visible length equals `align_up(32 + payload_len, 4096)`.
    pub fn encode_to_aligned<R: PayloadCodec>(val: &R) -> Result<AlignedBuf, FrameError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= PAGE_SIZE && R::MAX_SLOT_BYTES.is_multiple_of(PAGE_SIZE));
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        let mut buf = AlignedBuf::new(R::MAX_SLOT_BYTES);
        let aligned_len = Self::encode_into_aligned(val, buf.as_mut_slice())?;
        buf.set_len(aligned_len);
        Ok(buf)
    }

    /// Authenticate and decode a 4 KiB-aligned, zero-padded frame of exact
    /// length `align_up(32 + payload_len, 4096)`.
    pub fn decode_aligned<R: PayloadCodec>(
        buf: &[u8],
        ctx: R::Context,
    ) -> Result<R, FrameError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= PAGE_SIZE && R::MAX_SLOT_BYTES.is_multiple_of(PAGE_SIZE));
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        let payload_len = Self::inspect_header::<R>(buf)?;
        let total = SEALED_HEADER_LEN + payload_len;
        let aligned_len = total.next_multiple_of(PAGE_SIZE);
        if buf.len() < aligned_len {
            return Err(FrameError::Truncated);
        }
        if buf.len() > aligned_len {
            return Err(FrameError::NonZeroPadding);
        }
        let expected = compute_checksum(&buf[..16], &buf[SEALED_HEADER_LEN..total]);
        if expected != buf[16..SEALED_HEADER_LEN] {
            return Err(FrameError::ChecksumMismatch);
        }
        if !is_all_zero(&buf[total..aligned_len]) {
            return Err(FrameError::NonZeroPadding);
        }
        R::decode_payload(&buf[SEALED_HEADER_LEN..total], ctx).map_err(FrameError::Payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RawTestRecord {
        epoch: u64,
        data: Vec<u8>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RawTestErr {
        TooShort,
        BufferTooSmall,
    }

    impl fmt::Display for RawTestErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                RawTestErr::TooShort => f.write_str("raw test record too short"),
                RawTestErr::BufferTooSmall => f.write_str("destination buffer too small"),
            }
        }
    }

    impl PayloadCodec for RawTestRecord {
        type Context = ();
        type Error = RawTestErr;
        const ROLE: PageRole = PageRole::Config;
        const MAX_SLOT_BYTES: usize = 2 * PAGE_SIZE;

        fn decode_payload(payload: &[u8], _ctx: ()) -> Result<Self, Self::Error> {
            if payload.len() < 8 {
                return Err(RawTestErr::TooShort);
            }
            let epoch = u64::from_le_bytes(payload[..8].try_into().unwrap());
            Ok(Self {
                epoch,
                data: payload[8..].to_vec(),
            })
        }

        fn encode_payload_into(&self, dst: &mut [u8]) -> Result<usize, Self::Error> {
            let need = 8 + self.data.len();
            if dst.len() < need {
                return Err(RawTestErr::BufferTooSmall);
            }
            dst[..8].copy_from_slice(&self.epoch.to_le_bytes());
            dst[8..need].copy_from_slice(&self.data);
            Ok(need)
        }
    }

    impl EpochPayload for RawTestRecord {
        fn epoch(&self) -> u64 {
            self.epoch
        }
    }

    fn sample_record(data_len: usize) -> RawTestRecord {
        let data = (0..data_len)
            .map(|i| (i.wrapping_mul(17).wrapping_add(3)) as u8)
            .collect();
        RawTestRecord { epoch: 42, data }
    }

    #[test]
    fn constants_header_layout_and_page_role() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(SEALED_HEADER_LEN, 32);
        assert_eq!(&FORMAT_MAGIC, b"FERRAID\0");
        assert_eq!(FORMAT_VERSION, 2);
        assert_eq!(size_of::<SealedHeader>(), 32);
        assert_eq!(align_of::<SealedHeader>(), 1);
        assert_eq!(offset_of!(SealedHeader, magic), 0);
        assert_eq!(offset_of!(SealedHeader, version), 8);
        assert_eq!(offset_of!(SealedHeader, role), 10);
        assert_eq!(offset_of!(SealedHeader, pad), 11);
        assert_eq!(offset_of!(SealedHeader, payload_len), 12);
        assert_eq!(offset_of!(SealedHeader, checksum), 16);

        assert_eq!(PageRole::from_u8(1), Some(PageRole::Config));
        assert_eq!(PageRole::from_u8(2), Some(PageRole::IntentHeader));
        assert_eq!(PageRole::from_u8(3), Some(PageRole::IntentBitmap));
        assert_eq!(PageRole::from_u8(4), Some(PageRole::TaskCheckpoints));
        assert_eq!(PageRole::from_u8(0), None);
        assert_eq!(PageRole::from_u8(5), None);
        assert_eq!(PageRole::from_u8(255), None);
    }

    #[test]
    fn roundtrip_unpadded_and_aligned_single_and_multi_page() {
        // 1-page payload
        let small = sample_record(100);
        let unpadded = SealedFrame::encode_bytes(&small).unwrap();
        assert_eq!(unpadded.len(), SEALED_HEADER_LEN + 8 + 100);
        assert_eq!(
            SealedFrame::decode_bytes::<RawTestRecord>(&unpadded, ()).unwrap(),
            small
        );

        let aligned = SealedFrame::encode_to_aligned(&small).unwrap();
        assert_eq!(aligned.len(), PAGE_SIZE);
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(aligned.as_slice(), ()).unwrap(),
            small
        );

        let mut into_buf = AlignedBuf::new(2 * PAGE_SIZE);
        into_buf.as_mut_slice().fill(0xEE); // verify zero-padding overwrites stale bytes
        let written = SealedFrame::encode_into_aligned(&small, into_buf.as_mut_slice()).unwrap();
        assert_eq!(written, PAGE_SIZE);
        assert_eq!(&into_buf.as_slice()[..written], aligned.as_slice());

        // 2-page payload
        let multi = sample_record(5000);
        let unpadded_m = SealedFrame::encode_bytes(&multi).unwrap();
        assert_eq!(unpadded_m.len(), SEALED_HEADER_LEN + 8 + 5000);
        assert_eq!(
            SealedFrame::decode_bytes::<RawTestRecord>(&unpadded_m, ()).unwrap(),
            multi
        );

        let aligned_m = SealedFrame::encode_to_aligned(&multi).unwrap();
        assert_eq!(aligned_m.len(), 2 * PAGE_SIZE);
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(aligned_m.as_slice(), ()).unwrap(),
            multi
        );
    }

    #[test]
    fn single_bit_flip_anywhere_in_header_payload_or_padding_fails() {
        // Aligned 1-page frame (covers header + payload + zero-padding tail)
        let rec = sample_record(120);
        let aligned = SealedFrame::encode_to_aligned(&rec).unwrap();
        assert_eq!(aligned.len(), PAGE_SIZE);
        for pos in 0..aligned.len() {
            for bit in 0..8u8 {
                let mut mutated = aligned.as_slice().to_vec();
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    SealedFrame::decode_aligned::<RawTestRecord>(&mutated, ()).is_err(),
                    "aligned flip at byte {pos} bit {bit} must fail"
                );
            }
        }

        // Unpadded frame (covers every byte of header + payload)
        let unpadded = SealedFrame::encode_bytes(&rec).unwrap();
        for pos in 0..unpadded.len() {
            for bit in 0..8u8 {
                let mut mutated = unpadded.clone();
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    SealedFrame::decode_bytes::<RawTestRecord>(&mutated, ()).is_err(),
                    "unpadded flip at byte {pos} bit {bit} must fail"
                );
            }
        }
    }

    #[test]
    fn header_and_framing_error_matrix() {
        let rec = sample_record(64);
        let base_aligned = SealedFrame::encode_to_aligned(&rec)
            .unwrap()
            .as_slice()
            .to_vec();
        let base_unpadded = SealedFrame::encode_bytes(&rec).unwrap();

        // All zeros -> BadMagic
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&[0u8; PAGE_SIZE], ()),
            Err(FrameError::BadMagic)
        );

        // Truncated header -> Truncated
        assert_eq!(
            SealedFrame::inspect_header::<RawTestRecord>(&base_aligned[..31]),
            Err(FrameError::Truncated)
        );

        // Bad magic (including old v1 FERRMD01)
        let mut bad = base_aligned.clone();
        bad[..8].copy_from_slice(b"FERRMD01");
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&bad, ()),
            Err(FrameError::BadMagic)
        );

        // Unsupported version (v1 and v3)
        for bad_ver in [0u16, 1, 3, u16::MAX] {
            let mut bad = base_aligned.clone();
            bad[8..10].copy_from_slice(&bad_ver.to_le_bytes());
            assert_eq!(
                SealedFrame::decode_aligned::<RawTestRecord>(&bad, ()),
                Err(FrameError::UnsupportedVersion(bad_ver))
            );
        }

        // Bad role
        let mut bad = base_aligned.clone();
        bad[10] = PageRole::IntentHeader as u8;
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&bad, ()),
            Err(FrameError::BadRole(PageRole::IntentHeader as u8))
        );

        // Non-zero pad byte (even if checksum were re-signed)
        let mut bad = base_aligned.clone();
        bad[11] = 1;
        let plen = u32::from_le_bytes(bad[12..16].try_into().unwrap()) as usize;
        let csum = compute_checksum(&bad[..16], &bad[32..32 + plen]);
        bad[16..32].copy_from_slice(&csum);
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&bad, ()),
            Err(FrameError::NonZeroPad)
        );

        // PayloadTooLarge (> MAX_SLOT_BYTES - 32)
        let mut bad = base_aligned.clone();
        let too_big = (RawTestRecord::MAX_SLOT_BYTES - SEALED_HEADER_LEN + 1) as u32;
        bad[12..16].copy_from_slice(&too_big.to_le_bytes());
        assert_eq!(
            SealedFrame::inspect_header::<RawTestRecord>(&bad),
            Err(FrameError::PayloadTooLarge(too_big))
        );

        // Truncated aligned & unpadded frames
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&base_aligned[..PAGE_SIZE - 1], ()),
            Err(FrameError::Truncated)
        );
        assert_eq!(
            SealedFrame::decode_bytes::<RawTestRecord>(
                &base_unpadded[..base_unpadded.len() - 1],
                ()
            ),
            Err(FrameError::Truncated)
        );

        // Extra trailing bytes on unpadded and aligned frames
        let mut ext_unpadded = base_unpadded.clone();
        ext_unpadded.push(0);
        assert_eq!(
            SealedFrame::decode_bytes::<RawTestRecord>(&ext_unpadded, ()),
            Err(FrameError::NonZeroPadding)
        );

        let mut ext_aligned = base_aligned.clone();
        ext_aligned.push(0);
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&ext_aligned, ()),
            Err(FrameError::NonZeroPadding)
        );

        // Non-zero byte in aligned zero-padding tail -> NonZeroPadding
        let mut bad_pad = base_aligned.clone();
        bad_pad[PAGE_SIZE - 1] = 0x01;
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&bad_pad, ()),
            Err(FrameError::NonZeroPadding)
        );

        // Payload corruption -> ChecksumMismatch
        let mut bad_payload = base_aligned.clone();
        bad_payload[SEALED_HEADER_LEN + 5] ^= 0x80;
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&bad_payload, ()),
            Err(FrameError::ChecksumMismatch)
        );

        // Validly-sealed frame whose inner payload fails decode_payload -> Payload(err)
        let short_frame = seal_raw_aligned(PageRole::Config, &[1, 2, 3]);
        assert_eq!(
            SealedFrame::decode_aligned::<RawTestRecord>(&short_frame, ()),
            Err(FrameError::Payload(RawTestErr::TooShort))
        );
    }

    #[test]
    fn is_all_zero_checks_slices() {
        assert!(is_all_zero(&[]));
        assert!(is_all_zero(&[0u8; 64]));
        assert!(!is_all_zero(&[0, 0, 1, 0]));
    }
}
