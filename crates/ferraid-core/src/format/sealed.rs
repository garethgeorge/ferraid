//! Zero-unsafe v2 self-verifying 4 KiB-aligned frame container (`FERRAID\0`).
//!
//! Every persistent v2 record has a 4 KiB-aligned contiguous layout:
//! ```text
//! [0..32)                  SealedHeader (magic, version=2, role, pad=0, payload_len, XXH3-128)
//! [32..32 + payload_len)   payload bytes (CBOR via `Cbor<T>`, or raw zerocopy via `IntentBitmapCodec`)
//! [32 + payload_len..end)  zero padding to a multiple of `PAGE_SIZE` (4096 B)
//! ```
//!
//! `checksum` is `XXH3-128` over `header[0..16] || payload[0..payload_len]` and
//! is verified strictly **before** checking trailing zero padding.

use core::fmt;
use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use std::io;

use xxhash_rust::xxh3::Xxh3;
use zerocopy::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::blockdev::AlignedBuf;

/// Page alignment and minimum frame size in bytes (4 KiB).
pub const PAGE_SIZE: usize = 4096;

/// Exact byte length of [`SealedHeader`].
pub const SEALED_HEADER_LEN: usize = 32;

/// Magic bytes identifying v2 sealed frames (`FERRAID\0`).
pub const FORMAT_MAGIC: [u8; 8] = *b"FERRAID\0";

/// Format version stamped in all v2 [`SealedHeader`]s.
pub const FORMAT_VERSION: u16 = 2;

/// Discriminant identifying the typed record carried inside a sealed frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PageRole {
    /// Mirrored pool configuration (`config.img` & GPT Partition 2).
    Config = 1,
    /// Write-intent-log header page.
    IntentHeader = 2,
    /// Write-intent-log bitmap page.
    IntentBitmap = 3,
    /// Host-side unified task checkpoints + last sweep summary (`checkpoints.state`).
    TaskCheckpoints = 4,
}

/// Universal 32-byte header stamped at offset `0` of every sealed frame.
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

/// Framing or payload codec error returned by [`SealedFrame`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError<E> {
    BadMagic,
    UnsupportedVersion(u16),
    BadRole(u8),
    NonZeroPad,
    PayloadTooLarge(u32),
    Truncated,
    ChecksumMismatch,
    NonZeroPadding,
    Payload(E),
}

impl<E: fmt::Display> fmt::Display for FrameError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("bad sealed frame magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported sealed frame version: {v}"),
            Self::BadRole(r) => write!(f, "unexpected sealed frame role: {r}"),
            Self::NonZeroPad => f.write_str("non-zero reserved header pad byte"),
            Self::PayloadTooLarge(n) => write!(f, "sealed frame payload_len {n} exceeds slot cap"),
            Self::Truncated => f.write_str("sealed frame truncated"),
            Self::ChecksumMismatch => f.write_str("sealed frame checksum mismatch"),
            Self::NonZeroPadding => f.write_str("non-zero trailing page padding"),
            Self::Payload(e) => write!(f, "sealed payload error: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for FrameError<E> {}

/// Compact CBOR codec error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CborError {
    Codec(String),
    TrailingBytes,
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(msg) => f.write_str(msg),
            Self::TrailingBytes => f.write_str("trailing bytes after CBOR document"),
        }
    }
}

impl std::error::Error for CborError {}

/// Single codec trait shared by every persistent v2 record.
pub trait Codec {
    type Value;
    type Error;

    fn encode<W: io::Write>(val: &Self::Value, w: &mut W) -> Result<(), Self::Error>;
    fn decode(payload: &[u8]) -> Result<Self::Value, Self::Error>;
}

/// Default templated serde/CBOR codec (`ciborium`).
pub struct Cbor<T>(PhantomData<T>);

impl<T: serde::Serialize + serde::de::DeserializeOwned> Codec for Cbor<T> {
    type Value = T;
    type Error = CborError;

    fn encode<W: io::Write>(val: &T, w: &mut W) -> Result<(), CborError> {
        ciborium::into_writer(val, w).map_err(|e| CborError::Codec(e.to_string()))
    }

    fn decode(payload: &[u8]) -> Result<T, CborError> {
        let mut cursor = io::Cursor::new(payload);
        let val =
            ciborium::from_reader(&mut cursor).map_err(|e| CborError::Codec(e.to_string()))?;
        if cursor.position() as usize != payload.len() {
            return Err(CborError::TrailingBytes);
        }
        Ok(val)
    }
}

/// Returns `true` iff every byte in `bytes` is `0`.
#[inline]
pub fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

/// 4 KiB-aligned total frame length for `payload_len` payload bytes.
#[inline]
pub(crate) fn aligned_frame_len(payload_len: usize) -> Option<usize> {
    payload_len
        .checked_add(SEALED_HEADER_LEN)?
        .checked_next_multiple_of(PAGE_SIZE)
}

#[inline]
fn compute_checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 16] {
    let mut h = Xxh3::new();
    h.update(header_prefix);
    h.update(payload);
    h.digest128().to_le_bytes()
}

fn stamp_header(role: PageRole, payload_len: usize, dst: &mut [u8]) {
    let mut hdr = SealedHeader {
        magic: FORMAT_MAGIC,
        version: U16::new(FORMAT_VERSION),
        role: role as u8,
        pad: 0,
        payload_len: U32::new(payload_len as u32),
        checksum: [0u8; 16],
    };
    hdr.checksum = compute_checksum(
        &hdr.as_bytes()[..16],
        &dst[SEALED_HEADER_LEN..SEALED_HEADER_LEN + payload_len],
    );
    dst[..SEALED_HEADER_LEN].copy_from_slice(hdr.as_bytes());
}

struct SliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflow: bool,
}

impl<'a> SliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            overflow: false,
        }
    }
}

impl io::Write for SliceWriter<'_> {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        let rem = self.buf.len() - self.pos;
        if src.len() > rem {
            self.overflow = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "sealed frame buffer overflow",
            ));
        }
        self.buf[self.pos..self.pos + src.len()].copy_from_slice(src);
        self.pos += src.len();
        Ok(src.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Framing codec for 4 KiB-aligned v2 [`SealedHeader`] containers.
pub struct SealedFrame;

impl SealedFrame {
    /// Validate header magic/version/role/pad and enforce
    /// `payload_len <= max_slot_bytes - SEALED_HEADER_LEN` strictly before allocation.
    pub fn inspect_header<E>(
        buf: &[u8],
        role: PageRole,
        max_slot_bytes: usize,
    ) -> Result<usize, FrameError<E>> {
        if buf.len() < SEALED_HEADER_LEN {
            return Err(FrameError::Truncated);
        }
        let hdr = SealedHeader::ref_from_bytes(&buf[..SEALED_HEADER_LEN])
            .map_err(|_| FrameError::Truncated)?;
        if hdr.magic != FORMAT_MAGIC {
            return Err(FrameError::BadMagic);
        }
        let ver = hdr.version.get();
        if ver != FORMAT_VERSION {
            return Err(FrameError::UnsupportedVersion(ver));
        }
        if hdr.role != role as u8 {
            return Err(FrameError::BadRole(hdr.role));
        }
        if hdr.pad != 0 {
            return Err(FrameError::NonZeroPad);
        }
        let plen_u32 = hdr.payload_len.get();
        let max_payload = max_slot_bytes
            .saturating_sub(SEALED_HEADER_LEN)
            .min(u32::MAX as usize);
        let plen = usize::try_from(plen_u32).map_err(|_| FrameError::PayloadTooLarge(plen_u32))?;
        if plen > max_payload || aligned_frame_len(plen).is_none_or(|n| n > max_slot_bytes) {
            return Err(FrameError::PayloadTooLarge(plen_u32));
        }
        Ok(plen)
    }

    /// Zero-alloc encode into a pre-sized 4 KiB-aligned `dst` via `SliceWriter`.
    /// Returns the 4 KiB-aligned frame length written inside `dst`.
    pub fn encode_into_aligned<C: Codec>(
        role: PageRole,
        val: &C::Value,
        dst: &mut [u8],
    ) -> Result<usize, FrameError<C::Error>> {
        assert!(dst.len() >= PAGE_SIZE && dst.len().is_multiple_of(PAGE_SIZE));
        let mut sw = SliceWriter::new(&mut dst[SEALED_HEADER_LEN..]);
        let res = C::encode(val, &mut sw);
        if sw.overflow {
            let cap = (dst.len() - SEALED_HEADER_LEN).min(u32::MAX as usize) as u32;
            return Err(FrameError::PayloadTooLarge(cap.saturating_add(1)));
        }
        res.map_err(FrameError::Payload)?;
        let plen = sw.pos;
        if u32::try_from(plen).is_err() {
            return Err(FrameError::PayloadTooLarge(u32::MAX));
        }
        let aligned_len = aligned_frame_len(plen)
            .filter(|&n| n <= dst.len())
            .ok_or(FrameError::PayloadTooLarge(plen as u32))?;
        dst[SEALED_HEADER_LEN + plen..aligned_len].fill(0);
        stamp_header(role, plen, dst);
        Ok(aligned_len)
    }

    /// Seal already-encoded `payload` bytes into a fresh 4 KiB-aligned `AlignedBuf`.
    #[cfg(not(any(test, feature = "test-utils")))]
    pub(crate) fn seal_payload_to_aligned<E>(
        role: PageRole,
        payload: &[u8],
        max_slot_bytes: usize,
    ) -> Result<AlignedBuf, FrameError<E>> {
        Self::seal_payload_to_aligned_inner(role, payload, max_slot_bytes)
    }

    /// Seal already-encoded `payload` bytes into a fresh 4 KiB-aligned `AlignedBuf`.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn seal_payload_to_aligned<E>(
        role: PageRole,
        payload: &[u8],
        max_slot_bytes: usize,
    ) -> Result<AlignedBuf, FrameError<E>> {
        Self::seal_payload_to_aligned_inner(role, payload, max_slot_bytes)
    }

    fn seal_payload_to_aligned_inner<E>(
        role: PageRole,
        payload: &[u8],
        max_slot_bytes: usize,
    ) -> Result<AlignedBuf, FrameError<E>> {
        let max_payload = max_slot_bytes
            .saturating_sub(SEALED_HEADER_LEN)
            .min(u32::MAX as usize);
        if payload.len() > max_payload {
            return Err(FrameError::PayloadTooLarge(
                payload.len().min(u32::MAX as usize) as u32,
            ));
        }
        let aligned_len = aligned_frame_len(payload.len())
            .filter(|&n| n <= max_slot_bytes)
            .ok_or_else(|| {
                FrameError::PayloadTooLarge(payload.len().min(u32::MAX as usize) as u32)
            })?;
        let mut buf = AlignedBuf::new(aligned_len);
        let dst = buf.as_mut_slice();
        dst[SEALED_HEADER_LEN..SEALED_HEADER_LEN + payload.len()].copy_from_slice(payload);
        stamp_header(role, payload.len(), dst);
        Ok(buf)
    }

    /// Variable-length encode into a fresh 4 KiB-aligned `AlignedBuf` (`<= max_slot_bytes`).
    pub fn encode_to_aligned<C: Codec>(
        role: PageRole,
        val: &C::Value,
        max_slot_bytes: usize,
    ) -> Result<AlignedBuf, FrameError<C::Error>> {
        let mut payload = Vec::new();
        C::encode(val, &mut payload).map_err(FrameError::Payload)?;
        Self::seal_payload_to_aligned(role, &payload, max_slot_bytes)
    }

    /// Encode any `Serialize` value as CBOR into a fresh 4 KiB-aligned `AlignedBuf`
    /// (`<= max_slot_bytes`) without requiring `DeserializeOwned`.
    pub(crate) fn encode_cbor_to_aligned<T: serde::Serialize>(
        role: PageRole,
        val: &T,
        max_slot_bytes: usize,
    ) -> Result<AlignedBuf, FrameError<CborError>> {
        let mut payload = Vec::new();
        ciborium::into_writer(val, &mut payload)
            .map_err(|e| FrameError::Payload(CborError::Codec(e.to_string())))?;
        Self::seal_payload_to_aligned(role, &payload, max_slot_bytes)
    }

    /// Authenticate `XXH3-128` over `header[0..16] || payload[0..payload_len]` FIRST,
    /// verify trailing zero-padding `[32 + payload_len..aligned_len)`, then decode.
    pub fn decode_aligned<C: Codec>(
        role: PageRole,
        buf: &[u8],
        max_slot_bytes: usize,
    ) -> Result<C::Value, FrameError<C::Error>> {
        let plen = Self::inspect_header(buf, role, max_slot_bytes)?;
        let aligned_len =
            aligned_frame_len(plen).ok_or(FrameError::PayloadTooLarge(plen as u32))?;
        if buf.len() < aligned_len {
            return Err(FrameError::Truncated);
        }
        let payload = &buf[SEALED_HEADER_LEN..SEALED_HEADER_LEN + plen];
        let expected = compute_checksum(&buf[..16], payload);
        if expected != buf[16..SEALED_HEADER_LEN] {
            return Err(FrameError::ChecksumMismatch);
        }
        if !is_all_zero(&buf[SEALED_HEADER_LEN + plen..aligned_len]) {
            return Err(FrameError::NonZeroPadding);
        }
        C::decode(payload).map_err(FrameError::Payload)
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Sample {
        epoch: u64,
        tag: String,
    }

    #[test]
    fn constants_and_roundtrip_single_and_multipage() {
        assert_eq!(PAGE_SIZE, 4096);
        assert_eq!(SEALED_HEADER_LEN, 32);
        assert_eq!(&FORMAT_MAGIC, b"FERRAID\0");
        assert_eq!(FORMAT_VERSION, 2);

        let small = Sample {
            epoch: 7,
            tag: "ok".into(),
        };
        let buf =
            SealedFrame::encode_to_aligned::<Cbor<Sample>>(PageRole::Config, &small, PAGE_SIZE)
                .unwrap();
        assert_eq!(buf.len(), PAGE_SIZE);
        assert_eq!(
            SealedFrame::decode_aligned::<Cbor<Sample>>(
                PageRole::Config,
                buf.as_slice(),
                PAGE_SIZE
            )
            .unwrap(),
            small
        );

        let mut dst = AlignedBuf::new(PAGE_SIZE);
        let n = SealedFrame::encode_into_aligned::<Cbor<Sample>>(
            PageRole::Config,
            &small,
            dst.as_mut_slice(),
        )
        .unwrap();
        assert_eq!(n, PAGE_SIZE);
        assert_eq!(dst.as_slice(), buf.as_slice());

        // Multi-page roundtrip (> 4 KiB).
        let big = Sample {
            epoch: 99,
            tag: "x".repeat(5000),
        };
        let big_buf =
            SealedFrame::encode_to_aligned::<Cbor<Sample>>(PageRole::Config, &big, 16 * 1024)
                .unwrap();
        assert_eq!(big_buf.len(), 2 * PAGE_SIZE);
        assert_eq!(
            SealedFrame::decode_aligned::<Cbor<Sample>>(
                PageRole::Config,
                big_buf.as_slice(),
                16 * 1024
            )
            .unwrap(),
            big
        );
    }

    #[test]
    fn single_bit_flip_anywhere_fails_with_expected_error() {
        let small = Sample {
            epoch: 42,
            tag: "ferraid".into(),
        };
        let frame = SealedFrame::encode_to_aligned::<Cbor<Sample>>(
            PageRole::IntentHeader,
            &small,
            PAGE_SIZE,
        )
        .unwrap();
        let plen = SealedFrame::inspect_header::<CborError>(
            frame.as_slice(),
            PageRole::IntentHeader,
            PAGE_SIZE,
        )
        .unwrap();

        for pos in 0..PAGE_SIZE {
            let mut mutated = frame.as_slice().to_vec();
            mutated[pos] ^= 0x01;
            let err = SealedFrame::decode_aligned::<Cbor<Sample>>(
                PageRole::IntentHeader,
                &mutated,
                PAGE_SIZE,
            )
            .unwrap_err();
            if pos >= SEALED_HEADER_LEN + plen {
                assert_eq!(err, FrameError::NonZeroPadding, "pos={pos}");
            } else {
                assert_ne!(err, FrameError::NonZeroPadding, "pos={pos}");
            }
        }
    }

    #[test]
    fn header_validation_overflow_and_trailing_cbor_errors() {
        let small = Sample {
            epoch: 1,
            tag: "a".into(),
        };
        let frame =
            SealedFrame::encode_to_aligned::<Cbor<Sample>>(PageRole::Config, &small, PAGE_SIZE)
                .unwrap();

        // Short slice & header field rejections.
        assert_eq!(
            SealedFrame::inspect_header::<CborError>(&[0u8; 16], PageRole::Config, PAGE_SIZE),
            Err(FrameError::Truncated)
        );
        let cases: &[(usize, u8, FrameError<CborError>)] = &[
            (0, b'X', FrameError::BadMagic),
            (8, 99, FrameError::UnsupportedVersion(99)),
            (10, PageRole::IntentHeader as u8, FrameError::BadRole(2)),
            (11, 1, FrameError::NonZeroPad),
        ];
        for &(off, val, ref expect) in cases {
            let mut m = frame.as_slice().to_vec();
            m[off] = val;
            assert_eq!(
                SealedFrame::decode_aligned::<Cbor<Sample>>(PageRole::Config, &m, PAGE_SIZE)
                    .unwrap_err(),
                *expect
            );
        }

        // PayloadTooLarge strictly before decode/alloc & SliceWriter overflow.
        let mut oversized = frame.as_slice().to_vec();
        oversized[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            SealedFrame::inspect_header::<CborError>(&oversized, PageRole::Config, PAGE_SIZE),
            Err(FrameError::PayloadTooLarge(u32::MAX))
        );
        let big = Sample {
            epoch: 2,
            tag: "z".repeat(PAGE_SIZE),
        };
        let mut small_dst = AlignedBuf::new(PAGE_SIZE);
        assert!(matches!(
            SealedFrame::encode_into_aligned::<Cbor<Sample>>(
                PageRole::Config,
                &big,
                small_dst.as_mut_slice(),
            ),
            Err(FrameError::PayloadTooLarge(_))
        ));

        // Trailing CBOR bytes rejected inside payload.
        let mut payload = Vec::new();
        ciborium::into_writer(&small, &mut payload).unwrap();
        payload.push(0x00);
        let trailing_buf = SealedFrame::seal_payload_to_aligned::<CborError>(
            PageRole::Config,
            &payload,
            PAGE_SIZE,
        )
        .unwrap();
        assert_eq!(
            SealedFrame::decode_aligned::<Cbor<Sample>>(
                PageRole::Config,
                trailing_buf.as_slice(),
                PAGE_SIZE,
            ),
            Err(FrameError::Payload(CborError::TrailingBytes))
        );

        // Checksum mismatch takes priority over NonZeroPadding.
        let mut both_bad = frame.as_slice().to_vec();
        both_bad[16] ^= 0xFF;
        both_bad[PAGE_SIZE - 1] = 0xAA;
        assert_eq!(
            SealedFrame::decode_aligned::<Cbor<Sample>>(PageRole::Config, &both_bad, PAGE_SIZE),
            Err(FrameError::ChecksumMismatch)
        );

        // Oversized raw payload rejected strictly before allocation.
        let raw_too_big = vec![0u8; PAGE_SIZE - SEALED_HEADER_LEN + 1];
        assert_eq!(
            SealedFrame::seal_payload_to_aligned::<CborError>(
                PageRole::Config,
                &raw_too_big,
                PAGE_SIZE,
            )
            .unwrap_err(),
            FrameError::PayloadTooLarge(raw_too_big.len() as u32)
        );
        // Tiny max_slot_bytes where aligned_frame_len exceeds max_slot_bytes.
        assert_eq!(
            SealedFrame::seal_payload_to_aligned::<CborError>(PageRole::Config, &[1u8; 4], 16)
                .unwrap_err(),
            FrameError::PayloadTooLarge(4)
        );
    }
}
