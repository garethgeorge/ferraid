//! Strict CBOR encoding/decoding helpers and the [`CborSchema`] bridge to
//! [`PayloadCodec`].
//!
//! All CBOR-backed metadata records in Ferraid use `ciborium` with frozen
//! private `#[serde(deny_unknown_fields)]` wire DTOs, fixed 16-byte CBOR byte
//! strings ([`bytes16`] / [`opt_bytes16`]), zero-allocation slice encoding
//! ([`encode_into`]), and strict trailing-byte rejection ([`decode_exact`]).

use core::fmt;
use std::io::{self, Cursor};

use serde::de::{self, DeserializeOwned, Visitor};
use serde::{Deserializer, Serialize, Serializer};

use crate::format::sealed::{PageRole, PayloadCodec, is_all_zero};

/// Error returned by strict CBOR helpers in [`crate::format::cbor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CborError {
    /// CBOR serialization failed.
    Encode(String),
    /// Destination slice was too small for the CBOR encoding.
    BufferTooSmall,
    /// CBOR deserialization failed (malformed CBOR, type mismatch, unknown field, etc.).
    Decode(String),
    /// Extra trailing bytes remained after decoding the CBOR item.
    TrailingBytes,
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CborError::Encode(msg) => write!(f, "CBOR encode error: {msg}"),
            CborError::BufferTooSmall => f.write_str("CBOR output buffer too small"),
            CborError::Decode(msg) => write!(f, "CBOR decode error: {msg}"),
            CborError::TrailingBytes => f.write_str("trailing bytes after CBOR payload"),
        }
    }
}

impl std::error::Error for CborError {}

/// Zero-allocation `&mut [u8]` writer that tracks buffer exhaustion without
/// allocating an error string.
struct SliceWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflowed: bool,
}

impl io::Write for SliceWriter<'_> {
    #[inline]
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let remaining = self.buf.len() - self.pos;
        if data.len() > remaining {
            self.overflowed = true;
            return Err(io::Error::from(io::ErrorKind::WriteZero));
        }
        self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
        self.pos += data.len();
        Ok(data.len())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Serialize `val` as CBOR directly into `dst` with zero heap allocations,
/// returning the exact byte count written.
///
/// Returns [`CborError::BufferTooSmall`] if `dst` cannot hold the entire CBOR
/// encoding.
pub fn encode_into<T: Serialize>(val: &T, dst: &mut [u8]) -> Result<usize, CborError> {
    let mut writer = SliceWriter {
        buf: dst,
        pos: 0,
        overflowed: false,
    };
    match ciborium::into_writer(val, &mut writer) {
        Ok(()) => Ok(writer.pos),
        Err(_) if writer.overflowed => Err(CborError::BufferTooSmall),
        Err(e) => Err(CborError::Encode(e.to_string())),
    }
}

/// Serialize `val` into a freshly allocated CBOR byte vector.
pub fn encode_to_vec<T: Serialize>(val: &T) -> Result<Vec<u8>, CborError> {
    let mut out = Vec::new();
    ciborium::into_writer(val, &mut out).map_err(|e| CborError::Encode(e.to_string()))?;
    Ok(out)
}

/// Strictly deserialize `T` from `bytes`, rejecting any trailing bytes after
/// the single top-level CBOR item.
pub fn decode_exact<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CborError> {
    let mut cursor = Cursor::new(bytes);
    let val: T =
        ciborium::from_reader(&mut cursor).map_err(|e| CborError::Decode(e.to_string()))?;
    if cursor.position() as usize != bytes.len() {
        return Err(CborError::TrailingBytes);
    }
    Ok(val)
}

/// Serde adapter encoding `[u8; 16]` as a 17-byte CBOR byte string (`bstr(16)`).
///
/// On decode, strictly requires a CBOR byte string of exact length 16 (rejecting
/// text strings, integer arrays, and wrong lengths). All-zero `[0; 16]` is
/// permitted by this adapter (e.g. for `parent_hash` at `seqno == 1`); callers
/// requiring non-zero UUIDs validate them in domain conversion.
pub mod bytes16 {
    use super::*;

    struct Bytes16Visitor;

    impl Visitor<'_> for Bytes16Visitor {
        type Value = [u8; 16];

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a 16-byte CBOR byte string")
        }

        fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            v.try_into()
                .map_err(|_| E::invalid_length(v.len(), &"exactly 16 bytes"))
        }
    }

    pub fn serialize<S: Serializer>(val: &[u8; 16], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(val)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 16], D::Error> {
        deserializer.deserialize_bytes(Bytes16Visitor)
    }
}

/// Serde adapter encoding `Option<[u8; 16]>` as an optional non-zero 16-byte
/// CBOR byte string (`bstr(16)`).
///
/// Intended to be paired with
/// `#[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]`.
/// Accepts omitted keys or explicit CBOR `null` as `None`, and strictly rejects
/// wrong lengths, non-byte-string types, and `Some([0u8; 16])` on decode.
pub mod opt_bytes16 {
    use super::*;

    struct Bytes16Ref<'a>(&'a [u8; 16]);

    impl Serialize for Bytes16Ref<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }

    struct OptBytes16Visitor;

    impl<'de> Visitor<'de> for OptBytes16Visitor {
        type Value = Option<[u8; 16]>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("null or a non-zero 16-byte CBOR byte string")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D: Deserializer<'de>>(
            self,
            deserializer: D,
        ) -> Result<Self::Value, D::Error> {
            let bytes = bytes16::deserialize(deserializer)?;
            if is_all_zero(&bytes) {
                return Err(de::Error::custom(
                    "optional 16-byte identifier must not be all-zero",
                ));
            }
            Ok(Some(bytes))
        }
    }

    pub fn serialize<S: Serializer>(
        val: &Option<[u8; 16]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match val {
            Some(bytes) => serializer.serialize_some(&Bytes16Ref(bytes)),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<[u8; 16]>, D::Error> {
        deserializer.deserialize_option(OptBytes16Visitor)
    }
}

/// Declarative CBOR-backed [`PayloadCodec`] schema.
///
/// Implementors define a frozen private `#[serde(deny_unknown_fields)]` wire
/// DTO (`Wire`) and conversions (`from_wire` / `to_wire`). A blanket
/// `impl<T: CborSchema> PayloadCodec for T` bridges every `CborSchema` into
/// [`crate::format::sealed::SealedFrame`] using [`decode_exact`] and
/// [`encode_into`].
pub trait CborSchema: Sized {
    /// Frozen private serde wire representation.
    type Wire: Serialize + DeserializeOwned;
    /// Caller-supplied validation context.
    type Context: Copy;
    /// Domain or CBOR codec error.
    type Error: From<CborError>;

    /// Expected [`PageRole`] discriminant.
    const ROLE: PageRole;
    /// Maximum total frame size in bytes (including the 32-byte header).
    const MAX_SLOT_BYTES: usize;

    /// Validate and convert a decoded wire DTO into the domain type.
    fn from_wire(wire: Self::Wire, ctx: Self::Context) -> Result<Self, Self::Error>;

    /// Validate and convert the domain type into its canonical wire DTO.
    fn to_wire(&self) -> Result<Self::Wire, Self::Error>;
}

impl<T: CborSchema> PayloadCodec for T {
    type Context = T::Context;
    type Error = T::Error;
    const ROLE: PageRole = T::ROLE;
    const MAX_SLOT_BYTES: usize = T::MAX_SLOT_BYTES;

    fn decode_payload(payload: &[u8], ctx: Self::Context) -> Result<Self, Self::Error> {
        let wire: T::Wire = decode_exact(payload)?;
        T::from_wire(wire, ctx)
    }

    fn encode_payload_into(&self, dst: &mut [u8]) -> Result<usize, Self::Error> {
        let wire = self.to_wire()?;
        Ok(encode_into(&wire, dst)?)
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::format::sealed::{PAGE_SIZE, SealedFrame};

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SampleWire {
        #[serde(with = "bytes16")]
        id: [u8; 16],
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        opt: Option<[u8; 16]>,
        count: u64,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct SampleDomain(SampleWire);

    impl CborSchema for SampleDomain {
        type Wire = SampleWire;
        type Context = ();
        type Error = CborError;
        const ROLE: PageRole = PageRole::Config;
        const MAX_SLOT_BYTES: usize = PAGE_SIZE;

        fn from_wire(wire: Self::Wire, _ctx: ()) -> Result<Self, Self::Error> {
            Ok(Self(wire))
        }

        fn to_wire(&self) -> Result<Self::Wire, Self::Error> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn encode_into_exact_fit_and_buffer_too_small() {
        let val = SampleWire {
            id: [0x11; 16],
            opt: Some([0x22; 16]),
            count: 99,
        };
        let vec = encode_to_vec(&val).unwrap();

        // Exact-size buffer succeeds.
        let mut exact = vec![0u8; vec.len()];
        let written = encode_into(&val, &mut exact).unwrap();
        assert_eq!(written, vec.len());
        assert_eq!(exact, vec);

        // Every shorter buffer fails cleanly with BufferTooSmall.
        for short_len in 0..vec.len() {
            let mut short = vec![0u8; short_len];
            assert_eq!(
                encode_into(&val, &mut short),
                Err(CborError::BufferTooSmall)
            );
        }

        // Larger buffer writes exact prefix without touching remaining bytes.
        let mut large = vec![0xAAu8; vec.len() + 16];
        let written = encode_into(&val, &mut large).unwrap();
        assert_eq!(written, vec.len());
        assert_eq!(&large[..written], vec.as_slice());
        assert!(large[written..].iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn decode_exact_rejects_trailing_bytes_and_truncation() {
        let val = SampleWire {
            id: [0x00; 16], // bytes16 permits all-zero (e.g. parent_hash)
            opt: None,
            count: 7,
        };
        let encoded = encode_to_vec(&val).unwrap();
        assert_eq!(decode_exact::<SampleWire>(&encoded).unwrap(), val);

        // Trailing 0x00, valid CBOR int 0x01, or garbage 0xFF -> TrailingBytes.
        for extra in [vec![0x00], vec![0x01], vec![0xFF], encoded.clone()] {
            let mut with_tail = encoded.clone();
            with_tail.extend_from_slice(&extra);
            assert_eq!(
                decode_exact::<SampleWire>(&with_tail),
                Err(CborError::TrailingBytes)
            );
        }

        // Truncated input -> Decode error.
        for cut in 0..encoded.len() {
            assert!(matches!(
                decode_exact::<SampleWire>(&encoded[..cut]),
                Err(CborError::Decode(_))
            ));
        }
    }

    #[test]
    fn bytes16_and_opt_bytes16_encoding_and_strict_rejections() {
        // Verify CBOR bstr(16) wire encoding (0x50 followed by 16 raw bytes = 17 bytes total).
        #[derive(Serialize)]
        struct OnlyBytes16 {
            #[serde(with = "bytes16")]
            b: [u8; 16],
        }
        let b_enc = encode_to_vec(&OnlyBytes16 { b: [0xAB; 16] }).unwrap();
        // map(1) = 0xA1, text(1) "b" = 0x61 0x62, bstr(16) = 0x50 + 16*0xAB
        let mut expected = vec![0xA1, 0x61, b'b', 0x50];
        expected.extend_from_slice(&[0xAB; 16]);
        assert_eq!(b_enc, expected);

        // opt_bytes16: None omitted, explicit CBOR null accepted, Some round-trips.
        let with_none = SampleWire {
            id: [0x01; 16],
            opt: None,
            count: 1,
        };
        let enc_none = encode_to_vec(&with_none).unwrap();
        assert_eq!(decode_exact::<SampleWire>(&enc_none).unwrap(), with_none);

        // Explicit CBOR null for `opt` decodes to None.
        let explicit_null = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("id".into()),
                ciborium::Value::Bytes(vec![0x01; 16]),
            ),
            (ciborium::Value::Text("opt".into()), ciborium::Value::Null),
            (
                ciborium::Value::Text("count".into()),
                ciborium::Value::Integer(1.into()),
            ),
        ]);
        let enc_null = encode_to_vec(&explicit_null).unwrap();
        assert_eq!(decode_exact::<SampleWire>(&enc_null).unwrap(), with_none);

        // `Some([0u8; 16])` in opt_bytes16 MUST be rejected on decode!
        let opt_zero = SampleWire {
            id: [0x01; 16],
            opt: Some([0x00; 16]),
            count: 1,
        };
        let enc_opt_zero = encode_to_vec(&opt_zero).unwrap();
        assert!(matches!(
            decode_exact::<SampleWire>(&enc_opt_zero),
            Err(CborError::Decode(_))
        ));

        // Wrong lengths (0, 15, 17), text string, and integer array MUST be rejected for both bytes16 and opt_bytes16.
        let bad_values = vec![
            ciborium::Value::Bytes(vec![]),
            ciborium::Value::Bytes(vec![0x11; 15]),
            ciborium::Value::Bytes(vec![0x11; 17]),
            ciborium::Value::Text("1111111111111111".into()),
            ciborium::Value::Array(vec![ciborium::Value::Integer(1.into()); 16]),
            ciborium::Value::Integer(42.into()),
        ];

        for bad in bad_values {
            let bad_id = ciborium::Value::Map(vec![
                (ciborium::Value::Text("id".into()), bad.clone()),
                (
                    ciborium::Value::Text("count".into()),
                    ciborium::Value::Integer(1.into()),
                ),
            ]);
            assert!(
                matches!(
                    decode_exact::<SampleWire>(&encode_to_vec(&bad_id).unwrap()),
                    Err(CborError::Decode(_))
                ),
                "bad bytes16 value {bad:?} must be rejected"
            );

            let bad_opt = ciborium::Value::Map(vec![
                (
                    ciborium::Value::Text("id".into()),
                    ciborium::Value::Bytes(vec![0x01; 16]),
                ),
                (ciborium::Value::Text("opt".into()), bad.clone()),
                (
                    ciborium::Value::Text("count".into()),
                    ciborium::Value::Integer(1.into()),
                ),
            ]);
            assert!(
                matches!(
                    decode_exact::<SampleWire>(&encode_to_vec(&bad_opt).unwrap()),
                    Err(CborError::Decode(_))
                ),
                "bad opt_bytes16 value {bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn cbor_schema_blanket_payload_codec_and_deny_unknown_fields() {
        let dom = SampleDomain(SampleWire {
            id: [0x5A; 16],
            opt: Some([0xA5; 16]),
            count: 123456,
        });
        let aligned = SealedFrame::encode_to_aligned(&dom).unwrap();
        assert_eq!(
            SealedFrame::decode_aligned::<SampleDomain>(aligned.as_slice(), ()).unwrap(),
            dom
        );

        let with_unknown = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("id".into()),
                ciborium::Value::Bytes(vec![0x5A; 16]),
            ),
            (
                ciborium::Value::Text("count".into()),
                ciborium::Value::Integer(1.into()),
            ),
            (
                ciborium::Value::Text("extra_field".into()),
                ciborium::Value::Bool(true),
            ),
        ]);
        let enc_unknown = encode_to_vec(&with_unknown).unwrap();
        assert!(matches!(
            decode_exact::<SampleWire>(&enc_unknown),
            Err(CborError::Decode(_))
        ));
    }
}
