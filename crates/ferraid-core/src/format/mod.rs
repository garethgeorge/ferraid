//! On-disk and host-side v2 persistence formats.
//!
//! All persistent metadata records share [`sealed`] (`SealedFrame`: universal
//! 32-byte `SealedHeader` with streaming `XXH3-128`), paired with [`cbor`]
//! (`CborSchema` over `ciborium` CBOR) and [`ab_slot`] (`AbSlot`) for A/B
//! torn-write protection:
//!
//! - [`sealed`] — zero-unsafe `SealedHeader` / `SealedFrame`, `PayloadCodec` /
//!   `EpochPayload`, `FrameError`, `is_all_zero`, `FORMAT_MAGIC`,
//!   `FORMAT_VERSION`, and `PageRole`.
//! - [`cbor`] — strict `ciborium` CBOR helpers (`encode_into`, `encode_to_vec`,
//!   `decode_exact`, `bytes16`, `opt_bytes16`) and the [`cbor::CborSchema`]
//!   blanket bridge to [`sealed::PayloadCodec`].
//! - [`ab_slot`] — generalized A/B slot reader/writer/epoch-picker supporting
//!   single-page (4 KiB) and multi-page (up to 64 KiB) slots.
//! - [`config_page`] — v2 CBOR `Config` slot codec (`64 KiB` stride),
//!   [`config_page::canonical_meta_hash`], and offline
//!   [`config_page::inspect_config_device`].

pub mod ab_slot;
pub mod cbor;
pub mod config_page;
pub mod sealed;
