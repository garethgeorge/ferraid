//! On-disk and host-side v2 persistence formats (`FERRAID\0`).
//!
//! - [`sealed`] — 32-byte `SealedHeader` framing (`XXH3-128`), `Codec`, `Cbor<T>`, and `SealedFrame`.
//! - [`ab_slot`] — unified contiguous A/B slot state machine (`AbLayout`, `AbSlot`, `Slot`).
//! - [`config_page`] — mirrored pool configuration CBOR schema and offline inspector.

pub mod ab_slot;
pub mod config_page;
pub mod sealed;
