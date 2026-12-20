//! On-disk and host-side persistence formats.
//!
//! All persistent metadata pages use [`sealed`] (`SealedPage`: 4080-byte
//! `zerocopy` body + 16-byte `XXH3-128` trailer) paired with [`ab_pair`]
//! (`AbPair`) for A/B torn-write protection:
//!
//! - [`sealed`] — zero-unsafe `SealedPage` framing, `SealedRecord` / `EpochSealedRecord`, `is_all_zero`, `FORMAT_MAGIC`, `FORMAT_VERSION`, and `PageRole`.
//! - [`ab_pair`] — shared A/B slot reader/writer/epoch-picker (`AbPair::open_parsed`).
//! - [`config_page`] — zero-unsafe 4080-byte `ConfigPage` wire format and offline config inspector.

pub(crate) mod ab_pair;
pub mod config_page;
pub mod sealed;
