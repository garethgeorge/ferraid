//! On-SSD/on-disk persistence formats. Everything is built from
//! self-verifying pages (SVP): 4 KiB pages carrying a header (magic,
//! version, role, array UUID, epoch) and an XXH3-128 trailer over the whole
//! page, so torn or corrupt metadata always fails validation and is never
//! confused with disk-content corruption.
//!
//! - [`svp`] — the self-verifying-page codec (seal/open, header + trailer).

pub mod svp;
