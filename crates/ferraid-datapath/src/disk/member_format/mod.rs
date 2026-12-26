//! Member-disk formatting primitives: the ONE place the crash-safety-critical
//! formatting sequence exists, shared by every path that stamps, probes,
//! prepares, or wipes a member disk — offline `create`
//! (`ferraid_control::admin::pool_create`), offline `add`/`remove`/`wipe`
//! (`ferraid_control::admin::pool_admin`), daemon boot
//! ([`crate::coordinator::boot`]), and live replace
//! ([`crate::coordinator::replace`]).
//!
//! # The ordering invariant
//!
//! **A parity disk's intent log must read ALL-DIRTY, durably, BEFORE any
//! config commit that could make its parity content stale is durable.**
//! Two pairings fall out of it, and each has exactly one home in this module:
//!
//! - **Create implies mark-all-dirty.** [`format_parity_intent`] welds
//!   `IntentLog::create` and durable `mark_dirty(0..region_count)` together so
//!   no caller can format a log and forget the marks.
//! - **Stale-log check on open.** [`open_parity_intent`] validates array UUID,
//!   region geometry, and `parity_epoch` against `expected` so no open path can
//!   silently trust a stale intent bitmap.
//!
//! # Slice / GPT encapsulation boundary
//!
//! All UEFI GPT layout planning, reading, writing, and partition-table reread
//! (`BLKRRPART`) for member disks live behind the high-level operations in
//! this module ([`plan_gpt_member`], [`commit_gpt_member`],
//! [`probe_zero_touch_member`], [`find_member_gpt_layout`],
//! [`prepare_spare_disk`], and [`wipe_member_slices_locked`]) so callers outside `disk/`
//! never import GPT internals directly.

mod gpt_member;
mod intent;
mod spare;
#[cfg(test)]
mod tests;
mod wipe;

use anyhow::Result;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole};

use crate::disk::device::fill_random_bytes;
use crate::disk::gpt::DEFAULT_META_PARTITION_BYTES;
pub use crate::disk::gpt::NotAdoptableError;

pub use gpt_member::{
    FormattedMember, PlannedGptMember, ZeroTouchMember, commit_gpt_member, plan_gpt_member,
    probe_zero_touch_member, select_single_adoptable_payload,
};
#[cfg(any(test, feature = "test-utils"))]
pub use gpt_member::{MemberGptLayout, find_member_gpt_layout};
pub use intent::{
    ensure_external_intent_file, format_host_intent_file, format_parity_intent, intent_params,
    intent_params_with_epoch, open_parity_intent,
};
pub use spare::{PreparedSpareLayout, SparePrepSpec, prepare_spare_disk};
pub use wipe::{WipeScope, wipe_member_slices_locked};

/// Tail reservation policy (`(has_config, reserve_tail_bytes)`) for a fresh
/// disk of `role` under `placement`.
pub fn placement_tail_policy(placement: ConfigPlacement, role: MemberRole) -> (bool, u64) {
    match placement {
        ConfigPlacement::All => (true, DEFAULT_META_PARTITION_BYTES),
        ConfigPlacement::Parity => (role == MemberRole::Parity, DEFAULT_META_PARTITION_BYTES),
        ConfigPlacement::Host => (false, 0),
    }
}

/// Generate a fresh RFC 4122 v4 / variant 1 128-bit [`Guid`] from `getrandom(2)`
/// (identity generation lives in the daemon/engine only; `ferraid-core` stays
/// sim-pure).
pub fn generate_guid() -> Result<Guid> {
    let mut bytes = [0u8; 16];
    fill_random_bytes(&mut bytes)?;
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    Ok(Guid(bytes))
}
