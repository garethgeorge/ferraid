//! Harness validation: with `canary-stale-parity-epoch` compiled in
//! (`ArrayMeta::fence_absent_parity_for_rw_degraded` skips bumping
//! `parity_epoch` and `IntentParams::matches_expected` ignores epoch), the
//! default array fuzzer (`FuzzProfile::Standard`) MUST catch it.
#![cfg(feature = "canary-stale-parity-epoch")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_stale_parity_epoch_is_caught() {
    assert_array_fuzzer_catches_canary("canary-stale-parity-epoch", 64, "stale parity replug");
}
