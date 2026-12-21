//! Harness validation: with `canary-rebuilding-parity-clear` compiled in
//! (`ArrayCore::clear_idle` clears dirty bits on a `Rebuilding` parity disk),
//! the default array fuzzer (`FuzzProfile::Standard`) MUST catch the resulting
//! write hole.
#![cfg(feature = "canary-rebuilding-parity-clear")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_rebuilding_parity_clear_is_caught() {
    assert_array_fuzzer_catches_canary("canary-rebuilding-parity-clear", 200, "write hole");
}
