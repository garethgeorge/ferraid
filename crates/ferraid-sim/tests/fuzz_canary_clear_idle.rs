//! Harness validation: with `canary-clear-idle-no-flush` compiled in
//! (`ArrayCore::clear_idle` skips `flush_all_writable()` before clearing dirty
//! intent bits), the default array fuzzer (`FuzzProfile::Standard`) MUST catch
//! the resulting write hole.
#![cfg(feature = "canary-clear-idle-no-flush")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_clear_idle_write_hole_is_caught() {
    assert_array_fuzzer_catches_canary("canary-clear-idle-no-flush", 200, "write hole");
}
