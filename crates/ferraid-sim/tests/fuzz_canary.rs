//! Harness validation: with `canary-skip-intent` compiled in (the write path
//! no longer durably marks intent regions before writing), the default array
//! fuzzer (`FuzzProfile::Standard`) MUST catch a write hole quickly.
#![cfg(feature = "canary-skip-intent")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_write_hole_is_caught() {
    assert_array_fuzzer_catches_canary("canary-skip-intent", 200, "write hole");
}
