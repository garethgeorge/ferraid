//! Harness validation: with `canary-ignore-write-error` compiled in (the RMW
//! write path swallows a failed data write and treats it as acked), the
//! default array fuzzer (`FuzzProfile::Standard`) MUST catch the lost write.
#![cfg(feature = "canary-ignore-write-error")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_swallowed_write_error_is_caught() {
    assert_array_fuzzer_catches_canary("canary-ignore-write-error", 400, "lost (vdev ");
}
