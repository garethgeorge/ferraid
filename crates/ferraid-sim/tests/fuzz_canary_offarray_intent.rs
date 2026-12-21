//! Harness validation: with `canary-offarray-fail-parity-on-intent-eio`
//! compiled in (`ParityDiskManager::classify_intent_result` falsely fails a
//! healthy parity disk on an external intent IO error), the default array
//! fuzzer (`FuzzProfile::Standard`) MUST catch it.
#![cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]

use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

#[test]
fn canary_offarray_fail_parity_on_intent_eio_is_caught() {
    assert_array_fuzzer_catches_canary(
        "canary-offarray-fail-parity-on-intent-eio",
        64,
        "falsely failed Parity(0)",
    );
}
