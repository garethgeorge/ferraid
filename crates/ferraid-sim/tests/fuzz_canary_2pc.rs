//! Harness validation: with `canary-2pc-skip-prepare` compiled in
//! (`ConfigMirror::update_reporting_failed` skips Phase 1 `Tentative` and
//! writes `Committed` directly), the default 2PC config fuzzer
//! (`FuzzProfile::Standard`) MUST catch `Diverged`.
#![cfg(feature = "canary-2pc-skip-prepare")]

use ferraid_sim::config_2pc_fuzz::assert_2pc_fuzzer_catches_canary;

#[test]
fn canary_2pc_skip_prepare_is_caught() {
    assert_2pc_fuzzer_catches_canary(
        "canary-2pc-skip-prepare",
        200,
        "has divergent content across replicas",
    );
}
