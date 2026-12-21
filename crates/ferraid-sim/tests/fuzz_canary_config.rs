//! Harness validation: with `canary-config-reuse-seqno` compiled in
//! (`ConfigMirror::update_reporting_failed` reuses `committed + 1` instead of
//! allocating from `next_seqno`), the default 2PC config fuzzer
//! (`FuzzProfile::Standard`) MUST catch `Diverged`.
#![cfg(feature = "canary-config-reuse-seqno")]

use ferraid_sim::config_2pc_fuzz::assert_2pc_fuzzer_catches_canary;

#[test]
fn canary_config_reuse_seqno_is_caught() {
    assert_2pc_fuzzer_catches_canary(
        "canary-config-reuse-seqno",
        200,
        "has divergent content across replicas",
    );
}
