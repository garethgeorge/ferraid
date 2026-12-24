//! Harness validation: each feature-gated canary injects a known bug into
//! production code; the default array or 2PC config fuzzer
//! (`FuzzProfile::Standard`) MUST catch it quickly.
#![cfg(any(
    feature = "canary-skip-intent",
    feature = "canary-ignore-write-error",
    feature = "canary-config-reuse-seqno",
    feature = "canary-2pc-skip-prepare",
    feature = "canary-rebuilding-parity-clear",
    feature = "canary-clear-idle-no-flush",
    feature = "canary-stale-parity-epoch",
    feature = "canary-offarray-fail-parity-on-intent-eio",
))]

/// With `canary-2pc-skip-prepare` compiled in
/// (`ConfigMirror::update_reporting_failed` skips Phase 1 `Tentative` and
/// writes `Committed` directly), the default 2PC config fuzzer
/// (`FuzzProfile::Standard`) MUST catch `Diverged`.
#[cfg(feature = "canary-2pc-skip-prepare")]
#[test]
fn canary_2pc_skip_prepare_is_caught() {
    use ferraid_sim::config_2pc_fuzz::assert_2pc_fuzzer_catches_canary;

    assert_2pc_fuzzer_catches_canary(
        "canary-2pc-skip-prepare",
        200,
        "has divergent content across replicas",
    );
}

/// With `canary-clear-idle-no-flush` compiled in
/// (`ArrayCore::clear_idle` skips `flush_all_writable()` before clearing dirty
/// intent bits), the default array fuzzer (`FuzzProfile::Standard`) MUST catch
/// the resulting write hole.
#[cfg(feature = "canary-clear-idle-no-flush")]
#[test]
fn canary_clear_idle_write_hole_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary("canary-clear-idle-no-flush", 200, "write hole");
}

/// With `canary-config-reuse-seqno` compiled in
/// (`ConfigMirror::update_reporting_failed` reuses `committed + 1` instead of
/// allocating from `next_seqno`), the default 2PC config fuzzer
/// (`FuzzProfile::Standard`) MUST catch `Diverged`.
#[cfg(feature = "canary-config-reuse-seqno")]
#[test]
fn canary_config_reuse_seqno_is_caught() {
    use ferraid_sim::config_2pc_fuzz::assert_2pc_fuzzer_catches_canary;

    assert_2pc_fuzzer_catches_canary(
        "canary-config-reuse-seqno",
        200,
        "has divergent content across replicas",
    );
}

/// With `canary-offarray-fail-parity-on-intent-eio` compiled in
/// (`ParityDiskManager::classify_intent_result` falsely fails a healthy parity
/// disk on an external intent IO error), the default array fuzzer
/// (`FuzzProfile::Standard`) MUST catch it.
#[cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]
#[test]
fn canary_offarray_fail_parity_on_intent_eio_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary(
        "canary-offarray-fail-parity-on-intent-eio",
        64,
        "falsely failed Parity(0)",
    );
}

/// With `canary-rebuilding-parity-clear` compiled in
/// (`ArrayCore::clear_idle` clears dirty bits on a `Rebuilding` parity disk),
/// the default array fuzzer (`FuzzProfile::Standard`) MUST catch the resulting
/// write hole.
#[cfg(feature = "canary-rebuilding-parity-clear")]
#[test]
fn canary_rebuilding_parity_clear_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary("canary-rebuilding-parity-clear", 200, "write hole");
}

/// With `canary-skip-intent` compiled in (the write path no longer durably
/// marks intent regions before writing), the default array fuzzer
/// (`FuzzProfile::Standard`) MUST catch a write hole quickly.
#[cfg(feature = "canary-skip-intent")]
#[test]
fn canary_write_hole_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary("canary-skip-intent", 200, "write hole");
}

/// With `canary-stale-parity-epoch` compiled in
/// (`ArrayMeta::fence_absent_parity_for_rw_degraded` skips bumping
/// `parity_epoch` and `IntentParams::matches_expected` ignores epoch), the
/// default array fuzzer (`FuzzProfile::Standard`) MUST catch it.
#[cfg(feature = "canary-stale-parity-epoch")]
#[test]
fn canary_stale_parity_epoch_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary("canary-stale-parity-epoch", 64, "stale parity replug");
}

/// With `canary-ignore-write-error` compiled in (the RMW write path swallows a
/// failed data write and treats it as acked), the default array fuzzer
/// (`FuzzProfile::Standard`) MUST catch the lost write.
#[cfg(feature = "canary-ignore-write-error")]
#[test]
fn canary_swallowed_write_error_is_caught() {
    use ferraid_sim::fuzz::assert_array_fuzzer_catches_canary;

    assert_array_fuzzer_catches_canary("canary-ignore-write-error", 400, "lost (vdev ");
}
