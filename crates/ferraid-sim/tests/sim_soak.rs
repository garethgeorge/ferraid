//! Slow multi-seed simulation soak tests for the unified [`FuzzProfile`] tiers.
//!
//! All tests in this binary are `#[ignore]` so the default `cargo test` loop
//! stays fast. Run them via `just test` or
//! `cargo test --profile test-opt -p ferraid-sim --test sim_soak -- --ignored`.

use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};
use ferraid_sim::{FuzzProfile, sim_test_seed};

fn accumulate(agg: &mut FuzzSummary, sum: FuzzSummary) {
    *agg += sum;
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_smoke_profile_seeds_pass() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Smoke);
    let mut agg = FuzzSummary::default();
    let _seed = sim_test_seed("sim_smoke_profile_seeds_pass");
    const MIN_SEEDS: u64 = 32;
    const MAX_SEEDS: u64 = 128;
    let all_hit = |a: &FuzzSummary| {
        a.crashes > 0
            && a.corruptions > 0
            && a.fail_rebuilds > 0
            && a.workloads > 0
            && a.faults > 0
            && a.chaos_phases > 0
            && a.topology_phases > 0
            && a.transient_eio_fires > 0
            && a.fatal_eio_fires > 0
            && a.drop_write_fires > 0
            && a.delay_fires > 0
            && a.phantom_write_fires > 0
            && a.misdirected_write_fires > 0
            && a.demote_committed > 0
            && a.committed_nonempty > 0
            && a.cut_in_flight > 0
            && a.degraded_crashes > 0
            && a.clear_idle_runs > 0
            && a.clear_idle_cleared > 0
            && a.clear_idle_zero_dwell > 0
            && a.reentrant_polls > 0
            && a.external_intent_faults > 0
            && a.stale_parity_epoch_checks > 0
            && a.multi_reboot_dirty_audits > 0
            && a.flush_eio_faults > 0
            && a.recover_fault_runs > 0
            && a.unaligned_verify_runs > 0
            && a.one_byte_corruptions > 0
    };
    let mut seeds_run = 0u64;
    for k in 0..MAX_SEEDS {
        let seed = _seed.derived(k);
        accumulate(
            &mut agg,
            fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}")),
        );
        seeds_run += 1;
        if seeds_run >= MIN_SEEDS && all_hit(&agg) {
            break;
        }
    }
    eprintln!("fuzz_smoke (Smoke, {seeds_run} seeds) aggregate: {agg:?}");

    // Every phase kind ran.
    assert!(agg.crashes > 0, "no crash phases ran");
    assert!(agg.corruptions > 0, "no corruption phases ran");
    assert!(agg.fail_rebuilds > 0, "no fail/rebuild phases ran");
    assert!(agg.workloads > 0, "no workload phases ran");
    assert!(agg.faults > 0, "no fault-injection phases ran");
    assert!(agg.chaos_phases > 0, "no chaos phases ran");
    assert!(agg.topology_phases > 0, "no topology phases ran");

    // Every fault kind actually fired end-to-end through ArrayCore.
    assert!(
        agg.transient_eio_fires > 0,
        "transient-EIO fault never fired"
    );
    assert!(agg.fatal_eio_fires > 0, "fatal-EIO fault never fired");
    assert!(agg.drop_write_fires > 0, "drop-write fault never fired");
    assert!(agg.delay_fires > 0, "delay fault never fired");
    assert!(agg.phantom_write_fires > 0, "PhantomWrite never fired");
    assert!(
        agg.misdirected_write_fires > 0,
        "MisdirectedWrite never fired"
    );

    // Core crash oracle + F10 + F3 counters.
    assert!(agg.demote_committed > 0, "committed set never demoted");
    assert!(agg.committed_nonempty > 0, "committed set never non-empty");
    assert!(agg.cut_in_flight > 0, "no power cut ever landed mid-flight");
    assert!(agg.degraded_crashes > 0, "no degraded-crash phases ran");
    assert!(agg.clear_idle_runs > 0, "clear_idle never ran");
    assert!(
        agg.clear_idle_cleared > 0,
        "clear_idle never cleared any dirty region"
    );
    assert!(
        agg.clear_idle_zero_dwell > 0,
        "clear_idle never exercised dwell == 0"
    );
    assert!(agg.reentrant_polls > 0, "re-entrant executor never polled");
    assert!(
        agg.external_intent_faults > 0,
        "external intent fault phase never ran"
    );
    assert!(
        agg.stale_parity_epoch_checks > 0,
        "stale parity epoch check never ran"
    );
    assert!(
        agg.multi_reboot_dirty_audits > 0,
        "multi-reboot beyond-tolerance dirty audit never ran"
    );
    assert!(agg.flush_eio_faults > 0, "flush EIO fault never ran");
    assert!(
        agg.recover_fault_runs > 0,
        "recover() fault phase never ran"
    );
    assert!(
        agg.unaligned_verify_runs > 0,
        "unaligned verify_shadow never ran"
    );
    assert!(
        agg.one_byte_corruptions > 0,
        "1-byte parity corruption never ran"
    );
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_standard_profile_liveness_and_shapes() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    const MIN_SEEDS: u64 = 24;
    const MAX_SEEDS: u64 = 64;
    let all_agg_hit = |a: &FuzzSummary| {
        a.shape_mixed_au > 0
            && a.multi_victim_degraded_crashes > 0
            && a.absent_degraded_crashes > 0
            && a.failed_data_eio_recoveries > 0
            && a.beyond_tolerance_recoveries > 0
            && a.topology_phases > 0
            && a.chaos_phases > 0
            && a.phantom_misdirected_scrubs > 0
            && a.markov_storms > 0
            && a.reordered_cache_cuts > 0
            && a.workload_scrubs > 0
            && a.verify_corrupt_runs > 0
            && a.cancelled_jobs > 0
            && a.scrub_cancel_races > 0
            && a.multi_parity_corruptions > 0
            && a.reentrant_polls > 0
    };
    let mut agg = FuzzSummary::default();
    let mut hit_external_intent = 0u64;
    let mut hit_stale_epoch = 0u64;
    let mut hit_multi_reboot_dirty = 0u64;
    let mut hit_clear_idle_cleared = 0u64;
    let mut hit_recover_fault = 0u64;
    let mut hit_unaligned_verify = 0u64;
    let mut hit_degraded_crash = 0u64;
    let mut hit_fault_phase = 0u64;
    let mut hit_corrupt_phase = 0u64;

    let _seed = sim_test_seed("sim_standard_profile_liveness_and_shapes");
    let mut seeds_run = 0u64;
    for k in 0..MAX_SEEDS {
        let seed = _seed.derived(k);
        let sum = fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        if sum.external_intent_faults > 0 {
            hit_external_intent += 1;
        }
        if sum.stale_parity_epoch_checks > 0 {
            hit_stale_epoch += 1;
        }
        if sum.multi_reboot_dirty_audits > 0 {
            hit_multi_reboot_dirty += 1;
        }
        if sum.clear_idle_cleared > 0 {
            hit_clear_idle_cleared += 1;
        }
        if sum.recover_fault_runs > 0 {
            hit_recover_fault += 1;
        }
        if sum.unaligned_verify_runs > 0 {
            hit_unaligned_verify += 1;
        }
        if sum.degraded_crashes > 0 {
            hit_degraded_crash += 1;
        }
        if sum.faults > 0 {
            hit_fault_phase += 1;
        }
        if sum.corruptions > 0 {
            hit_corrupt_phase += 1;
        }
        accumulate(&mut agg, sum);
        seeds_run += 1;
        if seeds_run >= MIN_SEEDS && all_agg_hit(&agg) {
            break;
        }
    }
    eprintln!("fuzz_standard aggregate ({seeds_run} seeds): {agg:?}");

    // >= 25% per-seed trigger rate across canary-target paths in Standard.
    let min_hits = seeds_run.div_ceil(4);
    assert!(
        hit_external_intent >= min_hits,
        "external_intent_faults hit {hit_external_intent}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_stale_epoch >= min_hits,
        "stale_parity_epoch_checks hit {hit_stale_epoch}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_multi_reboot_dirty >= min_hits,
        "multi_reboot_dirty_audits hit {hit_multi_reboot_dirty}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_clear_idle_cleared >= min_hits,
        "clear_idle_cleared hit {hit_clear_idle_cleared}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_recover_fault >= min_hits,
        "recover_fault_runs hit {hit_recover_fault}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_unaligned_verify >= min_hits,
        "unaligned_verify_runs hit {hit_unaligned_verify}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_degraded_crash >= min_hits,
        "degraded_crashes hit {hit_degraded_crash}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_fault_phase >= min_hits,
        "faults hit {hit_fault_phase}/{seeds_run} (< 25%)"
    );
    assert!(
        hit_corrupt_phase >= min_hits,
        "corruptions hit {hit_corrupt_phase}/{seeds_run} (< 25%)"
    );

    // Aggregate shape, chaos, topology, and F10 coverage.
    assert!(agg.shape_mixed_au > 0, "mixed atomic_unit never ran");
    assert!(
        agg.multi_victim_degraded_crashes > 0,
        "multi-victim never ran"
    );
    assert!(
        agg.absent_degraded_crashes > 0,
        "absent degraded crash never ran"
    );
    assert!(
        agg.failed_data_eio_recoveries > 0,
        "failed-data EIO recovery never ran"
    );
    assert!(
        agg.beyond_tolerance_recoveries > 0,
        "beyond-tolerance recovery never ran"
    );
    assert!(agg.topology_phases > 0, "topology_phase never ran");
    assert!(agg.chaos_phases > 0, "chaos_phase never ran");
    assert!(
        agg.phantom_misdirected_scrubs > 0,
        "phantom/misdirected scrub never ran"
    );
    assert!(agg.markov_storms > 0, "markov storm never ran");
    assert!(
        agg.reordered_cache_cuts > 0,
        "reordered cache cut never ran"
    );
    assert!(
        agg.workload_scrubs > 0,
        "concurrent workload scrub never ran"
    );
    assert!(agg.verify_corrupt_runs > 0, "corrupt verify never ran");
    assert!(agg.cancelled_jobs > 0, "cancelled jobs never ran");
    assert!(agg.scrub_cancel_races > 0, "scrub cancel race never ran");
    assert!(
        agg.multi_parity_corruptions > 0,
        "multi-parity corruption never ran"
    );
    assert!(agg.reentrant_polls > 0, "re-entrant executor never polled");
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_clean_canary_seed_range_passes_without_canary_features() {
    use ferraid_sim::config_2pc_fuzz::fuzz_config_2pc_one;

    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    for k in 0..16u64 {
        let seed = 0xCA4A_0000 + k;
        fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("clean canary seed failed (array): {f}"));
        fuzz_config_2pc_one(seed, FuzzProfile::Standard)
            .unwrap_or_else(|f| panic!("clean canary seed failed (config-2pc): {f}"));
    }
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_adversarial_multi_seed_verify_cancel_and_checkpoint_resume() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    let mut agg = FuzzSummary::default();
    let _seed = sim_test_seed("sim_adversarial_multi_seed_verify_cancel_and_checkpoint_resume");
    let all_hit = |a: &FuzzSummary| {
        a.verify_runs > 0
            && a.verify_corrupt_runs > 0
            && a.cancelled_jobs > 0
            && a.cancel_verify_runs > 0
            && a.cancel_scrub_runs > 0
            && a.cancel_rebuild_runs > 0
            && a.multi_crash_checkpoint_resumes > 0
    };
    let mut seeds_run = 0u64;
    for k in 0..48u64 {
        let seed = _seed.derived(k);
        agg += fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        seeds_run += 1;
        if seeds_run >= 12 && all_hit(&agg) {
            break;
        }
    }
    eprintln!("adversarial verify/cancel/checkpoint aggregate ({seeds_run} seeds): {agg:?}");

    assert!(agg.verify_runs > 0, "adversarial: verify_runs never fired");
    assert!(
        agg.verify_corrupt_runs > 0,
        "adversarial: post-corruption read-only verify never fired"
    );
    assert!(
        agg.cancelled_jobs > 0,
        "adversarial: cancelled_jobs never fired"
    );
    assert!(
        agg.cancel_verify_runs > 0,
        "adversarial: cancel_verify never fired"
    );
    assert!(
        agg.cancel_scrub_runs > 0,
        "adversarial: cancel_scrub never fired"
    );
    assert!(
        agg.cancel_rebuild_runs > 0,
        "adversarial: cancel_rebuild never fired"
    );
    assert!(
        agg.multi_crash_checkpoint_resumes > 0,
        "adversarial: multi_crash_checkpoint_resumes never fired"
    );
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_chaos_multi_seed_verify_cancel_and_checkpoint_resume() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    let mut agg = FuzzSummary::default();
    let _seed = sim_test_seed("sim_chaos_multi_seed_verify_cancel_and_checkpoint_resume");
    let all_hit = |a: &FuzzSummary| {
        a.chaos_phases > 0
            && a.verify_runs > 0
            && a.verify_corrupt_runs > 0
            && a.cancelled_jobs > 0
            && a.cancel_verify_runs > 0
            && a.cancel_scrub_runs > 0
            && a.cancel_rebuild_runs > 0
            && a.multi_crash_checkpoint_resumes > 0
    };
    let mut seeds_run = 0u64;
    for k in 0..48u64 {
        let seed = _seed.derived(k);
        agg += fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        seeds_run += 1;
        if seeds_run >= 16 && all_hit(&agg) {
            break;
        }
    }
    eprintln!("chaos verify/cancel/checkpoint aggregate ({seeds_run} seeds): {agg:?}");

    assert!(agg.chaos_phases > 0, "chaos: no chaos phases ran");
    assert!(agg.verify_runs > 0, "chaos: verify_runs never fired");
    assert!(
        agg.verify_corrupt_runs > 0,
        "chaos: post-corruption read-only verify never fired"
    );
    assert!(agg.cancelled_jobs > 0, "chaos: cancelled_jobs never fired");
    assert!(
        agg.cancel_verify_runs > 0,
        "chaos: cancel_verify never fired"
    );
    assert!(agg.cancel_scrub_runs > 0, "chaos: cancel_scrub never fired");
    assert!(
        agg.cancel_rebuild_runs > 0,
        "chaos: cancel_rebuild never fired"
    );
    assert!(
        agg.multi_crash_checkpoint_resumes > 0,
        "chaos: multi_crash_checkpoint_resumes never fired"
    );
}
