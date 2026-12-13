//! Fast fuzz smoke for the default host suite: a handful of small-config
//! seeds must pass, across them every phase kind must have run at least once,
//! AND every fault/oracle liveness counter must have tripped at least once
//! (the harness exercises — and its oracle actually judges — what it claims).

use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};

fn accumulate(agg: &mut FuzzSummary, sum: FuzzSummary) {
    agg.crashes += sum.crashes;
    agg.corruptions += sum.corruptions;
    agg.fail_rebuilds += sum.fail_rebuilds;
    agg.workloads += sum.workloads;
    agg.faults += sum.faults;
    agg.transient_eio_fires += sum.transient_eio_fires;
    agg.fatal_eio_fires += sum.fatal_eio_fires;
    agg.drop_write_fires += sum.drop_write_fires;
    agg.delay_fires += sum.delay_fires;
    agg.demote_committed += sum.demote_committed;
    agg.committed_nonempty += sum.committed_nonempty;
    agg.cut_in_flight += sum.cut_in_flight;
    agg.workload_scrubs += sum.workload_scrubs;
    agg.degraded_crashes += sum.degraded_crashes;
    agg.degraded_reads_raced += sum.degraded_reads_raced;
    agg.clear_idle_runs += sum.clear_idle_runs;
    agg.clear_idle_cleared += sum.clear_idle_cleared;
    agg.clear_idle_zero_dwell += sum.clear_idle_zero_dwell;
    agg.absent_degraded_crashes += sum.absent_degraded_crashes;
    agg.multi_victim_degraded_crashes += sum.multi_victim_degraded_crashes;
    agg.failed_data_eio_recoveries += sum.failed_data_eio_recoveries;
    agg.beyond_tolerance_recoveries += sum.beyond_tolerance_recoveries;
    agg.chaos_phases += sum.chaos_phases;
}

#[test]
fn fuzz_smoke_seeds_pass() {
    let cfg = FuzzConfig::small();
    // A modestly larger seed set than the phase-coverage minimum: every
    // liveness counter below needs a specific (weighted) fault/degraded arm to
    // be picked AND actually fire / land mid-flight, so a few dozen small runs
    // make every one reliably non-zero while staying fast.
    let mut agg = FuzzSummary::default();
    for k in 0..48u64 {
        let seed = 0xF422_0000 + k;
        accumulate(
            &mut agg,
            fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}")),
        );
    }
    eprintln!("fuzz_smoke aggregate: {agg:?}");

    // Every phase kind ran.
    assert!(agg.crashes > 0, "no crash phases ran");
    assert!(agg.corruptions > 0, "no corruption phases ran");
    assert!(agg.fail_rebuilds > 0, "no fail/rebuild phases ran");
    assert!(agg.workloads > 0, "no workload phases ran");
    assert!(agg.faults > 0, "no fault-injection phases ran");

    // Every fault kind actually fired end-to-end through ArrayCore.
    assert!(
        agg.transient_eio_fires > 0,
        "transient-EIO fault never fired"
    );
    assert!(agg.fatal_eio_fires > 0, "fatal-EIO fault never fired");
    assert!(agg.drop_write_fires > 0, "drop-write fault never fired");
    assert!(agg.delay_fires > 0, "delay fault never fired");

    // The crash oracle was actually exercised in each of its modes.
    assert!(agg.demote_committed > 0, "committed set never demoted");
    assert!(
        agg.committed_nonempty > 0,
        "committed set never non-empty (exact-read-back oracle unexercised)"
    );
    assert!(agg.cut_in_flight > 0, "no power cut ever landed mid-flight");

    // The workload phase's concurrent-scrub sub-branch actually ran to
    // completion (it is a seeded ~25% draw and could otherwise die silently).
    assert!(
        agg.workload_scrubs > 0,
        "no workload phase ever ran a concurrent scrub"
    );

    // The degraded-window crash phase ran in all modes: data-victim racing
    // reads, Absent stand-in reconstruction, P>=2 multi-victim, present-Failed
    // data bad-sector recovery, and >P unrecoverable-granule accounting.
    assert!(agg.degraded_crashes > 0, "no degraded-crash phases ran");
    assert!(
        agg.degraded_reads_raced > 0,
        "no degraded read ever raced the surviving writers"
    );
    assert!(
        agg.absent_degraded_crashes > 0,
        "no Absent degraded-crash phase ran"
    );
    assert!(
        agg.multi_victim_degraded_crashes > 0,
        "no P>=2 multi-victim degraded-crash phase ran"
    );
    assert!(
        agg.failed_data_eio_recoveries > 0,
        "no present-Failed data bad-sector recovery ran"
    );
    assert!(
        agg.beyond_tolerance_recoveries > 0,
        "no >P beyond-tolerance recovery check ran"
    );

    // Concurrent `clear_idle` (both dwell > 0 and dwell == 0) ran and cleared
    // dirty regions before cuts.
    assert!(agg.clear_idle_runs > 0, "clear_idle never ran");
    assert!(
        agg.clear_idle_cleared > 0,
        "clear_idle never cleared any dirty region"
    );
    assert!(
        agg.clear_idle_zero_dwell > 0,
        "clear_idle never exercised dwell == 0"
    );
}

#[test]
fn fuzz_chaos_smoke_seeds_pass() {
    let mut cfg = FuzzConfig::chaos();
    // Keep default host test latency fast while still covering all chaos arms.
    cfg.phases = 6;
    cfg.lanes_per_epoch = 12;
    let mut agg = FuzzSummary::default();
    for k in 0..16u64 {
        let seed = 0xC4A0_0000 + k;
        accumulate(
            &mut agg,
            fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}")),
        );
    }
    eprintln!("fuzz_chaos_smoke aggregate: {agg:?}");

    assert!(agg.chaos_phases > 0, "no chaos phases ran");
    assert!(agg.clear_idle_runs > 0, "chaos: clear_idle never ran");
    assert!(
        agg.clear_idle_zero_dwell > 0,
        "chaos: clear_idle dwell == 0 never ran"
    );
    assert!(
        agg.transient_eio_fires > 0,
        "chaos: transient-EIO never fired"
    );
    assert!(agg.delay_fires > 0, "chaos: delay never fired");
}
