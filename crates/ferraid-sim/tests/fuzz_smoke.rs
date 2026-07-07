//! Fast fuzz smoke for the default host suite: a handful of small-config
//! seeds must pass, across them every phase kind must have run at least once,
//! AND every fault/oracle liveness counter must have tripped at least once
//! (the harness exercises — and its oracle actually judges — what it claims).

use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};

#[test]
fn fuzz_smoke_seeds_pass() {
    let cfg = FuzzConfig::small();
    // A modestly larger seed set than the phase-coverage minimum: the seven
    // liveness counters below each need a specific (weighted) fault kind to be
    // picked AND to actually fire / land mid-flight, so a few dozen small runs
    // are needed to make every one of them reliably non-zero while staying well
    // under ~10s.
    let mut agg = FuzzSummary::default();
    let mut fire = |sum: FuzzSummary| {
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
    };
    for k in 0..48u64 {
        let seed = 0xF422_0000 + k;
        fire(fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}")));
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

    // The degraded-window crash phase ran, and its data-victim arm actually
    // raced degraded reads of the failed vdev against the surviving writers
    // (the reconstruct-vs-RMW stripe-lock hazard was genuinely exercised).
    assert!(agg.degraded_crashes > 0, "no degraded-crash phases ran");
    assert!(
        agg.degraded_reads_raced > 0,
        "no degraded read ever raced the surviving writers"
    );
}
