//! Fast fuzz smoke for the default host suite: a handful of small-config
//! seeds must pass, across them every phase kind must have run at least once,
//! AND every fault/oracle liveness counter must have tripped at least once
//! (the harness exercises — and its oracle actually judges — what it claims).

use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};

fn accumulate(agg: &mut FuzzSummary, sum: FuzzSummary) {
    *agg += sum;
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
fn fuzz_shapes_smoke_seeds_pass() {
    let mut cfg = FuzzConfig::shapes();
    // Keep default host test latency fast while covering all extreme array
    // shapes, mixed atomic units, and every offline topology mutation.
    cfg.phases = 6;
    cfg.lanes_per_epoch = 12;
    let mut agg = FuzzSummary::default();
    for k in 0..32u64 {
        let seed = 0x54A9_0000 + k;
        accumulate(
            &mut agg,
            fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}")),
        );
    }
    eprintln!("fuzz_shapes_smoke aggregate: {agg:?}");

    assert!(
        agg.shape_mixed_au > 0,
        "shapes: mixed atomic_unit never ran"
    );
    assert!(agg.shape_single_data > 0, "shapes: N=1 shape never ran");
    assert!(
        agg.shape_wide_multipage > 0,
        "shapes: wide N=10..=12 multi-page intent shape never ran"
    );
    assert!(agg.shape_triple_parity > 0, "shapes: P=3 shape never ran");
    assert!(
        agg.shape_extreme_ragged > 0,
        "shapes: extreme ragged skew shape never ran"
    );
    assert!(
        agg.shape_tiny_subregion > 0,
        "shapes: tiny sub-region shape never ran"
    );
    assert!(
        agg.multi_victim_degraded_crashes > 0,
        "shapes: multi-victim degraded crash never ran"
    );
    assert!(
        agg.beyond_tolerance_recoveries > 0,
        "shapes: beyond-tolerance recovery never ran"
    );

    assert!(agg.topology_phases > 0, "shapes: topology_phase never ran");
    assert!(agg.topo_add_data > 0, "shapes: topo_add_data never ran");
    assert!(
        agg.topo_pcover_grew > 0,
        "shapes: topo add_data never raised pcover"
    );
    assert!(
        agg.topo_remove_data > 0,
        "shapes: topo_remove_data never ran"
    );
    assert!(
        agg.topo_remove_parity > 0,
        "shapes: topo_remove_parity never ran"
    );
    assert!(agg.topo_add_parity > 0, "shapes: topo_add_parity never ran");
    assert!(
        agg.topo_larger_spare > 0,
        "shapes: topo_larger_spare never ran"
    );
}

#[test]
fn fuzz_chaos_smoke_seeds_pass() {
    let mut cfg = FuzzConfig::chaos();
    // Keep default host test latency fast while still covering all chaos arms,
    // new SimDev v2 physics faults, topology mutations, and mixed atomic units.
    cfg.phases = 8;
    cfg.lanes_per_epoch = 12;
    let mut agg = FuzzSummary::default();
    for k in 0..24u64 {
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
    assert!(
        agg.phantom_write_fires > 0,
        "chaos: PhantomWrite never fired"
    );
    assert!(
        agg.misdirected_write_fires > 0,
        "chaos: MisdirectedWrite never fired"
    );
    assert!(
        agg.reordered_cache_cuts > 0,
        "chaos: ReorderedCache power cut never ran"
    );
    assert!(
        agg.phantom_misdirected_scrubs > 0,
        "chaos: phantom/misdirected blast-radius scrub never ran"
    );
    assert!(
        agg.markov_storms > 0,
        "chaos: MarkovFaultModel storm never ran"
    );
    assert!(
        agg.extreme_straggler_runs > 0,
        "chaos: extreme straggler run never ran"
    );
    assert!(
        agg.overlapping_lane_runs > 0,
        "chaos: overlapping wide-lane run never ran"
    );
    assert!(
        agg.chained_cascades > 0,
        "chaos: chained failure cascade never ran"
    );
    assert!(agg.topology_phases > 0, "chaos: topology_phase never ran");
    assert!(agg.topo_add_data > 0, "chaos: topo_add_data never ran");
    assert!(
        agg.topo_pcover_grew > 0,
        "chaos: topo add_data never raised pcover"
    );
    assert!(
        agg.topo_remove_data > 0,
        "chaos: topo_remove_data never ran"
    );
    assert!(
        agg.topo_remove_parity > 0,
        "chaos: topo_remove_parity never ran"
    );
    assert!(agg.topo_add_parity > 0, "chaos: topo_add_parity never ran");
    assert!(
        agg.topo_larger_spare > 0,
        "chaos: topo_larger_spare never ran"
    );
    assert!(agg.shape_mixed_au > 0, "chaos: mixed atomic_unit never ran");
}

#[test]
fn parity_fuzz_smoke() {
    use ferraid_sim::parity_fuzz::{ParityFuzzSummary, fuzz_parity_one};

    let mut agg = ParityFuzzSummary::default();
    for k in 0..256u64 {
        let seed = 0x9A81_7400 + k;
        agg += fuzz_parity_one(seed, 8).unwrap_or_else(|f| panic!("{f}"));
    }
    eprintln!("parity_fuzz_smoke aggregate: {agg:?}");

    assert!(agg.inputs == 256 * 8);
    assert!(agg.topologies > 0);
    assert!(agg.high_slot_topologies > 0);
    assert!(agg.max_data_disks == 255);
    assert!(agg.zero_len_inputs > 0);
    assert!(agg.encode_ops > 0);
    assert!(agg.verify_ops > 0);
    assert!(agg.verify_flip_ops > 0);
    assert!(agg.encode_delta_ops > 0);
    assert!(agg.apply_delta_ops > 0);
    assert!(agg.reconstruct_ops > 0);
    assert!(agg.over_tolerance_ops > 0);
    assert!(agg.adversarial_ops > 0);
}
