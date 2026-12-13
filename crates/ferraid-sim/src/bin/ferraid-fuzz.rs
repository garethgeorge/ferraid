//! Fuzz runner: iterate seeds through `fuzz_one`, stop on the first failure
//! with a reproducible seed. Wall-clock and OS entropy live HERE (the bin),
//! never inside the deterministic harness.
//!
//! Usage: ferraid-fuzz [--seed 0xHEX] [--iters N] [--config small|default|adversarial|chaos]

use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};

fn main() {
    let mut seed: Option<u64> = None;
    let mut iters: u64 = 200;
    let mut cfg = FuzzConfig::default_cfg();

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => {
                let v = args.next().expect("--seed VALUE");
                let v = v.trim_start_matches("0x");
                seed = Some(u64::from_str_radix(v, 16).expect("hex seed"));
            }
            "--iters" => iters = args.next().expect("--iters N").parse().expect("number"),
            "--config" => {
                cfg = match args.next().expect("--config NAME").as_str() {
                    "small" => FuzzConfig::small(),
                    "default" => FuzzConfig::default_cfg(),
                    "adversarial" => FuzzConfig::adversarial(),
                    "chaos" => FuzzConfig::chaos(),
                    other => panic!("unknown config {other}"),
                }
            }
            other => panic!("unknown arg {other}"),
        }
    }

    let base = seed.unwrap_or_else(|| {
        // Fresh entropy per run unless pinned.
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
    });
    let started = std::time::Instant::now();
    let mut agg = FuzzSummary::default();
    for i in 0..iters {
        let s = base.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        match fuzz_one(s, &cfg) {
            Ok(sum) => {
                agg.crashes += sum.crashes;
                agg.corruptions += sum.corruptions;
                agg.fail_rebuilds += sum.fail_rebuilds;
                agg.workloads += sum.workloads;
                agg.faults += sum.faults;
                agg.degraded_crashes += sum.degraded_crashes;
                agg.chaos_phases += sum.chaos_phases;
                agg.transient_eio_fires += sum.transient_eio_fires;
                agg.fatal_eio_fires += sum.fatal_eio_fires;
                agg.drop_write_fires += sum.drop_write_fires;
                agg.delay_fires += sum.delay_fires;
                agg.demote_committed += sum.demote_committed;
                agg.committed_nonempty += sum.committed_nonempty;
                agg.cut_in_flight += sum.cut_in_flight;
                agg.workload_scrubs += sum.workload_scrubs;
                agg.degraded_reads_raced += sum.degraded_reads_raced;
                agg.clear_idle_runs += sum.clear_idle_runs;
                agg.clear_idle_cleared += sum.clear_idle_cleared;
                agg.clear_idle_zero_dwell += sum.clear_idle_zero_dwell;
                agg.absent_degraded_crashes += sum.absent_degraded_crashes;
                agg.multi_victim_degraded_crashes += sum.multi_victim_degraded_crashes;
                agg.failed_data_eio_recoveries += sum.failed_data_eio_recoveries;
                agg.beyond_tolerance_recoveries += sum.beyond_tolerance_recoveries;
                if (i + 1) % 25 == 0 {
                    eprintln!("[{}/{iters}] ok (last seed {s:#x})", i + 1);
                }
            }
            Err(f) => {
                eprintln!("{f}");
                eprintln!("repro: just fuzz-repro {:#x}", f.seed);
                std::process::exit(1);
            }
        }
    }
    println!(
        "fuzz PASS: {iters} seeds in {:.1}s — {} crash phases, {} corruptions, {} fail/rebuilds, {} workloads, {} fault phases, {} degraded crashes, {} chaos phases",
        started.elapsed().as_secs_f64(),
        agg.crashes,
        agg.corruptions,
        agg.fail_rebuilds,
        agg.workloads,
        agg.faults,
        agg.degraded_crashes,
        agg.chaos_phases
    );
    println!(
        "  liveness — fault fires: transient-eio {}, fatal-eio {}, drop-write {}, delay {}; demote-committed {}, committed-nonempty {}, cut-in-flight {}, workload-scrubs {}, degraded-reads-raced {}; clear-idle runs {} (cleared {}, dwell=0 {}), absent {}, multi-victim {}, failed-data-eio {}, beyond-tolerance {}",
        agg.transient_eio_fires,
        agg.fatal_eio_fires,
        agg.drop_write_fires,
        agg.delay_fires,
        agg.demote_committed,
        agg.committed_nonempty,
        agg.cut_in_flight,
        agg.workload_scrubs,
        agg.degraded_reads_raced,
        agg.clear_idle_runs,
        agg.clear_idle_cleared,
        agg.clear_idle_zero_dwell,
        agg.absent_degraded_crashes,
        agg.multi_victim_degraded_crashes,
        agg.failed_data_eio_recoveries,
        agg.beyond_tolerance_recoveries
    );
}
