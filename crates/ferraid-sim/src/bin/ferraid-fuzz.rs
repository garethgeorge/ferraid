//! Fuzz runner: iterate seeds through `fuzz_one`, stop on the first failure
//! with a reproducible seed. Wall-clock and OS entropy live HERE (the bin),
//! never inside the deterministic harness.
//!
//! Usage: ferraid-fuzz [--seed 0xHEX] [--iters N] [--config small|default|adversarial]

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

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
    // Phase tallies.
    let mut totals = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    // Fault/oracle liveness tallies (G7): transient-eio, fatal-eio, drop-write,
    // delay fires; demote_committed, committed-nonempty, cut-in-flight,
    // workload-scrubs, degraded-reads-raced.
    let mut live = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for i in 0..iters {
        let s = base.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        match fuzz_one(s, &cfg) {
            Ok(sum) => {
                totals.0 += sum.crashes as u64;
                totals.1 += sum.corruptions as u64;
                totals.2 += sum.fail_rebuilds as u64;
                totals.3 += sum.workloads as u64;
                totals.4 += sum.faults as u64;
                totals.5 += sum.degraded_crashes as u64;
                live.0 += sum.transient_eio_fires;
                live.1 += sum.fatal_eio_fires;
                live.2 += sum.drop_write_fires;
                live.3 += sum.delay_fires;
                live.4 += sum.demote_committed as u64;
                live.5 += sum.committed_nonempty as u64;
                live.6 += sum.cut_in_flight as u64;
                live.7 += sum.workload_scrubs as u64;
                live.8 += sum.degraded_reads_raced;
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
        "fuzz PASS: {iters} seeds in {:.1}s — {} crash phases, {} corruptions, {} fail/rebuilds, {} workloads, {} fault phases, {} degraded crashes",
        started.elapsed().as_secs_f64(),
        totals.0,
        totals.1,
        totals.2,
        totals.3,
        totals.4,
        totals.5
    );
    println!(
        "  liveness — fault fires: transient-eio {}, fatal-eio {}, drop-write {}, delay {}; demote-committed {}, committed-nonempty {}, cut-in-flight {}, workload-scrubs {}, degraded-reads-raced {}",
        live.0, live.1, live.2, live.3, live.4, live.5, live.6, live.7, live.8
    );
}
