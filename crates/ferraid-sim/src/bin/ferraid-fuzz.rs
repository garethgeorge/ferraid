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
    let mut totals = (0u64, 0u64, 0u64, 0u64); // crashes, corruptions, rebuilds, workloads
    for i in 0..iters {
        let s = base.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        match fuzz_one(s, &cfg) {
            Ok(sum) => {
                totals.0 += sum.crashes as u64;
                totals.1 += sum.corruptions as u64;
                totals.2 += sum.fail_rebuilds as u64;
                totals.3 += sum.workloads as u64;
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
        "fuzz PASS: {iters} seeds in {:.1}s — {} crash phases, {} corruptions, {} fail/rebuilds, {} workloads",
        started.elapsed().as_secs_f64(),
        totals.0,
        totals.1,
        totals.2,
        totals.3
    );
}
