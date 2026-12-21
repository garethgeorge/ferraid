//! Continuous fuzz runner: iterate seeds through `array` (`fuzz_one`),
//! `config-2pc` (`fuzz_config_2pc_one`), `parsers` (`fuzz_parsers_one`),
//! `parity` (`fuzz_parity_one`), `sim-bytes` (`fuzz_sim_bytes_one`), or `all`,
//! stopping on the first failure with a reproducible seed. Wall-clock and OS
//! entropy live HERE (the bin), never inside the deterministic library modules.
//!
//! Usage:
//!   ferraid-fuzz [--suite array|config-2pc|parsers|parity|sim-bytes|all] [--seed 0xHEX]
//!                [--iters N] [--duration SECS]
//!                [--profile smoke|standard|deep]

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ferraid_sim::config_2pc_fuzz::{Config2pcSummary, fuzz_config_2pc_one};
use ferraid_sim::fuzz::{Failure, FuzzConfig, FuzzProfile, FuzzSummary, fuzz_one};
use ferraid_sim::parity_fuzz::{ParityFuzzSummary, fuzz_parity_one};
use ferraid_sim::parser_fuzz::{ParserFuzzSummary, fuzz_parsers_one};
use ferraid_sim::sim_fuzz::fuzz_sim_bytes_one;

const DEFAULT_ITERS: u64 = 200;
const PARSER_ROUNDS_PER_ITER: usize = 16;
const PARITY_ROUNDS_PER_ITER: usize = 16;
const SIM_BYTES_ROUNDS_PER_ITER: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Suite {
    Array,
    Config2pc,
    Parsers,
    Parity,
    SimBytes,
    All,
}

impl Suite {
    fn parse(s: &str) -> Self {
        match s {
            "array" => Suite::Array,
            "config-2pc" => Suite::Config2pc,
            "parsers" => Suite::Parsers,
            "parity" => Suite::Parity,
            "sim-bytes" => Suite::SimBytes,
            "all" => Suite::All,
            other => {
                eprintln!(
                    "unknown suite '{other}' (expected array|config-2pc|parsers|parity|sim-bytes|all)"
                );
                std::process::exit(2);
            }
        }
    }

    fn includes_array(self) -> bool {
        matches!(self, Suite::Array | Suite::All)
    }

    fn includes_config_2pc(self) -> bool {
        matches!(self, Suite::Config2pc | Suite::All)
    }

    fn includes_parsers(self) -> bool {
        matches!(self, Suite::Parsers | Suite::All)
    }

    fn includes_parity(self) -> bool {
        matches!(self, Suite::Parity | Suite::All)
    }

    fn includes_sim_bytes(self) -> bool {
        matches!(self, Suite::SimBytes | Suite::All)
    }
}

fn print_usage() {
    println!(
        "\
ferraid-fuzz — continuous host-native deterministic fuzzer

USAGE:
    ferraid-fuzz [OPTIONS]

OPTIONS:
    --suite <SUITE>      Fuzz suite: array (default), config-2pc, parsers, parity, sim-bytes, all
    --seed <0xHEX>       Pin starting master seed (hexadecimal)
    --iters <N>          Iterations to run (default: {DEFAULT_ITERS}; 0 = run until Ctrl-C or failure)
    --duration <SECS>    Run continuously until SECS seconds elapse
    --profile <PROFILE>  Fuzz profile tier: smoke, standard (default), deep
    --emit-seeds <DIR>   Write compact deterministic host fuzz seeds into DIR/<target>/ and exit
    -h, --help           Print this help message and exit"
    );
}

use ferraid_sim::seed::splitmix64;

fn fresh_entropy_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let nanos_lo = nanos as u64;
    let nanos_hi = (nanos >> 64) as u64;
    let pid = std::process::id() as u64;
    let rs_hash = RandomState::new().build_hasher().finish();
    splitmix64(nanos_lo ^ nanos_hi.rotate_left(17) ^ pid.rotate_left(31) ^ rs_hash)
}

fn fail_and_exit(f: &Failure) -> ! {
    eprintln!("{f}");
    std::process::exit(1);
}

fn main() {
    let mut seed: Option<u64> = None;
    let mut iters_arg: Option<u64> = None;
    let mut duration: Option<Duration> = None;
    let mut profile = FuzzProfile::Standard;
    let mut suite = Suite::Array;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--seed" => {
                let v = args.next().expect("--seed VALUE");
                let v = v
                    .strip_prefix("0x")
                    .or_else(|| v.strip_prefix("0X"))
                    .unwrap_or(&v);
                seed = Some(u64::from_str_radix(v, 16).expect("hex seed"));
            }
            "--iters" => {
                iters_arg = Some(args.next().expect("--iters N").parse().expect("number"));
            }
            "--duration" => {
                let raw = args.next().expect("--duration SECS");
                let secs: f64 = raw.parse().expect("seconds");
                assert!(
                    secs.is_finite() && secs >= 0.0,
                    "--duration must be non-negative"
                );
                duration = Some(Duration::from_secs_f64(secs));
            }
            "--suite" => {
                let v = args.next().expect("--suite SUITE");
                suite = Suite::parse(&v);
            }
            "--emit-seeds" => {
                let dir = args.next().expect("--emit-seeds DIR");
                let count = ferraid_sim::parser_fuzz::emit_host_seeds(std::path::Path::new(&dir))
                    .expect("emit host fuzz seeds");
                println!("emitted {count} host fuzz seed files into {dir}");
                std::process::exit(0);
            }
            "--profile" => {
                let v = args.next().expect("--profile NAME");
                profile = v.parse::<FuzzProfile>().unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            other => panic!("unknown arg {other}"),
        }
    }
    let cfg = FuzzConfig::from_profile(profile);

    let max_iters: Option<u64> = match (iters_arg, duration) {
        (Some(0), _) => None,
        (Some(n), _) => Some(n),
        (None, Some(_)) => None,
        (None, None) => Some(DEFAULT_ITERS),
    };

    let base = seed.unwrap_or_else(fresh_entropy_seed);
    let started = Instant::now();
    let progress_every: u64 = match suite {
        Suite::Parsers | Suite::Parity => 250,
        Suite::Config2pc | Suite::SimBytes => 100,
        Suite::Array | Suite::All => 25,
    };

    let mut array_agg = FuzzSummary::default();
    let mut c2pc_agg = Config2pcSummary::default();
    let mut parser_agg = ParserFuzzSummary::default();
    let mut parity_agg = ParityFuzzSummary::default();
    let mut sim_bytes_inputs: u64 = 0;

    let mut i: u64 = 0;
    loop {
        if let Some(limit) = max_iters
            && i >= limit
        {
            break;
        }
        if let Some(dur) = duration
            && started.elapsed() >= dur
        {
            break;
        }

        let s = base.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));

        if suite.includes_array() {
            match fuzz_one(s, &cfg) {
                Ok(sum) => array_agg += sum,
                Err(f) => fail_and_exit(&f.with_profile(Some(profile))),
            }
        }
        if suite.includes_config_2pc() {
            match fuzz_config_2pc_one(s, profile) {
                Ok(sum) => c2pc_agg += sum,
                Err(f) => fail_and_exit(&f.with_profile(Some(profile))),
            }
        }
        if suite.includes_parsers() {
            match fuzz_parsers_one(s, PARSER_ROUNDS_PER_ITER) {
                Ok(sum) => parser_agg += sum,
                Err(f) => fail_and_exit(&f.with_profile(Some(profile))),
            }
        }
        if suite.includes_parity() {
            match fuzz_parity_one(s, PARITY_ROUNDS_PER_ITER) {
                Ok(sum) => parity_agg += sum,
                Err(f) => fail_and_exit(&f.with_profile(Some(profile))),
            }
        }
        if suite.includes_sim_bytes() {
            match fuzz_sim_bytes_one(s, SIM_BYTES_ROUNDS_PER_ITER) {
                Ok(n) => sim_bytes_inputs += n,
                Err(f) => fail_and_exit(&f.with_profile(Some(profile))),
            }
        }

        i += 1;
        if i.is_multiple_of(progress_every) {
            if let Some(limit) = max_iters {
                eprintln!("[{i}/{limit}] ok (last seed {s:#x})");
            } else {
                eprintln!(
                    "[{i} iters, {:.1}s] ok (last seed {s:#x})",
                    started.elapsed().as_secs_f64()
                );
            }
        }
    }

    let elapsed = started.elapsed().as_secs_f64();

    if suite.includes_array() {
        println!("fuzz PASS: {i} seeds in {elapsed:.1}s — {array_agg}");
    }

    if suite.includes_config_2pc() {
        println!("config-2pc PASS ({profile}): {i} seeds in {elapsed:.1}s — {c2pc_agg}");
    }

    if suite.includes_parsers() {
        println!("parsers PASS: {i} seeds in {elapsed:.1}s — {parser_agg}");
    }

    if suite.includes_parity() {
        println!("parity PASS: {i} seeds in {elapsed:.1}s — {parity_agg}");
    }

    if suite.includes_sim_bytes() {
        println!("sim-bytes PASS: {i} seeds in {elapsed:.1}s — inputs {sim_bytes_inputs}");
    }
}
