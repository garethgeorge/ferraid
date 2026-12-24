//! Continuous deterministic simulation runner: iterate seeds through `array`
//! (`fuzz_one`), `config-2pc` (`fuzz_config_2pc_one`), `parsers`
//! (`fuzz_parsers_one`), `parity` (`fuzz_parity_one`), `sim-bytes`
//! (`fuzz_sim_bytes_one`), or `all`, stopping on the first failure with a
//! reproducible seed. Wall-clock, OS entropy, and multi-core worker threads
//! live HERE (the CLI binary), never inside the pure deterministic library
//! modules.
//!
//! Usage:
//!   ferraid-sim [--suite array|config-2pc|parsers|parity|sim-bytes|all] [--seed 0xHEX]
//!               [--iters N] [--duration DUR] [--jobs N]
//!               [--profile smoke|standard|deep]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ferraid_core::test_seed::{derive_stream_seed, splitmix64};
use ferraid_sim::config_2pc_fuzz::{Config2pcSummary, fuzz_config_2pc_one};
use ferraid_sim::fuzz::{Failure, FuzzConfig, FuzzProfile, FuzzSummary, fuzz_one};
use ferraid_sim::parity_fuzz::{ParityFuzzSummary, fuzz_parity_one};
use ferraid_sim::parser_fuzz::{ParserFuzzSummary, fuzz_parsers_one};
use ferraid_sim::seed::fresh_entropy_seed;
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

#[derive(Default)]
struct RunAgg {
    iters: u64,
    array: FuzzSummary,
    c2pc: Config2pcSummary,
    parsers: ParserFuzzSummary,
    parity: ParityFuzzSummary,
    sim_bytes_inputs: u64,
}

impl RunAgg {
    fn merge(&mut self, other: RunAgg) {
        self.iters += other.iters;
        self.array += other.array;
        self.c2pc += other.c2pc;
        self.parsers += other.parsers;
        self.parity += other.parity;
        self.sim_bytes_inputs += other.sim_bytes_inputs;
    }
}

struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

fn print_usage() {
    println!(
        "\
ferraid-sim — continuous host-native deterministic simulation runner

USAGE:
    ferraid-sim [OPTIONS]

OPTIONS:
    --suite <SUITE>      Simulation suite: array (default), config-2pc, parsers, parity, sim-bytes, all
    --seed <0xHEX>       Pin starting master seed (hexadecimal)
    --iters <N>          Total iterations to run (default: {DEFAULT_ITERS}; 0 = run until Ctrl-C or failure)
    --duration <DUR>     Run continuously until DUR elapses (supports ms, s, m, h suffixes or bare seconds)
    --jobs <N>           Number of concurrent seed worker threads (default: 1)
    --profile <PROFILE>  Simulation profile tier: smoke, standard (default), deep
    --emit-seeds <DIR>   Write compact deterministic host fuzz seeds into DIR/<target>/corpus/ and exit
    -h, --help           Print this help message and exit"
    );
}

/// Parse a CLI `--duration` value supporting `ms`, `s`, `m`, `h` suffixes or
/// bare seconds. Rejects empty, negative, non-finite, or overflowing values.
fn parse_duration_arg(raw: &str) -> Result<Duration, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty duration (expected e.g. 500ms, 30s, 10m, 2h, or seconds)".into());
    }
    let (num_str, scale_secs, is_ms) = if let Some(n) = trimmed.strip_suffix("ms") {
        (n, 0.001_f64, true)
    } else if let Some(n) = trimmed.strip_suffix('s') {
        (n, 1.0_f64, false)
    } else if let Some(n) = trimmed.strip_suffix('m') {
        (n, 60.0_f64, false)
    } else if let Some(n) = trimmed.strip_suffix('h') {
        (n, 3600.0_f64, false)
    } else {
        (trimmed, 1.0_f64, false)
    };
    if num_str.is_empty() {
        return Err(format!("missing numeric value in duration {raw:?}"));
    }
    if num_str.starts_with(['+', '-']) {
        return Err(format!("invalid duration {raw:?}: unexpected sign"));
    }
    // Exact integer fast-path avoids f64 precision loss for integer durations.
    if num_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = num_str.parse::<u64>()
    {
        if is_ms {
            return Ok(Duration::from_millis(n));
        }
        let mult = scale_secs as u64;
        return n
            .checked_mul(mult)
            .map(Duration::from_secs)
            .ok_or_else(|| format!("duration overflow: {raw:?}"));
    }
    let val: f64 = num_str
        .parse()
        .map_err(|e| format!("invalid duration {raw:?}: {e}"))?;
    if !val.is_finite() || val.is_sign_negative() {
        return Err(format!("duration must be finite and non-negative: {raw:?}"));
    }
    let secs = val * scale_secs;
    if !secs.is_finite() {
        return Err(format!("duration overflow: {raw:?}"));
    }
    Duration::try_from_secs_f64(secs).map_err(|e| format!("invalid duration {raw:?}: {e}"))
}

/// Single-threaded iteration seed schedule (`--jobs 1`): preserves exact
/// historical behavior (`iter == 0` runs `base` directly for `sim-repro`).
#[inline]
const fn single_iter_seed(base: u64, iter: u64) -> u64 {
    base.wrapping_add(iter.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Multi-worker deterministic seed schedule (`--jobs > 1`): bijective in
/// `iter_idx` via FNV-1a + SplitMix64 so workers never collide and fixed
/// `(--seed, --iters)` runs explore the exact same seed set regardless of OS
/// thread scheduling.
#[inline]
const fn parallel_iter_seed(base: u64, iter_idx: u64) -> u64 {
    let stream = derive_stream_seed(base, "ferraid-sim-worker");
    splitmix64(stream ^ iter_idx)
}

fn run_one_seed(
    suite: Suite,
    profile: FuzzProfile,
    cfg: &FuzzConfig,
    seed: u64,
    agg: &mut RunAgg,
) -> Result<(), Failure> {
    if suite.includes_array() {
        agg.array += fuzz_one(seed, cfg).map_err(|f| f.with_profile(Some(profile)))?;
    }
    if suite.includes_config_2pc() {
        agg.c2pc +=
            fuzz_config_2pc_one(seed, profile).map_err(|f| f.with_profile(Some(profile)))?;
    }
    if suite.includes_parsers() {
        agg.parsers += fuzz_parsers_one(seed, PARSER_ROUNDS_PER_ITER)
            .map_err(|f| f.with_profile(Some(profile)))?;
    }
    if suite.includes_parity() {
        agg.parity += fuzz_parity_one(seed, PARITY_ROUNDS_PER_ITER)
            .map_err(|f| f.with_profile(Some(profile)))?;
    }
    if suite.includes_sim_bytes() {
        agg.sim_bytes_inputs += fuzz_sim_bytes_one(seed, SIM_BYTES_ROUNDS_PER_ITER)
            .map_err(|f| f.with_profile(Some(profile)))?;
    }
    agg.iters += 1;
    Ok(())
}

fn fail_and_exit(f: &Failure) -> ! {
    eprintln!("{f}");
    std::process::exit(1);
}

fn main() {
    let mut seed: Option<u64> = None;
    let mut iters_arg: Option<u64> = None;
    let mut duration: Option<Duration> = None;
    let mut jobs: usize = 1;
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
                let raw = args.next().expect("--duration DUR");
                duration = Some(parse_duration_arg(&raw).unwrap_or_else(|e| {
                    eprintln!("--duration: {e}");
                    std::process::exit(2);
                }));
            }
            "--jobs" | "-j" => {
                let raw = args.next().expect("--jobs N");
                let parsed: usize = raw.parse().unwrap_or_else(|e| {
                    eprintln!("invalid --jobs {raw:?}: {e}");
                    std::process::exit(2);
                });
                if parsed == 0 {
                    eprintln!("--jobs must be >= 1");
                    std::process::exit(2);
                }
                jobs = parsed;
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

    let effective_jobs = match max_iters {
        Some(limit) => jobs.min(limit.min(usize::MAX as u64) as usize).max(1),
        None => jobs,
    };

    let mut total = RunAgg::default();

    if effective_jobs == 1 {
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

            let s = single_iter_seed(base, i);
            if let Err(f) = run_one_seed(suite, profile, &cfg, s, &mut total) {
                fail_and_exit(&f);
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
    } else {
        let stop = AtomicBool::new(false);
        let next_iter = AtomicU64::new(0);
        let completed = AtomicU64::new(0);
        let first_failure: Mutex<Option<Failure>> = Mutex::new(None);
        let cfg_ref = &cfg;
        let stop_ref = &stop;
        let next_iter_ref = &next_iter;
        let completed_ref = &completed;
        let first_failure_ref = &first_failure;

        let mut worker_panic: Option<Box<dyn std::any::Any + Send>> = None;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(effective_jobs);
            for _worker_idx in 0..effective_jobs {
                handles.push(scope.spawn(move || {
                    let _stop_on_panic = StopOnPanic(stop_ref);
                    let mut local = RunAgg::default();
                    loop {
                        if stop_ref.load(Ordering::Acquire) {
                            break;
                        }
                        if let Some(dur) = duration
                            && started.elapsed() >= dur
                        {
                            stop_ref.store(true, Ordering::Release);
                            break;
                        }
                        let iter_idx = match next_iter_ref.try_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |cur| match max_iters {
                                Some(limit) if cur >= limit => None,
                                _ => cur.checked_add(1),
                            },
                        ) {
                            Ok(idx) => idx,
                            Err(_) => break,
                        };

                        let s = parallel_iter_seed(base, iter_idx);
                        if let Err(f) = run_one_seed(suite, profile, cfg_ref, s, &mut local) {
                            let mut slot =
                                first_failure_ref.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(f);
                            }
                            stop_ref.store(true, Ordering::Release);
                            break;
                        }

                        let done = completed_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        if done.is_multiple_of(progress_every) {
                            if let Some(limit) = max_iters {
                                eprintln!("[{done}/{limit}] ok (last seed {s:#x})");
                            } else {
                                eprintln!(
                                    "[{done} iters, {:.1}s] ok (last seed {s:#x})",
                                    started.elapsed().as_secs_f64()
                                );
                            }
                        }
                    }
                    local
                }));
            }

            for h in handles {
                match h.join() {
                    Ok(local) => total.merge(local),
                    Err(payload) => {
                        stop.store(true, Ordering::Release);
                        if worker_panic.is_none() {
                            worker_panic = Some(payload);
                        }
                    }
                }
            }
        });

        if let Some(payload) = worker_panic {
            std::panic::resume_unwind(payload);
        }
        if let Some(f) = first_failure
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            fail_and_exit(&f);
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    let i = total.iters;

    if suite.includes_array() {
        println!("fuzz PASS: {i} seeds in {elapsed:.1}s — {}", total.array);
    }

    if suite.includes_config_2pc() {
        println!(
            "config-2pc PASS ({profile}): {i} seeds in {elapsed:.1}s — {}",
            total.c2pc
        );
    }

    if suite.includes_parsers() {
        println!(
            "parsers PASS: {i} seeds in {elapsed:.1}s — {}",
            total.parsers
        );
    }

    if suite.includes_parity() {
        println!("parity PASS: {i} seeds in {elapsed:.1}s — {}", total.parity);
    }

    if suite.includes_sim_bytes() {
        println!(
            "sim-bytes PASS: {i} seeds in {elapsed:.1}s — inputs {}",
            total.sim_bytes_inputs
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn parse_duration_arg_supports_suffixes_and_bare_seconds() {
        assert_eq!(parse_duration_arg("0"), Ok(Duration::ZERO));
        assert_eq!(parse_duration_arg("0ms"), Ok(Duration::ZERO));
        assert_eq!(parse_duration_arg("500ms"), Ok(Duration::from_millis(500)));
        assert_eq!(
            parse_duration_arg("  250ms  "),
            Ok(Duration::from_millis(250))
        );
        assert_eq!(parse_duration_arg("1.5ms"), Ok(Duration::from_micros(1500)));
        assert_eq!(parse_duration_arg("30"), Ok(Duration::from_secs(30)));
        assert_eq!(parse_duration_arg("1.5"), Ok(Duration::from_millis(1500)));
        assert_eq!(parse_duration_arg("10s"), Ok(Duration::from_secs(10)));
        assert_eq!(parse_duration_arg("2.5s"), Ok(Duration::from_millis(2500)));
        assert_eq!(parse_duration_arg("10m"), Ok(Duration::from_secs(600)));
        assert_eq!(parse_duration_arg("1.5m"), Ok(Duration::from_secs(90)));
        assert_eq!(parse_duration_arg("2h"), Ok(Duration::from_secs(7200)));
        assert_eq!(parse_duration_arg("0.5h"), Ok(Duration::from_secs(1800)));
    }

    #[test]
    fn parse_duration_arg_rejects_invalid_negative_and_overflow() {
        for bad in [
            "",
            "   ",
            "ms",
            "s",
            "m",
            "h",
            "-0",
            "-0.0",
            "-0s",
            "-0.0s",
            "-0ms",
            "-1",
            "-5s",
            "-10ms",
            "+5s",
            "NaN",
            "inf",
            "infs",
            "1e309s",
            "1e309m",
            "18446744073709551615h",
            "10d",
            "10 s",
            "abc",
        ] {
            assert!(
                parse_duration_arg(bad).is_err(),
                "expected error for invalid duration {bad:?}"
            );
        }
    }

    #[test]
    fn worker_seed_schedules_are_deterministic_and_disjoint() {
        assert_eq!(single_iter_seed(0x1234_abcd, 0), 0x1234_abcd);
        assert_ne!(
            single_iter_seed(0x1234_abcd, 0),
            single_iter_seed(0x1234_abcd, 1)
        );

        let mut seen = BTreeSet::new();
        for idx in 0..1024u64 {
            let s = parallel_iter_seed(0x5eed_2026, idx);
            assert_eq!(s, parallel_iter_seed(0x5eed_2026, idx));
            assert!(seen.insert(s), "duplicate parallel seed at idx={idx}");
        }
        assert_ne!(
            parallel_iter_seed(0x5eed_2026, 0),
            parallel_iter_seed(0x5eed_2027, 0)
        );
    }
}
