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
        println!(
            "fuzz PASS: {i} seeds in {elapsed:.1}s — {} crash phases, {} corruptions, {} fail/rebuilds, {} workloads, {} fault phases, {} degraded crashes, {} chaos phases, {} topology phases",
            array_agg.crashes,
            array_agg.corruptions,
            array_agg.fail_rebuilds,
            array_agg.workloads,
            array_agg.faults,
            array_agg.degraded_crashes,
            array_agg.chaos_phases,
            array_agg.topology_phases
        );
        println!(
            "  liveness — fault fires: transient-eio {}, fatal-eio {}, drop-write {}, delay {}, phantom-write {}, misdirected-write {}; demote-committed {}, committed-nonempty {}, cut-in-flight {}, workload-scrubs {}, degraded-reads-raced {}; clear-idle runs {} (cleared {}, dwell=0 {}), absent {}, multi-victim {}, failed-data-eio {}, beyond-tolerance {}",
            array_agg.transient_eio_fires,
            array_agg.fatal_eio_fires,
            array_agg.drop_write_fires,
            array_agg.delay_fires,
            array_agg.phantom_write_fires,
            array_agg.misdirected_write_fires,
            array_agg.demote_committed,
            array_agg.committed_nonempty,
            array_agg.cut_in_flight,
            array_agg.workload_scrubs,
            array_agg.degraded_reads_raced,
            array_agg.clear_idle_runs,
            array_agg.clear_idle_cleared,
            array_agg.clear_idle_zero_dwell,
            array_agg.absent_degraded_crashes,
            array_agg.multi_victim_degraded_crashes,
            array_agg.failed_data_eio_recoveries,
            array_agg.beyond_tolerance_recoveries
        );
        println!(
            "  verify & cancel & checkpoint — verify_runs {} (corrupt {}), cancelled_jobs {} (verify {}, scrub {}, rebuild {}), multi_crash_checkpoint_resumes {}",
            array_agg.verify_runs,
            array_agg.verify_corrupt_runs,
            array_agg.cancelled_jobs,
            array_agg.cancel_verify_runs,
            array_agg.cancel_scrub_runs,
            array_agg.cancel_rebuild_runs,
            array_agg.multi_crash_checkpoint_resumes
        );
        println!(
            "  chaos & shapes — reordered-cuts {}, phantom/misdirected-scrubs {}, markov-storms {}, extreme-stragglers {}, overlapping-lanes {}, chained-cascades {}; topo: add-d {} (pcover-grew {}), rm-d {}, rm-p {}, add-p {}, larger-spare {}; shapes: mixed-au {}, N=1 {}, wide-multipage {}, P=3 {}, ragged {}, tiny-subregion {}",
            array_agg.reordered_cache_cuts,
            array_agg.phantom_misdirected_scrubs,
            array_agg.markov_storms,
            array_agg.extreme_straggler_runs,
            array_agg.overlapping_lane_runs,
            array_agg.chained_cascades,
            array_agg.topo_add_data,
            array_agg.topo_pcover_grew,
            array_agg.topo_remove_data,
            array_agg.topo_remove_parity,
            array_agg.topo_add_parity,
            array_agg.topo_larger_spare,
            array_agg.shape_mixed_au,
            array_agg.shape_single_data,
            array_agg.shape_wide_multipage,
            array_agg.shape_triple_parity,
            array_agg.shape_extreme_ragged,
            array_agg.shape_tiny_subregion
        );
        println!(
            "  F10 coverage — ext_intent_faults {}, stale_parity_epoch {}, multi_reboot_dirty {}, flush_eio {}, recover_faults {}, unaligned_verify {}, one_byte_corrupt {}, multi_parity_corrupt {}, scrub_cancel_races {}, reentrant_polls {}",
            array_agg.external_intent_faults,
            array_agg.stale_parity_epoch_checks,
            array_agg.multi_reboot_dirty_audits,
            array_agg.flush_eio_faults,
            array_agg.recover_fault_runs,
            array_agg.unaligned_verify_runs,
            array_agg.one_byte_corruptions,
            array_agg.multi_parity_corruptions,
            array_agg.scrub_cancel_races,
            array_agg.reentrant_polls
        );
    }

    if suite.includes_config_2pc() {
        println!(
            "config-2pc PASS ({profile}): {i} seeds in {elapsed:.1}s — all {}, parity {}, host {}, commits {}, member_mut {}, fault_rounds {}, chained {}, multi_rep {}, vanish_rejoin {}, stale_failed {}, pass_through {}, power_cuts {}, os_rollbacks {}",
            c2pc_agg.disk_and_host_runs,
            c2pc_agg.parity_placement_runs,
            c2pc_agg.host_only_runs,
            c2pc_agg.commits,
            c2pc_agg.member_mutations,
            c2pc_agg.fault_rounds,
            c2pc_agg.chained_faults,
            c2pc_agg.multi_replica_faults,
            c2pc_agg.vanish_rejoin_rounds,
            c2pc_agg.stale_failed_subsets,
            c2pc_agg.pass_through_checks,
            c2pc_agg.power_cuts,
            c2pc_agg.os_rollbacks
        );
    }

    if suite.includes_parsers() {
        println!(
            "parsers PASS: {i} seeds in {elapsed:.1}s — total_inputs {} (sealed {}, config {}, rebuild {}, intent_log {}, array_meta {}, rpc_json {}, config_slots {})",
            parser_agg.total_inputs,
            parser_agg.sealed_page_inputs,
            parser_agg.config_page_inputs,
            parser_agg.rebuild_state_inputs,
            parser_agg.intent_log_inputs,
            parser_agg.array_meta_inputs,
            parser_agg.rpc_json_inputs,
            parser_agg.config_slot_inputs
        );
    }

    if suite.includes_parity() {
        println!(
            "parity PASS: {i} seeds in {elapsed:.1}s — inputs {} (topologies {}, high_slot {}, max_n {}, zero_len {}); ops: encode {}, verify {}, flip {}, encode_delta {}, apply_delta {}, reconstruct {}, over_tol {}, adversarial {}",
            parity_agg.inputs,
            parity_agg.topologies,
            parity_agg.high_slot_topologies,
            parity_agg.max_data_disks,
            parity_agg.zero_len_inputs,
            parity_agg.encode_ops,
            parity_agg.verify_ops,
            parity_agg.verify_flip_ops,
            parity_agg.encode_delta_ops,
            parity_agg.apply_delta_ops,
            parity_agg.reconstruct_ops,
            parity_agg.over_tolerance_ops,
            parity_agg.adversarial_ops
        );
    }

    if suite.includes_sim_bytes() {
        println!("sim-bytes PASS: {i} seeds in {elapsed:.1}s — inputs {sim_bytes_inputs}");
    }
}
