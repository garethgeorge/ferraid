//! Fast fuzz smoke and regression seed checks for the unified [`FuzzProfile`]
//! harness (heavy multi-seed loops live in `tests/sim_soak.rs`).

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};
use ferraid_sim::{FuzzProfile, sim_test_seed};

const REGRESSION_SEEDS: &[(u64, &str)] = &[
    (0xffea_6d7b_eb3c_b165, "unflushed failed data write hole"),
    (0x9a84_e0ba_ae07_a14a, "unflushed failed data write hole"),
    (0xd666_aa6b_99af_7415, "unflushed failed data write hole"),
];

#[test]
fn canary_tests_use_default_fuzzer_only() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("sim_canaries.rs");
    let src = std::fs::read_to_string(&path).expect("read tests/sim_canaries.rs");
    let code: String = src
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");

    for forbidden in ["ArrayCore::", "ConfigMirror::", "SimDev::"] {
        assert!(
            !code.contains(forbidden),
            "sim_canaries.rs must not call {forbidden} directly (use assert_*_fuzzer_catches_canary)"
        );
    }

    // Parse each `#[cfg(feature = "canary-...")]` test block (skipping the crate-level `#![cfg(any(...))]`).
    let mut blocks = Vec::new();
    let lines: Vec<&str> = code.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if trimmed.starts_with("#[cfg(feature = \"canary-") {
            let feat_line = trimmed.to_string();
            let start = i;
            i += 1;
            while i < lines.len() {
                if lines[i]
                    .trim_start()
                    .starts_with("#[cfg(feature = \"canary-")
                {
                    break;
                }
                i += 1;
            }
            blocks.push((feat_line, lines[start..i].join("\n")));
        } else {
            i += 1;
        }
    }

    assert_eq!(
        blocks.len(),
        8,
        "expected exactly 8 #[cfg(feature = \"canary-...\")] tests in sim_canaries.rs, found {}: {:?}",
        blocks.len(),
        blocks.iter().map(|(f, _)| f.as_str()).collect::<Vec<_>>()
    );

    for (feat, body) in blocks {
        assert!(
            body.contains("#[test]"),
            "canary block {feat} must define a #[test] function"
        );
        assert!(
            body.contains("assert_array_fuzzer_catches_canary")
                || body.contains("assert_2pc_fuzzer_catches_canary"),
            "canary block {feat} must invoke assert_array_fuzzer_catches_canary or assert_2pc_fuzzer_catches_canary"
        );
    }
}

#[test]
fn parity_fuzz_smoke() {
    use ferraid_sim::parity_fuzz::{ParityFuzzSummary, fuzz_parity_one};

    let mut agg = ParityFuzzSummary::default();
    let _seed = sim_test_seed("parity_fuzz_smoke");
    for k in 0..256u64 {
        let seed = _seed.derived(k);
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

#[test]
fn sim_regression_seeds() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    for &(seed, label) in REGRESSION_SEEDS {
        fuzz_one(seed, &cfg)
            .unwrap_or_else(|f| panic!("regression seed {seed:#x} ({label}) failed: {f}"));
    }
}
