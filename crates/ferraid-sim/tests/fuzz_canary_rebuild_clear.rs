//! Harness validation: with the `canary-rebuilding-parity-clear` bug compiled
//! in (`ArrayCore::clear_idle` iterates `writable_parity()` /
//! `dirty_region_union()` instead of `healthy_parity()` /
//! `healthy_dirty_region_union()`), clearing idle dirty bits on a `Rebuilding`
//! parity disk strips un-rebuilt regions from its intent log before rebuild
//! completes. The chaos fuzz harness MUST find a write hole quickly, proving
//! our concurrent rebuild + `clear_idle` fuzz coverage is genuinely falsifiable.
#![cfg(feature = "canary-rebuilding-parity-clear")]

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn canary_rebuilding_parity_clear_is_caught() {
    let cfg = FuzzConfig::chaos();
    for k in 0..200u64 {
        if let Err(f) = fuzz_one(0xCA4B_0000 + k, &cfg) {
            eprintln!("rebuilding-parity-clear canary caught as expected: {f}");
            return;
        }
    }
    panic!("fuzz harness failed to catch the rebuilding-parity-clear canary in 200 seeds");
}
