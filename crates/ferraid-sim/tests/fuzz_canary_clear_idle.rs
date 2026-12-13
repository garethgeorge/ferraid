//! Harness validation: with the `canary-clear-idle-no-flush` bug compiled in
//! (`ArrayCore::clear_idle` skips `flush_all_writable()` before clearing dirty
//! intent bits), the fuzz harness MUST find a write hole quickly. This proves
//! our concurrent `clear_idle` fuzz coverage is genuinely falsifiable.
#![cfg(feature = "canary-clear-idle-no-flush")]

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn canary_clear_idle_write_hole_is_caught() {
    let cfg = FuzzConfig::default_cfg();
    for k in 0..200u64 {
        if let Err(f) = fuzz_one(0xCA4C_0000 + k, &cfg) {
            eprintln!("clear_idle canary caught as expected: {f}");
            return;
        }
    }
    panic!("fuzz harness failed to catch the clear-idle-no-flush canary in 200 seeds");
}
