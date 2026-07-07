//! Harness validation: with the canary-skip-intent bug compiled in (the
//! write path no longer durably marks intent regions before writing), the
//! fuzz harness MUST find a failure quickly. A green fuzzer that cannot
//! catch a deliberately opened write hole would be unfalsifiable.
#![cfg(feature = "canary-skip-intent")]

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn canary_write_hole_is_caught() {
    let cfg = FuzzConfig::default_cfg();
    for k in 0..200u64 {
        if let Err(f) = fuzz_one(0xCA4A_0000 + k, &cfg) {
            eprintln!("canary caught as expected: {f}");
            return;
        }
    }
    panic!("fuzz harness failed to catch the skip-intent canary in 200 seeds");
}
