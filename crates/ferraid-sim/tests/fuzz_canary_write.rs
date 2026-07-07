//! Harness validation for the fault-injection phase: with the
//! `canary-ignore-write-error` bug compiled in (the RMW write path swallows a
//! failed data write and treats it as acked), the fuzz harness MUST find a
//! failure quickly.
//!
//! This bug is INVISIBLE to the crash-only phases: without fault injection a
//! data write never errors, so the swallow is never reached. Only the
//! fault-injection phase — which arms a transient write EIO on a data disk —
//! exercises it: the harness then records the lane as committed (acked before a
//! completed flush) while the data never landed, so recovery serves the
//! baseline and the committed-set oracle fires "committed lane ... lost". A
//! green fuzzer here would mean the new coverage is unfalsifiable.
#![cfg(feature = "canary-ignore-write-error")]

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn canary_swallowed_write_error_is_caught() {
    let cfg = FuzzConfig::default_cfg();
    for k in 0..400u64 {
        if let Err(f) = fuzz_one(0xC0DE_0000 + k, &cfg) {
            eprintln!("canary caught as expected: {f}");
            return;
        }
    }
    panic!("fuzz harness failed to catch the ignore-write-error canary in 400 seeds");
}
