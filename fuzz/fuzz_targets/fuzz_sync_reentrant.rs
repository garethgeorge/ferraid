#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    ferraid_sim::sim_fuzz::fuzz_sync_reentrant_bytes(data);
});
