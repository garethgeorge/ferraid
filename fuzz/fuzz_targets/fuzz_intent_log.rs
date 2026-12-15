#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    ferraid_sim::parser_fuzz::fuzz_intent_log_bytes(data);
});
