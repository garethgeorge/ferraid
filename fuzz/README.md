# Ferraid Fuzzing Guide

Ferraid ships two complementary host-native fuzzing workflows backed by `ferraid-sim`:

1. **Continuous deterministic simulation fuzzing (`ferraid-fuzz`)** — works on stable Rust (`ChaCha8Rng`-driven, bit-reproducible from `--seed`):
   ```bash
   # Run all suites (array + 2PC config + parsers) continuously for 60 seconds
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite all --duration 60

   # Target a specific suite or preset
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite array --config chaos --duration 60
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite config-2pc --iters 500
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite parsers --duration 30
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite parity --iters 2000

   # Run indefinitely until Ctrl-C or failure (--iters 0)
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite all --iters 0

   # Reproduce any failing seed bit-identically
   cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite <suite> --config <cfg> --seed 0xHEX --iters 1
   ```

2. **Coverage-guided libFuzzer (`cargo-fuzz`, nightly via `shell.nix`)** — drives the pure `&[u8]` parser targets in `ferraid_sim::parser_fuzz` and the differential parity target in `ferraid_sim::parity_fuzz` (`exclude = ["fuzz"]` keeps the root workspace isolated from `libfuzzer-sys`). Inside `nix-shell`, `cargo fuzz` automatically uses the pinned nightly toolchain (no `rustup` required):
   ```bash
   cargo fuzz run fuzz_sealed_page
   cargo fuzz run fuzz_config_page
   cargo fuzz run fuzz_rebuild_state
   cargo fuzz run fuzz_intent_log
   cargo fuzz run fuzz_array_meta
   cargo fuzz run fuzz_rpc_json
   cargo fuzz run fuzz_config_slots
   cargo fuzz run fuzz_parity

   # Quick smoke across all 8 libFuzzer targets (or `just fuzz-all` for full suite)
   just libfuzz-smoke
   ```
