# ferraid build automation
# Linux host builds/tests run locally; root conformance tests run inside an
# ephemeral NixOS nested VM (nix/vm.nix) with ublk_drv + dm-flakey + dm-dust.

export LIBCLANG_PATH := env_var_or_default("LIBCLANG_PATH", `ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true`)

# Ephemeral NixOS nested VM

vm-shell:
    ./nix/run-vm.sh

vm-run *args:
    ./nix/run-vm.sh {{quote(args)}}

# Host build and test (default-members covers ferraid-parity, ferraid-core, ferraid-proto, ferraid-sim)

host-test *args:
    cargo test {{args}}

# Whole-workspace build and test (runs locally on Linux)

build *args:
    cargo build --workspace {{args}}

test *args:
    cargo test --workspace {{args}}

clippy *args:
    cargo clippy --workspace {{args}}

fmt:
    cargo fmt --check

fmt-fix:
    cargo fmt

# Root conformance tests (runs inside an ephemeral NixOS nested VM)

conformance *args:
    ./nix/run-conformance.sh {{args}}

# Nightly-tier device-mapper fault conformance (dm-flakey / dm-dust); timing-dependent
conformance-faults *args:
    ./nix/run-conformance.sh dm_ {{args}}

ci: fmt
    cargo build --workspace && cargo check -p ferraid-control && cargo check -p ferraid-cli --bin ferraid && cargo test --workspace && cargo clippy --workspace -- -D warnings

# Parity oracle tests (single fearless_simd implementation + Intel ISA-L C oracle)

parity-test:
    cargo test -p ferraid-parity

# Fuzzing (host-native; see crates/ferraid-sim/src/fuzz/mod.rs)

fuzz *args:
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- {{args}}

fuzz-parity iters="2000":
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --suite parity --iters {{iters}}

fuzz-repro seed:
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --seed {{seed}} --iters 1

soak iters="50000":
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --profile deep --iters {{iters}}

fuzz-canary:
    cargo test -p ferraid-sim --release --features canary-skip-intent --test fuzz_canary

# Proves the fault-injection phase catches a swallowed write error.
fuzz-canary-write:
    cargo test -p ferraid-sim --release --features canary-ignore-write-error --test fuzz_canary_write

fuzz-canary-clear-idle:
    cargo test -p ferraid-sim --release --features canary-clear-idle-no-flush --test fuzz_canary_clear_idle

fuzz-canary-rebuild-clear:
    cargo test -p ferraid-sim --release --features canary-rebuilding-parity-clear --test fuzz_canary_rebuild_clear

fuzz-canary-config:
    cargo test -p ferraid-sim --release --features canary-config-reuse-seqno --test fuzz_canary_config

fuzz-canary-2pc:
    cargo test -p ferraid-sim --release --features canary-2pc-skip-prepare --test fuzz_canary_2pc

fuzz-canary-offarray-intent:
    cargo test -p ferraid-sim --release --features canary-offarray-fail-parity-on-intent-eio --test fuzz_canary_offarray_intent

fuzz-canary-stale-epoch:
    cargo test -p ferraid-sim --release --features canary-stale-parity-epoch --test fuzz_canary_stale_epoch

fuzz-canaries: fuzz-canary fuzz-canary-write fuzz-canary-clear-idle fuzz-canary-rebuild-clear fuzz-canary-config fuzz-canary-2pc fuzz-canary-offarray-intent fuzz-canary-stale-epoch

# Coverage-guided libFuzzer (`cargo fuzz` runs on the pinned nightly in shell.nix)

libfuzz target="fuzz_parity" *args:
    cargo fuzz run {{target}} -- {{args}}

libfuzz-smoke parser_runs="10000" sim_runs="2000":
    for t in fuzz_sealed_page fuzz_config_page fuzz_rebuild_state fuzz_intent_log fuzz_array_meta fuzz_rpc_json fuzz_config_slots fuzz_gpt fuzz_mountinfo; do \
        mkdir -p "fuzz/corpus/$t"; \
        args="-runs={{parser_runs}}"; \
        if [ -f "fuzz/seeds/$t.dict" ]; then args="$args -dict=fuzz/seeds/$t.dict"; fi; \
        cargo fuzz run "$t" "fuzz/corpus/$t" "fuzz/seeds/$t" -- $args || exit 1; \
    done
    for t in fuzz_parity fuzz_config_2pc fuzz_sync_reentrant fuzz_array_core fuzz_assemble; do \
        mkdir -p "fuzz/corpus/$t"; \
        args="-runs={{sim_runs}}"; \
        if [ -f "fuzz/seeds/$t.dict" ]; then args="$args -dict=fuzz/seeds/$t.dict"; fi; \
        cargo fuzz run "$t" "fuzz/corpus/$t" "fuzz/seeds/$t" -- $args || exit 1; \
    done

# Fast CI sanity fuzzing tier (smoke profile across all suites)
fuzz-smoke:
    just fuzz --suite all --profile smoke --iters 20

# Default thorough fuzzing gate (standard profile + parity + libFuzzer smoke)
fuzz-all:
    just fuzz --suite all --profile standard --iters 100
    just fuzz-parity 2000
    just libfuzz-smoke

# Heavy soak fuzzing tier (deep profile across all suites)
fuzz-deep:
    just fuzz --suite all --profile deep --iters 500

# Code coverage (uses shell.nix for cargo-llvm-cov + version-matched LLVM tools)

coverage *args:
    ./nix/run-coverage.sh --host-only {{args}}

coverage-full *args:
    ./nix/run-coverage.sh {{args}}
