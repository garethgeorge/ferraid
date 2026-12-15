# ferraid build automation
# Linux host builds/tests run locally; root conformance tests run inside an
# ephemeral NixOS nested VM (nix/vm.nix) with ublk_drv + dm-flakey + dm-dust.

export LIBCLANG_PATH := env_var_or_default("LIBCLANG_PATH", `ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true`)

# Ephemeral NixOS nested VM

vm-shell:
    ./nix/run-vm.sh

vm-run *args:
    ./nix/run-vm.sh {{quote(args)}}

# Host build and test (default-members covers ferraid-common + ferraid-sim)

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
    cargo build --workspace && cargo test --workspace && cargo clippy --workspace -- -D warnings

# Fuzzing (host-native; see crates/ferraid-sim/src/fuzz.rs)

fuzz *args:
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- {{args}}

fuzz-repro seed:
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --seed {{seed}} --iters 1

soak iters="50000":
    cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --config adversarial --iters {{iters}}

fuzz-canary:
    cargo test -p ferraid-sim --release --features canary-skip-intent --test fuzz_canary

# Proves the fault-injection phase catches a swallowed write error.
fuzz-canary-write:
    cargo test -p ferraid-sim --release --features canary-ignore-write-error --test fuzz_canary_write

# Code coverage (uses shell.nix for cargo-llvm-cov + version-matched LLVM tools)

coverage *args:
    ./nix/run-coverage.sh --host-only {{args}}

coverage-full *args:
    ./nix/run-coverage.sh {{args}}
