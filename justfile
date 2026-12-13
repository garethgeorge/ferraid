# ferraid build automation
# All builds and tests run inside a Lima VM (Linux 6.0+ with ublk_drv)

vm := "ferraid"
run := "limactl shell " + vm + " -- bash -lc"

# VM lifecycle

vm-start:
    limactl start --name={{vm}} lima/ferraid.yaml

vm-stop:
    limactl stop {{vm}}

vm-delete:
    limactl delete {{vm}}

vm-shell:
    limactl shell {{vm}}

# Host build and test (runs locally; default-members covers ferraid-common + ferraid-sim)

host-test *args:
    cargo test {{args}}

# Build and test (inside VM, whole workspace)

build *args:
    {{run}} 'cd {{justfile_directory()}} && cargo build --workspace {{args}}'

test *args:
    {{run}} 'cd {{justfile_directory()}} && cargo test --workspace {{args}}'

clippy *args:
    {{run}} 'cd {{justfile_directory()}} && cargo clippy --workspace {{args}}'

fmt:
    {{run}} 'cd {{justfile_directory()}} && cargo fmt --check'

fmt-fix:
    {{run}} 'cd {{justfile_directory()}} && cargo fmt'

conformance *args:
    {{run}} 'cd {{justfile_directory()}} && sudo -E $(which cargo) test -p ferraid-test -- --ignored {{args}}'

# Nightly-tier device-mapper fault conformance (dm-flakey / dm-dust); timing-dependent
conformance-faults *args:
    {{run}} 'cd {{justfile_directory()}} && sudo -E $(which cargo) test -p ferraid-test -- --ignored dm_ {{args}}'

ci: fmt
    {{run}} 'cd {{justfile_directory()}} && cargo build --workspace && cargo test --workspace && cargo clippy --workspace -- -D warnings'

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

# Proves concurrent `clear_idle` fuzz coverage catches a skipped pre-clear flush.
fuzz-canary-clear-idle:
    cargo test -p ferraid-sim --release --features canary-clear-idle-no-flush --test fuzz_canary_clear_idle

# Proves chaos rebuild + `clear_idle` fuzz coverage catches clearing dirty bits on a Rebuilding parity disk.
fuzz-canary-rebuild-clear:
    cargo test -p ferraid-sim --release --features canary-rebuilding-parity-clear --test fuzz_canary_rebuild_clear

# Proves ConfigMirror fuzz coverage catches reusing a failed seqno (`ConfigStoreError::Diverged`).
fuzz-canary-config:
    cargo test -p ferraid-sim --release --features canary-config-reuse-seqno --test fuzz_canary_config

# Proves 2PC ConfigMirror fuzz coverage catches skipping Phase-1 Tentative prepare.
fuzz-canary-2pc:
    cargo test -p ferraid-sim --release --features canary-2pc-skip-prepare --test fuzz_canary_2pc

# Proves OffArray intent resilience coverage catches falsely failing a healthy parity HDD on off-array EIO.
fuzz-canary-offarray-intent:
    cargo test -p ferraid-sim --release --features canary-offarray-fail-parity-on-intent-eio --test fuzz_canary_offarray_intent

# Proves stale-parity epoch coverage catches skipping parity_epoch fencing/matching on degraded R/W boot.
fuzz-canary-stale-epoch:
    cargo test -p ferraid-sim --release --features canary-stale-parity-epoch --test fuzz_canary_stale_epoch

# Run all 8 falsifiability canaries in release mode.
fuzz-canaries: fuzz-canary fuzz-canary-write fuzz-canary-clear-idle fuzz-canary-rebuild-clear fuzz-canary-config fuzz-canary-2pc fuzz-canary-offarray-intent fuzz-canary-stale-epoch
