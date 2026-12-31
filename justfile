# ferraid build & test automation (Linux workspace; KVM VM for root conformance)

export LIBCLANG_PATH := env_var_or_default("LIBCLANG_PATH", `ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true`)

# ---- Everyday inner loop & formatting ----------------------------------------

build *args:
    cargo build --workspace {{args}}

install *args:
    ./install.sh {{args}}

uninstall *args:
    ./install.sh --uninstall {{args}}

bundle *args:
    ./packaging/bundle.sh {{args}}

test-installer:
    cargo test -p ferraid-cli --test installer

fmt:
    cargo fmt --check

fmt-fix:
    cargo fmt

clippy *args:
    cargo clippy --workspace --all-targets {{args}} -- -D warnings

doc *args:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps {{args}}

parity-test:
    cargo test -p ferraid-parity

# ---- Tier 1: Default Gate (~2.5-3 min warm / ~3.4 min cold test-opt) ---------
# Runs fmt, clippy (all targets), doc (RUSTDOCFLAGS=-D warnings), full workspace
# debug tests (fast unit, matrix, contract, C-oracle, 14 Bolero seed+PRNG
# replays, prop_* tests, 5 ferraid-test host tests), plus optimized `test-opt`
# simulation smoke & soaks (zero double-runs, at most 2 compiled profiles:
# dev + test-opt).

test: fmt clippy doc
    cargo test --workspace
    just sim-smoke
    cargo test --profile test-opt -p ferraid-sim --test sim_soak -- --ignored
    cargo test --profile test-opt -p ferraid-control --test sim_pool_lifecycle -- --ignored

alias ci := test

# ---- Tier 2a: Deep Fuzz (Bolero / libFuzzer, ~2-4 min) -----------------------
# Flexible recipes forward standard CLI flags (e.g. --pkg, --time, --jobs, -r)
# straight to ./scripts/bolero.sh (last flag wins).

fuzz-list *args:
    ./scripts/bolero.sh list {{args}}

fuzz-target target="fuzz_parity" *args:
    ./scripts/bolero.sh run {{quote(target)}} {{args}}

fuzz-asan target="fuzz_parity" *args:
    ./scripts/bolero.sh run --asan {{quote(target)}} {{args}}

fuzz-explore target="fuzz_parity" *args:
    ./scripts/bolero.sh explore {{quote(target)}} {{args}}

fuzz-explore-asan target="fuzz_parity" *args:
    ./scripts/bolero.sh explore --asan {{quote(target)}} {{args}}

fuzz-minimize target crash_file name *args:
    ./scripts/bolero.sh minimize {{quote(target)}} {{quote(crash_file)}} {{quote(name)}} {{args}}

fuzz-minimize-asan target crash_file name *args:
    ./scripts/bolero.sh minimize --asan {{quote(target)}} {{quote(crash_file)}} {{quote(name)}} {{args}}

fuzz-reduce target *args:
    ./scripts/bolero.sh reduce {{quote(target)}} {{args}}

fuzz-novel target *args:
    ./scripts/bolero.sh reduce --novel {{quote(target)}} {{args}}

fuzz-cov target *args:
    ./scripts/bolero.sh cov {{quote(target)}} {{args}}

# Smoke-sweep all 14 byte targets (pure stable)
fuzz-smoke parser_runs="10000" sim_runs="2000":
    for t in fuzz_sealed_page fuzz_config_page fuzz_task_checkpoints fuzz_intent_log fuzz_array_meta fuzz_rpc_json fuzz_config_slots fuzz_gpt fuzz_mountinfo; do \
        just fuzz-target "$t" -r "{{parser_runs}}" || exit 1; \
    done
    for t in fuzz_parity fuzz_config_2pc fuzz_sync_reentrant fuzz_array_core fuzz_assemble; do \
        just fuzz-target "$t" -r "{{sim_runs}}" || exit 1; \
    done

# Smoke-sweep all 14 byte targets (ASan via RUSTC_BOOTSTRAP=1 + -Zsanitizer=address on stable 1.100.1)
fuzz-smoke-asan parser_runs="2000" sim_runs="500":
    for t in fuzz_sealed_page fuzz_config_page fuzz_task_checkpoints fuzz_intent_log fuzz_array_meta fuzz_rpc_json fuzz_config_slots fuzz_gpt fuzz_mountinfo; do \
        just fuzz-asan "$t" -r "{{parser_runs}}" || exit 1; \
    done
    for t in fuzz_parity fuzz_config_2pc fuzz_sync_reentrant fuzz_array_core fuzz_assemble; do \
        just fuzz-asan "$t" -r "{{sim_runs}}" || exit 1; \
    done

# Full Tier 2a gate: all 14 Bolero byte targets (stable + ASan)
fuzz: fuzz-smoke fuzz-smoke-asan

# ---- Tier 2b: Deep Sim (Seeded ChaCha8Rng Simulation, ~2-3 min) --------------

# Fast Tier-1 smoke (shares target/test-opt/ with sim_soak + sim_pool_lifecycle)
sim-smoke *args:
    cargo run --profile test-opt -p ferraid-sim --bin ferraid-sim -- --suite all --profile smoke --iters 20 --jobs $(nproc) {{args}}

# Regenerate deterministic checked-in host Bolero seeds
sim-emit-seeds:
    cargo run --profile test-opt -p ferraid-sim --bin ferraid-sim -- --emit-seeds crates/ferraid-fuzz/tests/__fuzz__

# Bit-identical reproduction of a failing simulation seed (override --suite / --profile)
sim-repro seed *args:
    cargo run --release -p ferraid-sim --bin ferraid-sim -- --suite all --profile standard --seed {{quote(seed)}} --iters 1 {{args}}

# Multi-core timed simulation exploration (--duration accepts ms/s/m/h or bare seconds)
sim-explore *args:
    cargo run --release -p ferraid-sim --bin ferraid-sim -- --suite all --profile standard --duration 10m --jobs $(nproc) {{args}}

# Heavy deep soak across all simulation suites
sim-deep *args:
    cargo run --release -p ferraid-sim --bin ferraid-sim -- --suite all --profile deep --iters 500 --jobs $(nproc) {{args}}

# 7 falsifiability canaries (each compiled independently into tests/sim_canaries.rs)
sim-canaries:
    for f in \
        canary-skip-intent \
        canary-ignore-write-error \
        canary-clear-idle-no-flush \
        canary-rebuilding-parity-clear \
        canary-config-reuse-seqno \
        canary-offarray-fail-parity-on-intent-eio \
        canary-stale-parity-epoch; do \
        cargo test --release -p ferraid-sim --test sim_canaries --features "$f" || exit 1; \
    done

# Full Tier 2b gate: standard sweep + parity 2000 + assemble 150 + 7 canaries
sim:
    cargo run --release -p ferraid-sim --bin ferraid-sim -- --suite all --profile standard --iters 100 --jobs $(nproc)
    cargo run --release -p ferraid-sim --bin ferraid-sim -- --suite parity --iters 2000 --jobs $(nproc)
    FERRAID_ASSEMBLE_ITERS=150 cargo test --profile test-opt -p ferraid-datapath --lib disk::assemble::tests::sim_assemble_for_daemon_and_resume_candidates -- --exact
    just sim-canaries

# ---- Tier 3: Linux KVM VM Conformance (root, ephemeral NixOS VM) -------------

vm-shell:
    ./nix/run-vm.sh

vm-run *args:
    ./nix/run-vm.sh {{quote(args)}}

# Core VM conformance (tests/conformance only: 50 VM tests, ~2-4 min)
conformance *args:
    ./nix/run-conformance.sh --profile core {{args}}

# Device-mapper fault & lifecycle conformance (tests/dm_faults: 13 VM tests, ~3-5 min)
conformance-faults *args:
    ./nix/run-conformance.sh --profile faults {{args}}

# Device-mapper live-traffic soak fuzzer (tests/dm_soak: 1 VM test, ~3-4 min)
conformance-soak *args:
    ./nix/run-conformance.sh --profile soak {{args}}

# All VM conformance suites (core + faults + soak)
conformance-all *args:
    ./nix/run-conformance.sh --profile all {{args}}

# Host-orchestrated QEMU hardware-failure tests (powercut + QMP hotplug)
conformance-qemu *args:
    python3 ./nix/run-hardware-tests.py {{args}}

# Multi-boot QEMU power-cord yank conformance (3 cold boots)
conformance-powercut:
    python3 ./nix/run-hardware-tests.py --scenario powercut

# QMP virtio-scsi cable-yank & hot-replug conformance
conformance-hotplug:
    python3 ./nix/run-hardware-tests.py --scenario hotplug

# ---- Coverage (opt-level = 0; skips sim_soak & dm_soak by default) -----------

coverage *args:
    ./nix/run-coverage.sh --host-only {{args}}

coverage-full *args:
    ./nix/run-coverage.sh {{args}}

# ---- End-to-end ramdisk (null_blk) filesystem benchmark & profiler -----------

bench-ramdisk *args:
    ./nix/run-bench-ramdisk.sh {{args}}
