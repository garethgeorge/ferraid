#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

usage() {
  cat <<'EOF'
Usage:
  nix/run-conformance.sh [--profile <core|faults|soak|all>] [test-filter / libtest args...]

Profiles:
  core     Run tests/conformance only (default)
  faults   Run tests/dm_faults only (dm-flakey / dm-dust / dm-lifecycle)
  soak     Run tests/dm_soak only (live-traffic device-mapper soak fuzzer)
  all      Run all three VM conformance binaries (conformance + dm_faults + dm_soak)
EOF
}

PROFILE="core"
filter_args=()
end_opts=0

while [ "$#" -gt 0 ]; do
  if [ "$end_opts" -eq 1 ]; then
    filter_args+=("$1")
    shift
    continue
  fi
  case "$1" in
    --profile)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "error: --profile requires a value (core|faults|soak|all)" >&2
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    --profile=*)
      PROFILE="${1#--profile=}"
      if [ -z "$PROFILE" ]; then
        echo "error: --profile requires a non-empty value (core|faults|soak|all)" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      end_opts=1
      shift
      ;;
    *)
      filter_args+=("$1")
      shift
      ;;
  esac
done

case "$PROFILE" in
  core)
    cargo_test_args=(--test conformance)
    ;;
  faults)
    cargo_test_args=(--test dm_faults)
    ;;
  soak)
    cargo_test_args=(--test dm_soak)
    ;;
  all)
    cargo_test_args=(--test conformance --test dm_faults --test dm_soak)
    ;;
  *)
    echo "error: unknown conformance profile '$PROFILE' (expected: core, faults, soak, all)" >&2
    usage >&2
    exit 1
    ;;
esac

if [ -z "${LIBCLANG_PATH:-}" ]; then
  clang_lib="$(ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true)"
  if [ -n "$clang_lib" ]; then
    export LIBCLANG_PATH="$clang_lib"
  elif [ -d /etc/current-system-sw/lib ]; then
    export LIBCLANG_PATH="/etc/current-system-sw/lib"
  fi
fi

cargo build -p ferraid-cli --bin ferraid

build_json="$(mktemp "${TMPDIR:-/tmp}/ferraid-conformance-build.XXXXXX")"
trap "rm -f $(printf '%q' "$build_json")" EXIT

cargo test -p ferraid-test "${cargo_test_args[@]}" --no-run --message-format=json > "$build_json"

exes_out="$(
  python3 - "$build_json" <<'PYEOF'
import json
import os
import sys

seen = set()
exes = []
with open(sys.argv[1], "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        if not msg.get("profile", {}).get("test", False):
            continue
        if msg.get("target", {}).get("kind") != ["test"]:
            continue
        exe = msg.get("executable")
        if exe and exe not in seen and os.path.isfile(exe) and os.access(exe, os.X_OK):
            seen.add(exe)
            exes.append(exe)

if not exes:
    sys.exit("error: no ferraid-test integration test executables found")

for exe in exes:
    print(exe)
PYEOF
)"
mapfile -t exes <<< "$exes_out"

# When filter arguments are supplied, pre-filter test binaries on the host via
# `--ignored --list` so we never execute a 0-match binary inside the VM.
if [ "${#filter_args[@]}" -gt 0 ]; then
  matched_exes=()
  list_supported=1
  for exe in "${exes[@]}"; do
    list_out=""
    if ! list_out="$("$exe" --ignored --list "${filter_args[@]}" 2>/dev/null)"; then
      list_supported=0
      break
    fi
    if printf '%s\n' "$list_out" | grep -q ': test$'; then
      matched_exes+=("$exe")
    fi
  done
  if [ "$list_supported" -eq 1 ]; then
    if [ "${#matched_exes[@]}" -eq 0 ]; then
      echo "error: no ignored tests in profile '$PROFILE' matched arguments: ${filter_args[*]}" >&2
      exit 1
    fi
    exes=("${matched_exes[@]}")
  fi
fi

ferraid_bin="$REPO_DIR/target/debug/ferraid"
for exe in "${exes[@]}"; do
  bin_dir="$(dirname "$(dirname "$exe")")"
  if [ ! "$ferraid_bin" -ef "$bin_dir/ferraid" ]; then
    ln -f "$ferraid_bin" "$bin_dir/ferraid"
  fi
done

# Build a small runner script executed inside the ephemeral VM.
# Serialize tests (--test-threads=1) so ublk/dmsetup devices don't contend.
vm_cmd=$'set -euo pipefail\n'
vm_cmd+=$'mkdir -p /run/ferraid-bin\n'
vm_cmd+="$(printf 'cp -f %q /run/ferraid-bin/ferraid && chmod 0755 /run/ferraid-bin/ferraid' "$ferraid_bin")"$'\n'
vm_cmd+=$'export FERRAID_BIN=/run/ferraid-bin/ferraid\n'
for var in FERRAID_SOAK_SECS FERRAID_SOAK_OPS FERRAID_SOAK_SEED FERRAID_SOAK_OPS_FILTER; do
  if [ -n "${!var:-}" ]; then
    vm_cmd+="$(printf 'export %s=%q' "$var" "${!var}")"$'\n'
  fi
done
vm_cmd+=$'rc=0\n'
for exe in "${exes[@]}"; do
  if [ "${#filter_args[@]}" -gt 0 ]; then
    vm_cmd+="$(printf '%q ' "$exe" --ignored --test-threads=1 "${filter_args[@]}") || rc=1"$'\n'
  else
    vm_cmd+="$(printf '%q ' "$exe" --ignored --test-threads=1) || rc=1"$'\n'
  fi
done
vm_cmd+=$'exit $rc\n'

exec "$REPO_DIR/nix/run-vm.sh" "$vm_cmd"
