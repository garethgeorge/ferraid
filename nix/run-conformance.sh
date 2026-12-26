#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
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

CARGO_PROFILE="${FERRAID_CONFORMANCE_PROFILE:-test-opt}"
if [ "$CARGO_PROFILE" = "dev" ]; then
  profile_args=()
else
  profile_args=("--profile=$CARGO_PROFILE")
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_DIR/target}"
python3 - "$REPO_DIR" "$TARGET_DIR" <<'PYEOF'
from pathlib import Path
import sys

repo_dir = Path(sys.argv[1]).resolve()
target_dir = Path(sys.argv[2])
if not target_dir.is_absolute():
    target_dir = repo_dir / target_dir
resolved = target_dir.resolve()
if not resolved.is_relative_to(repo_dir):
    sys.exit(
        f"error: Cargo target directory ({resolved}) is outside REPO_DIR ({repo_dir}); "
        f"the VM 9p 'repo' mount only exposes {repo_dir}"
    )
PYEOF

bin_build_json="$(mktemp "${TMPDIR:-/tmp}/ferraid-bin-build.XXXXXX")"
build_json="$(mktemp "${TMPDIR:-/tmp}/ferraid-conformance-build.XXXXXX")"
trap "rm -f $(printf '%q %q' "$bin_build_json" "$build_json")" EXIT

cargo build "${profile_args[@]}" -p ferraid-cli --bin ferraid --message-format=json > "$bin_build_json"

ferraid_bin="$(
  python3 - "$REPO_DIR" "$bin_build_json" <<'PYEOF'
import json
import os
from pathlib import Path
import sys

repo_dir = Path(sys.argv[1]).resolve()
found = None
with open(sys.argv[2], "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("target", {}).get("name") == "ferraid"
            and "bin" in msg.get("target", {}).get("kind", [])
        ):
            exe = msg.get("executable")
            if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
                found = Path(exe).resolve()
if found is None:
    sys.exit("error: built ferraid binary not found in cargo build output")
if not found.is_relative_to(repo_dir):
    sys.exit(f"error: ferraid binary ({found}) is outside REPO_DIR ({repo_dir})")
print(found)
PYEOF
)"

cargo test "${profile_args[@]}" -p ferraid-test "${cargo_test_args[@]}" --no-run --message-format=json > "$build_json"

exes_out="$(
  python3 - "$REPO_DIR" "$build_json" <<'PYEOF'
import json
import os
from pathlib import Path
import sys

repo_dir = Path(sys.argv[1]).resolve()
seen = set()
exes = []
with open(sys.argv[2], "r", encoding="utf-8") as f:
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
        if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
            resolved = str(Path(exe).resolve())
            if not Path(resolved).is_relative_to(repo_dir):
                sys.exit(f"error: test executable ({resolved}) is outside REPO_DIR ({repo_dir})")
            if resolved not in seen:
                seen.add(resolved)
                exes.append(resolved)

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
