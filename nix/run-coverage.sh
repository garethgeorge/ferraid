#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
IGNORE_REGEX='/(tests|test_support|test_seed|[^/]*_tests)(\.rs$|/)'

usage() {
  cat <<'EOF'
Usage:
  run-coverage.sh --host-only [cargo-llvm-cov args...]
  run-coverage.sh [--html <DIR>] [--include-soak] [--keep]

Modes:
  --host-only [args...]  Enter shell.nix and run host workspace coverage at opt-level=0
                         (includes ferraid-control's sim_pool_lifecycle, skips sim_soak;
                         forwards extra arguments safely, omits --workspace when
                         -p/--package is passed, and omits --summary-only when
                         --html/--open/--text/--no-report is passed).
  (default)              Combined Host + Nested-VM coverage across production crates
                         (runs conformance + dm_faults by default; skips sim_soak & dm_soak).

Options (combined mode):
  --html <DIR>           Also generate an HTML report in <DIR> via `llvm-cov show`.
  --include-soak         Also include VM tests/dm_soak in combined coverage.
  --keep                 Keep target/cov-target and target/cov-data on exit.
  -h, --help             Show this help message.
EOF
}

if [ "${1:-}" = "--host-only" ]; then
  shift
  add_workspace=1
  add_summary=1
  add_ignore=1
  no_report=0
  report_only_args=1
  skip_next=0
  for arg in "$@"; do
    if [ "$skip_next" -eq 1 ]; then
      skip_next=0
      continue
    fi
    case "$arg" in
      --)
        report_only_args=0
        break
        ;;
      -p|-p[!-]*|--package|--package=*|--workspace|--all)
        add_workspace=0
        report_only_args=0
        ;;
      --html|--open|--text|--summary-only|--lcov|--json|--cobertura|--codecov|--show-missing-lines|--skip-functions|--show-instantiations)
        case "$arg" in
          --html|--open|--text|--summary-only) add_summary=0 ;;
        esac
        ;;
      --no-report)
        add_summary=0
        add_ignore=0
        no_report=1
        ;;
      --ignore-filename-regex)
        add_ignore=0
        skip_next=1
        ;;
      --ignore-filename-regex=*)
        add_ignore=0
        ;;
      --output-dir|--output-path|--fail-under-lines|--fail-under-regions|--fail-under-functions|--fail-under-file-lines|--fail-uncovered-lines|--fail-uncovered-regions|--fail-uncovered-functions|--color)
        skip_next=1
        ;;
      --output-dir=*|--output-path=*|--fail-under-*|--fail-uncovered-*|--color=*)
        ;;
      *)
        report_only_args=0
        ;;
    esac
  done

  if [ "$add_workspace" -eq 1 ] && [ "$report_only_args" -eq 1 ]; then
    report_cmd=(cargo llvm-cov report)
    [ "$add_summary" -eq 1 ] && report_cmd+=(--summary-only)
    [ "$add_ignore" -eq 1 ] && report_cmd+=("--ignore-filename-regex=$IGNORE_REGEX")
    for arg in "$@"; do
      if [ "$arg" != "--no-report" ]; then
        report_cmd+=("$arg")
      fi
    done

    host_script=$(
      printf 'REPO_DIR=%q\nNO_REPORT=%q\n' "$REPO_DIR" "$no_report"
      printf 'report_cmd=('
      printf '%q ' "${report_cmd[@]}"
      printf ')\n'
      cat <<'EOF'
set -euo pipefail
cd "$REPO_DIR"
cargo llvm-cov --workspace --no-report
cargo llvm-cov --no-clean -p ferraid-control --test sim_pool_lifecycle --no-report -- --ignored
if [ "$NO_REPORT" -eq 0 ]; then
  "${report_cmd[@]}"
fi
EOF
    )
    exec nix-shell "$REPO_DIR/shell.nix" --run "$host_script"
  fi

  cmd=(cargo llvm-cov)
  [ "$add_workspace" -eq 1 ] && cmd+=(--workspace)
  [ "$add_summary" -eq 1 ] && cmd+=(--summary-only)
  [ "$add_ignore" -eq 1 ] && cmd+=("--ignore-filename-regex=$IGNORE_REGEX")
  cmd+=("$@")

  printf -v host_cmd '%q ' "${cmd[@]}"
  exec nix-shell "$REPO_DIR/shell.nix" --run "cd $(printf '%q' "$REPO_DIR") && $host_cmd"
fi

HTML_DIR=""
KEEP=0
INCLUDE_SOAK=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --html)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "error: --html requires a directory argument" >&2
        exit 1
      fi
      HTML_DIR="$2"
      shift 2
      ;;
    --html=*)
      HTML_DIR="${1#--html=}"
      if [ -z "$HTML_DIR" ]; then
        echo "error: --html requires a non-empty directory argument" >&2
        exit 1
      fi
      shift
      ;;
    --include-soak)
      INCLUDE_SOAK=1
      shift
      ;;
    --keep)
      KEEP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ -n "$HTML_DIR" ] && [[ "$HTML_DIR" != /* ]]; then
  HTML_DIR="$CALLER_PWD/$HTML_DIR"
fi

cd "$REPO_DIR"

COV_TARGET="$REPO_DIR/target/cov-target"
COV_DATA="$REPO_DIR/target/cov-data"

cleanup() {
  rm -f "$REPO_DIR"/default_*.profraw
  if [ "$KEEP" -eq 0 ]; then
    rm -rf "$COV_TARGET" "$COV_DATA"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$COV_TARGET" "$COV_DATA/host" "$COV_DATA/vm" "$COV_DATA/tmp"
rm -f "$COV_DATA/host.profdata" "$COV_DATA/vm.profdata" "$COV_DATA/combined.profdata"
rm -f "$REPO_DIR"/default_*.profraw

# Step 2: Build instrumented binaries and run host tests inside shell.nix.
step2_script=$(
  printf 'REPO_DIR=%q\nCOV_TARGET=%q\nCOV_DATA=%q\nINCLUDE_SOAK=%q\n' \
    "$REPO_DIR" "$COV_TARGET" "$COV_DATA" "$INCLUDE_SOAK"
  cat <<'EOF'
set -euo pipefail
cd "$REPO_DIR"
trap 'rm -f /tmp/ferraid-cov-build-*.profraw' EXIT

export CARGO_TARGET_DIR="$COV_TARGET"
export RUSTFLAGS="-C instrument-coverage"
export LLVM_PROFILE_FILE="/tmp/ferraid-cov-build-%p.profraw"

vm_test_args=(--test conformance --test dm_faults)
if [ "$INCLUDE_SOAK" -eq 1 ]; then
  vm_test_args+=(--test dm_soak)
fi

rm -f /tmp/ferraid-cov-build-*.profraw
cargo build -p ferraid-cli --bin ferraid
cargo test --workspace --no-run --message-format=json > "$COV_DATA/tmp/host_build.json"
cargo test -p ferraid-test "${vm_test_args[@]}" --no-run --message-format=json > "$COV_DATA/tmp/vm_build.json"
rm -f /tmp/ferraid-cov-build-*.profraw

python3 - "$COV_TARGET" "$COV_DATA" <<'PYEOF'
import json
import os
import sys

cov_target = sys.argv[1]
cov_data = sys.argv[2]
tmp_dir = os.path.join(cov_data, "tmp")

ferraid_bin = os.path.join(cov_target, "debug", "ferraid")
if not (os.path.isfile(ferraid_bin) and os.access(ferraid_bin, os.X_OK)):
    print(f"error: expected binary not found or not executable: {ferraid_bin}", file=sys.stderr)
    sys.exit(1)


def parse_test_exes(json_path, integration_only=False):
    exes = []
    with open(json_path, "r", encoding="utf-8") as f:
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
            if integration_only and msg.get("target", {}).get("kind") != ["test"]:
                continue
            exe = msg.get("executable")
            if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
                exes.append(exe)
    return exes


host_exes = parse_test_exes(os.path.join(tmp_dir, "host_build.json"), integration_only=False)
vm_exes_raw = parse_test_exes(os.path.join(tmp_dir, "vm_build.json"), integration_only=True)

vm_exes = []
vm_seen = set()
for exe in vm_exes_raw:
    if exe not in vm_seen:
        vm_seen.add(exe)
        vm_exes.append(exe)

if not vm_exes:
    print("error: no ferraid-test executables found in vm_build.json", file=sys.stderr)
    sys.exit(1)

objects = []
obj_seen = set()
for obj in [ferraid_bin, *host_exes, *vm_exes]:
    if obj not in obj_seen:
        obj_seen.add(obj)
        objects.append(obj)

with open(os.path.join(tmp_dir, "objects.txt"), "w", encoding="utf-8") as f:
    for obj in objects:
        f.write(obj + "\n")

with open(os.path.join(tmp_dir, "vm_exes.txt"), "w", encoding="utf-8") as f:
    for exe in vm_exes:
        f.write(exe + "\n")
PYEOF

rm -rf "$COV_DATA/host"
mkdir -p "$COV_DATA/host"
export LLVM_PROFILE_FILE="$COV_DATA/host/host-%p-%m.profraw"
# Run fast workspace tests (skips #[ignore] sim_soak to avoid __profc_* thread contention),
# then run single-threaded sim_pool_lifecycle explicitly.
cargo test --workspace
cargo test -p ferraid-control --test sim_pool_lifecycle -- --ignored
EOF
)
nix-shell "$REPO_DIR/shell.nix" --run "$step2_script"

# Step 3: Run VM conformance tests from the host shell (outside nix-shell).
while IFS= read -r exe; do
  [ -n "$exe" ] || continue
  bin_dir="$(dirname "$(dirname "$exe")")"
  if [ ! "$COV_TARGET/debug/ferraid" -ef "$bin_dir/ferraid" ]; then
    ln -f "$COV_TARGET/debug/ferraid" "$bin_dir/ferraid"
  fi
done < "$COV_DATA/tmp/vm_exes.txt"

rm -rf "$COV_DATA/vm"
mkdir -p "$COV_DATA/vm"

python3 - "$REPO_DIR" "$COV_TARGET" "$COV_DATA" <<'PYEOF'
import os
import shlex
import subprocess
import sys

repo_dir, cov_target, cov_data = sys.argv[1], sys.argv[2], sys.argv[3]
ferraid_bin = os.path.join(cov_target, "debug", "ferraid")
cov_vm_dir = os.path.join(cov_data, "vm")
vm_exes_path = os.path.join(cov_data, "tmp", "vm_exes.txt")

with open(vm_exes_path, "r", encoding="utf-8") as f:
    vm_exes = [line.strip() for line in f if line.strip()]

if not vm_exes:
    print("error: vm_exes.txt is empty", file=sys.stderr)
    sys.exit(1)

lines = [
    "set -euo pipefail",
    f"touch {shlex.quote(cov_vm_dir)}/.write_check && rm -f {shlex.quote(cov_vm_dir)}/.write_check",
    "mkdir -p /run/ferraid-bin",
    f"cp -f {shlex.quote(ferraid_bin)} /run/ferraid-bin/ferraid && chmod 0755 /run/ferraid-bin/ferraid",
    "export FERRAID_BIN=/run/ferraid-bin/ferraid",
    "mkdir -p /tmp/cov-vm && chmod 1777 /tmp/cov-vm",
    'export LLVM_PROFILE_FILE="/tmp/cov-vm/vm-%p-%m.profraw"',
    "/run/ferraid-bin/ferraid --help >/dev/null",
    "rc=0",
]
for exe in vm_exes:
    lines.append(f"{shlex.quote(exe)} --ignored --test-threads=1 || rc=1")
lines.extend([
    "shopt -s nullglob",
    "profraws=(/tmp/cov-vm/*.profraw)",
    'if [ "${#profraws[@]}" -gt 0 ]; then',
    f'  cp -f "${{profraws[@]}}" {shlex.quote(cov_vm_dir)}/',
    "fi",
    "sync",
    'exit "$rc"',
    "",
])

vm_cmd = "\n".join(lines)
res = subprocess.run([os.path.join(repo_dir, "nix", "run-vm.sh"), vm_cmd])
sys.exit(res.returncode)
PYEOF

# Step 4: Merge host + VM profile data and generate reports inside shell.nix.
step4_script=$(
  printf 'REPO_DIR=%q\nCOV_DATA=%q\nHTML_DIR=%q\nIGNORE_REGEX=%q\n' \
    "$REPO_DIR" "$COV_DATA" "$HTML_DIR" "$IGNORE_REGEX"
  cat <<'EOF'
set -euo pipefail
cd "$REPO_DIR"

find "$COV_DATA/host" -maxdepth 1 -type f -name '*.profraw' | sort > "$COV_DATA/tmp/host_profraws.txt"
if [ ! -s "$COV_DATA/tmp/host_profraws.txt" ]; then
  echo "error: no host .profraw files found in $COV_DATA/host" >&2
  exit 1
fi
"$LLVM_PROFDATA" merge -sparse --input-files="$COV_DATA/tmp/host_profraws.txt" -o "$COV_DATA/host.profdata"

find "$COV_DATA/vm" -maxdepth 1 -type f -name '*.profraw' | sort > "$COV_DATA/tmp/vm_profraws.txt"
if [ ! -s "$COV_DATA/tmp/vm_profraws.txt" ]; then
  echo "error: no vm .profraw files found in $COV_DATA/vm" >&2
  exit 1
fi
"$LLVM_PROFDATA" merge -sparse --input-files="$COV_DATA/tmp/vm_profraws.txt" -o "$COV_DATA/vm.profdata"

"$LLVM_PROFDATA" merge -sparse "$COV_DATA/host.profdata" "$COV_DATA/vm.profdata" -o "$COV_DATA/combined.profdata"

mapfile -t objects < "$COV_DATA/tmp/objects.txt"
if [ "${#objects[@]}" -eq 0 ]; then
  echo "error: no objects found in $COV_DATA/tmp/objects.txt" >&2
  exit 1
fi

obj_args=("${objects[0]}")
for obj in "${objects[@]:1}"; do
  obj_args+=(-object "$obj")
done

src_dirs=(
  "$REPO_DIR/crates/ferraid-parity/src"
  "$REPO_DIR/crates/ferraid-core/src"
  "$REPO_DIR/crates/ferraid-proto/src"
  "$REPO_DIR/crates/ferraid-datapath/src"
  "$REPO_DIR/crates/ferraid-control/src"
  "$REPO_DIR/crates/ferraid-cli/src"
)

echo "=== Combined Coverage Report (Host + Nested-VM) ==="
"$LLVM_COV" report "${obj_args[@]}" \
  -instr-profile="$COV_DATA/combined.profdata" \
  "--ignore-filename-regex=$IGNORE_REGEX" \
  "${src_dirs[@]}"

if [ -n "$HTML_DIR" ]; then
  mkdir -p "$HTML_DIR"
  echo "=== Generating HTML coverage report in $HTML_DIR ==="
  "$LLVM_COV" show "${obj_args[@]}" \
    -instr-profile="$COV_DATA/combined.profdata" \
    -format=html \
    -output-dir="$HTML_DIR" \
    "--ignore-filename-regex=$IGNORE_REGEX" \
    "${src_dirs[@]}"
fi
EOF
)
nix-shell "$REPO_DIR/shell.nix" --run "$step4_script"

if [ "$KEEP" -eq 1 ]; then
  echo "Kept coverage artifacts in $COV_TARGET and $COV_DATA"
fi
