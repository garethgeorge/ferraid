#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"

if [ -z "${LIBCLANG_PATH:-}" ]; then
  clang_lib="$(ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true)"
  if [ -n "$clang_lib" ]; then
    export LIBCLANG_PATH="$clang_lib"
  elif [ -d /etc/current-system-sw/lib ]; then
    export LIBCLANG_PATH="/etc/current-system-sw/lib"
  fi
fi

HOST_TRIPLE="$(rustc -vV | sed -n 's/^host: //p')"
if [ -z "$HOST_TRIPLE" ]; then
  echo "error: failed to determine rustc host triple" >&2
  exit 1
fi

# Exact compiler flags matching cargo-bolero 0.13.4 (src/project.rs + src/libfuzzer.rs)
# on Linux + Rust >= 1.59 + LLVM >= 13.
LIBFUZZER_RUSTFLAGS="--cfg fuzzing -Cpasses=sancov-module --cfg fuzzing_libfuzzer -Cllvm-args=-sanitizer-coverage-inline-8bit-counters -Cllvm-args=-sanitizer-coverage-level=4 -Cllvm-args=-sanitizer-coverage-pc-table -Cllvm-args=-sanitizer-coverage-trace-compares -Cllvm-args=-sanitizer-coverage-stack-depth"

IGNORE_REGEX='/(tests|test_support|test_seed|[^/]*_tests)(\.rs$|/)'

usage() {
  cat <<'EOF'
Usage:
  scripts/bolero.sh list [--pkg PKG]
  scripts/bolero.sh run [--asan] [--pkg PKG] [--jobs N|-j N] [--time DUR|-T DUR] <target> [libfuzzer/bolero args...]
  scripts/bolero.sh explore [--asan] [--pkg PKG] [--time DUR] [--jobs N] <target> [libfuzzer/bolero args...]
  scripts/bolero.sh minimize [--asan] [--pkg PKG] [--time SECS] <target> <crash_file> <name>
  scripts/bolero.sh reduce [--novel] [--pkg PKG] <target>
  scripts/bolero.sh cov [--pkg PKG] [--html DIR] [--checked-in-only] <target>

Defaults:
  --pkg      ferraid-fuzz
  run        --jobs 1, --timeout 10s
  explore    --time 5m --jobs 4
  minimize   --time 15 (seconds)
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

require_value() {
  local flag="$1"
  local remaining="$2"
  if [ "$remaining" -lt 2 ]; then
    die "$flag requires a value"
  fi
}

check_no_whitespace() {
  local label="$1"
  local value="$2"
  if [[ "$value" =~ [[:space:]] ]]; then
    die "$label must not contain whitespace (bolero-libfuzzer splits BOLERO_LIBFUZZER_ARGS on spaces): '$value'"
  fi
}

parse_duration_secs() {
  python3 - "$1" <<'PYEOF'
import math
import re
import sys

raw = sys.argv[1].strip()
if not raw:
    sys.exit("empty duration")

if re.fullmatch(r"[0-9]+", raw):
    val = int(raw)
    if val < 1:
        sys.exit(f"duration must be >= 1s: {raw}")
    print(val)
    sys.exit(0)

pos = 0
total = 0.0
token_re = re.compile(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)")
units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
while pos < len(raw):
    m = token_re.match(raw, pos)
    if not m:
        sys.exit(f"invalid duration '{raw}' (expected seconds or combinations of ms/s/m/h, e.g. 30s, 5m, 1m30s)")
    total += float(m.group(1)) * units[m.group(2)]
    pos = m.end()

secs = max(1, int(math.ceil(total)))
print(secs)
PYEOF
}

safe_target_name() {
  python3 - "$1" <<'PYEOF'
import re
import sys

print(re.sub(r"[^a-zA-Z0-9_-]", "_", sys.argv[1]))
PYEOF
}

rel_to_repo() {
  python3 - "$REPO_DIR" "$1" <<'PYEOF'
import os
import sys

repo, path = sys.argv[1], sys.argv[2]
try:
    rel = os.path.relpath(path, repo)
    if not rel.startswith(".."):
        print(rel)
    else:
        print(path)
except ValueError:
    print(path)
PYEOF
}

build_rustflags() {
  local mode="$1" # stable | asan | cov
  local inherited="${2:-}"
  local flags="$LIBFUZZER_RUSTFLAGS"
  case "$mode" in
    stable) ;;
    asan)
      flags="$flags -Zsanitizer=address"
      ;;
    cov)
      flags="$flags -C instrument-coverage"
      ;;
    *)
      die "internal error: unknown build mode '$mode'"
      ;;
  esac
  if [ -n "$inherited" ]; then
    flags="$flags $inherited"
  fi
  printf '%s' "$flags"
}

# Discover Bolero targets in a package without sancov-module link failures on
# non-Bolero test binaries (e.g. empty ferraid-fuzz lib or ferraid-parity lib).
# When filter is non-empty, resolves exact test_name or unique ::<filter> suffix
# and outputs 6 lines:
#   cargo_kind
#   cargo_name
#   test_name
#   work_dir
#   is_harnessed (true|false)
#   safe_name
# When filter is empty (list mode), outputs tab-separated rows:
#   test_name<TAB>work_dir<TAB>cargo_kind<TAB>cargo_name<TAB>is_harnessed
discover_targets() {
  local pkg="$1"
  local filter="${2:-}"
  local build_json
  build_json="$(mktemp "${TMPDIR:-/tmp}/ferraid-bolero-discover.XXXXXX")"
  trap "rm -f $(printf '%q' "$build_json")" RETURN

  cargo test \
    --manifest-path "$REPO_DIR/Cargo.toml" \
    --package "$pkg" \
    --lib --tests \
    --no-run \
    --message-format=json > "$build_json"

  python3 - "$build_json" "$pkg" "$filter" <<'PYEOF'
import json
import os
import re
import subprocess
import sys

build_json_path, pkg, target_filter = sys.argv[1], sys.argv[2], sys.argv[3]

test_bins = []
seen_exes = set()
with open(build_json_path, "r", encoding="utf-8") as f:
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
        exe = msg.get("executable")
        if not exe or exe in seen_exes or not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            continue
        target = msg.get("target", {})
        kinds = target.get("kind", [])
        if "lib" in kinds:
            cargo_kind = "lib"
        elif "test" in kinds:
            cargo_kind = "test"
        elif "bin" in kinds:
            cargo_kind = "bin"
        else:
            continue
        seen_exes.add(exe)
        test_bins.append((exe, cargo_kind, target.get("name", "")))

if not test_bins:
    sys.exit(f"error: no test binaries found in package '{pkg}'")

def parse_bolero_lines(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "__bolero_target" in obj and "test_name" in obj and "work_dir" in obj:
            out.append(obj)
    return out

env = os.environ.copy()
env["CARGO_BOLERO_SELECT"] = "all"

discovered = []
seen_targets = set()

for exe, cargo_kind, cargo_name in test_bins:
    # Probe test names without executing tests; for unharnessed binaries,
    # CARGO_BOLERO_SELECT=all prints the target JSON and exits immediately.
    probe = subprocess.run(
        [exe, "--list", "--format=terse"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    direct_targets = parse_bolero_lines(probe.stdout)
    if direct_targets:
        for obj in direct_targets:
            key = (obj["test_name"], obj["work_dir"], cargo_kind, cargo_name)
            if key not in seen_targets:
                seen_targets.add(key)
                discovered.append((cargo_kind, cargo_name, obj))
        continue

    listed_tests = []
    for line in probe.stdout.splitlines():
        if line.endswith(": test"):
            listed_tests.append(line[:-len(": test")])

    if not listed_tests:
        continue

    if target_filter:
        candidates = [
            name for name in listed_tests
            if name == target_filter or name.endswith("::" + target_filter)
        ]
        for cand in candidates:
            run = subprocess.run(
                [exe, cand, "--exact", "--nocapture", "--include-ignored"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for obj in parse_bolero_lines(run.stdout):
                key = (obj["test_name"], obj["work_dir"], cargo_kind, cargo_name)
                if key not in seen_targets:
                    seen_targets.add(key)
                    discovered.append((cargo_kind, cargo_name, obj))
    else:
        run = subprocess.run(
            [exe, "--nocapture"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for obj in parse_bolero_lines(run.stdout):
            key = (obj["test_name"], obj["work_dir"], cargo_kind, cargo_name)
            if key not in seen_targets:
                seen_targets.add(key)
                discovered.append((cargo_kind, cargo_name, obj))

discovered.sort(key=lambda item: (item[2]["test_name"], item[0], item[1]))

if not target_filter:
    for cargo_kind, cargo_name, obj in discovered:
        is_h = "true" if obj.get("is_harnessed", True) else "false"
        print(f"{obj['test_name']}\t{obj['work_dir']}\t{cargo_kind}\t{cargo_name}\t{is_h}")
    sys.exit(0)

exact = [item for item in discovered if item[2]["test_name"] == target_filter]
if len(exact) == 1:
    chosen = exact[0]
elif len(exact) > 1:
    print(f"error: ambiguous exact Bolero target '{target_filter}' in package '{pkg}':", file=sys.stderr)
    for cargo_kind, cargo_name, obj in exact:
        print(f"  {obj['test_name']} ({cargo_kind}:{cargo_name}) -> {obj['work_dir']}", file=sys.stderr)
    sys.exit(1)
else:
    suffix = [item for item in discovered if item[2]["test_name"].endswith("::" + target_filter)]
    if len(suffix) == 1:
        chosen = suffix[0]
    elif len(suffix) > 1:
        print(f"error: ambiguous Bolero target suffix '{target_filter}' in package '{pkg}'; specify full test name:", file=sys.stderr)
        for cargo_kind, cargo_name, obj in suffix:
            print(f"  {obj['test_name']} ({cargo_kind}:{cargo_name}) -> {obj['work_dir']}", file=sys.stderr)
        sys.exit(1)
    else:
        print(
            f"error: no Bolero target matched '{target_filter}' in package '{pkg}' "
            f"(run './scripts/bolero.sh list --pkg {pkg}' to list targets)",
            file=sys.stderr,
        )
        sys.exit(1)

cargo_kind, cargo_name, obj = chosen
test_name = obj["test_name"]
work_dir = obj["work_dir"]
is_h = "true" if obj.get("is_harnessed", True) else "false"
safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", test_name)

for field in (cargo_kind, cargo_name, test_name, work_dir, is_h, safe_name):
    if "\n" in field or "\r" in field:
        sys.exit(f"error: unexpected newline in target metadata: {field!r}")
    print(field)
PYEOF
}

# Build ONLY the owning Cargo test binary (--lib / --test <name> / --bin <name>)
# with exact cargo-bolero 0.13.4 libFuzzer flags into shared target/fuzz/{stable,asan,cov}.
build_libfuzzer_exe() {
  local pkg="$1"
  local cargo_kind="$2"
  local cargo_name="$3"
  local mode="$4" # stable | asan | cov

  local profile target_dir
  case "$mode" in
    stable)
      profile="fuzz"
      target_dir="$REPO_DIR/target/fuzz/stable"
      ;;
    asan)
      profile="fuzz"
      target_dir="$REPO_DIR/target/fuzz/asan"
      ;;
    cov)
      profile="fuzz-cov"
      target_dir="$REPO_DIR/target/fuzz/cov"
      ;;
    *)
      die "internal error: unknown mode '$mode'"
      ;;
  esac

  local target_selector=()
  case "$cargo_kind" in
    lib) target_selector=(--lib) ;;
    test) target_selector=(--test "$cargo_name") ;;
    bin) target_selector=(--bin "$cargo_name") ;;
    *) die "internal error: unsupported cargo target kind '$cargo_kind'" ;;
  esac

  local rf rdf
  rf="$(build_rustflags "$mode" "${RUSTFLAGS:-}")"
  rdf="$(build_rustflags "$mode" "${RUSTDOCFLAGS:-}")"

  local build_json
  build_json="$(mktemp "${TMPDIR:-/tmp}/ferraid-bolero-build.XXXXXX")"
  trap "rm -f $(printf '%q' "$build_json")" RETURN

  local env_args=(
    "RUSTFLAGS=$rf"
    "RUSTDOCFLAGS=$rdf"
    "BOLERO_FUZZER=libfuzzer"
  )
  if [ "$mode" = "asan" ]; then
    env_args+=("RUSTC_BOOTSTRAP=1")
  fi

  env "${env_args[@]}" cargo test \
    --manifest-path "$REPO_DIR/Cargo.toml" \
    --package "$pkg" \
    "${target_selector[@]}" \
    --target "$HOST_TRIPLE" \
    --profile "$profile" \
    --target-dir "$target_dir" \
    --no-run \
    --message-format=json > "$build_json"

  python3 - "$build_json" "$cargo_kind" "$cargo_name" <<'PYEOF'
import json
import os
import sys

build_json_path, want_kind, want_name = sys.argv[1], sys.argv[2], sys.argv[3]
matches = []
with open(build_json_path, "r", encoding="utf-8") as f:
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
        exe = msg.get("executable")
        if not exe or not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            continue
        target = msg.get("target", {})
        kinds = target.get("kind", [])
        name = target.get("name", "")
        if want_kind in kinds and (want_kind == "lib" or name == want_name):
            matches.append(exe)

if not matches:
    sys.exit(f"error: failed to locate built libFuzzer executable for {want_kind}:{want_name}")
print(matches[-1])
PYEOF
}

# Execute a compiled libFuzzer test binary with exact libtest harness handling.
# Note: C++ libFuzzer FuzzerCommand.h checks getenv("BOLERO_LIBTEST_HARNESS") != NULL,
# so non-harnessed targets MUST unset it (never set to "0").
run_fuzzer_exe() {
  local exe="$1"
  local test_name="$2"
  local is_harnessed="$3"
  local lf_args="$4"

  if [ "$is_harnessed" = "true" ]; then
    BOLERO_LIBTEST_HARNESS=1 \
    BOLERO_TEST_NAME="$test_name" \
    BOLERO_LIBFUZZER_ARGS="$lf_args" \
      "$exe" "$test_name" --exact --nocapture --quiet --test-threads 1
  else
    env -u BOLERO_LIBTEST_HARNESS -u BOLERO_TEST_NAME \
      BOLERO_LIBFUZZER_ARGS="$lf_args" \
      "$exe"
  fi
}

cmd_list() {
  local pkg="ferraid-fuzz"
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --pkg|-p|--package)
        require_value "$1" "$#"
        pkg="$2"
        shift 2
        ;;
      --pkg=*|--package=*)
        pkg="${1#*=}"
        [ -n "$pkg" ] || die "--pkg requires a non-empty value"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "unknown argument to 'list': $1"
        ;;
    esac
  done

  local output
  output="$(discover_targets "$pkg" "")"
  if [ -z "$output" ]; then
    echo "No Bolero targets found in package '$pkg'." >&2
    exit 0
  fi

  while IFS=$'\t' read -r test_name work_dir _kind _name _harnessed; do
    [ -n "$test_name" ] || continue
    printf '%-58s %s\n' "$test_name" "$(rel_to_repo "$work_dir")"
  done <<< "$output"
}

cmd_run_or_explore() {
  local subcmd="$1"
  shift

  local pkg="ferraid-fuzz"
  local asan=0
  local jobs=1
  local time_dur=""
  local timeout_dur="10s"
  local runs=""
  local seed=""
  local max_len=""
  local target=""
  local extra_engine_args=()
  local end_opts=0

  if [ "$subcmd" = "explore" ]; then
    time_dur="5m"
    jobs=4
  fi

  while [ "$#" -gt 0 ]; do
    if [ "$end_opts" -eq 1 ]; then
      extra_engine_args+=("$1")
      shift
      continue
    fi
    case "$1" in
      --)
        end_opts=1
        shift
        ;;
      --asan)
        asan=1
        shift
        ;;
      --pkg|-p|--package)
        require_value "$1" "$#"
        pkg="$2"
        shift 2
        ;;
      --pkg=*|--package=*)
        pkg="${1#*=}"
        [ -n "$pkg" ] || die "--pkg requires a non-empty value"
        shift
        ;;
      --jobs|-j)
        require_value "$1" "$#"
        jobs="$2"
        shift 2
        ;;
      --jobs=*)
        jobs="${1#*=}"
        shift
        ;;
      -j[0-9]*)
        jobs="${1#-j}"
        shift
        ;;
      --time|-T)
        require_value "$1" "$#"
        time_dur="$2"
        shift 2
        ;;
      --time=*)
        time_dur="${1#*=}"
        shift
        ;;
      -T?*)
        time_dur="${1#-T}"
        shift
        ;;
      --runs|-r)
        require_value "$1" "$#"
        runs="$2"
        shift 2
        ;;
      --runs=*)
        runs="${1#*=}"
        shift
        ;;
      -r[0-9]*)
        runs="${1#-r}"
        shift
        ;;
      --seed|-S)
        require_value "$1" "$#"
        seed="$2"
        shift 2
        ;;
      --seed=*)
        seed="${1#*=}"
        shift
        ;;
      --max-input-length|-l)
        require_value "$1" "$#"
        max_len="$2"
        shift 2
        ;;
      --max-input-length=*)
        max_len="${1#*=}"
        shift
        ;;
      --timeout)
        require_value "$1" "$#"
        timeout_dur="$2"
        shift 2
        ;;
      --timeout=*)
        timeout_dur="${1#*=}"
        shift
        ;;
      --engine-args|-E)
        require_value "$1" "$#"
        extra_engine_args+=("$2")
        shift 2
        ;;
      --engine-args=*)
        extra_engine_args+=("${1#*=}")
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      -*)
        extra_engine_args+=("$1")
        shift
        ;;
      *)
        if [ -z "$target" ]; then
          target="$1"
        else
          extra_engine_args+=("$1")
        fi
        shift
        ;;
    esac
  done

  [ -n "$target" ] || die "'$subcmd' requires a <target> argument"
  [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer, got '$jobs'"
  if [ -n "$runs" ] && ! [[ "$runs" =~ ^[0-9]+$ ]]; then
    die "--runs must be a non-negative integer, got '$runs'"
  fi

  local timeout_secs
  timeout_secs="$(parse_duration_secs "$timeout_dur")"
  local time_secs=""
  if [ -n "$time_dur" ]; then
    time_secs="$(parse_duration_secs "$time_dur")"
  fi

  local resolved_out
  resolved_out="$(discover_targets "$pkg" "$target")"
  mapfile -t resolved <<< "$resolved_out"
  local cargo_kind="${resolved[0]}"
  local cargo_name="${resolved[1]}"
  local test_name="${resolved[2]}"
  local work_dir="${resolved[3]}"
  local is_harnessed="${resolved[4]}"
  local safe_name="${resolved[5]}"

  local mode="stable"
  [ "$asan" -eq 1 ] && mode="asan"

  local exe
  exe="$(build_libfuzzer_exe "$pkg" "$cargo_kind" "$cargo_name" "$mode")"

  local corpus_dir="$REPO_DIR/target/fuzz-corpus/$safe_name"
  local crashes_dir="$REPO_DIR/target/fuzz-crashes/$safe_name"
  local logs_dir="$REPO_DIR/target/fuzz-logs/$safe_name"
  mkdir -p "$corpus_dir" "$crashes_dir" "$logs_dir"

  local lf_args=(
    "$corpus_dir"
    "$crashes_dir"
    "-artifact_prefix=$crashes_dir/"
    "-timeout=$timeout_secs"
  )
  [ -n "$seed" ] && lf_args+=("-seed=$seed")
  [ -n "$runs" ] && lf_args+=("-runs=$runs")
  [ -n "$time_secs" ] && lf_args+=("-max_total_time=$time_secs")
  [ -n "$max_len" ] && lf_args+=("-max_len=$max_len")
  if [ "$jobs" -gt 1 ]; then
    lf_args+=("-jobs=$jobs" "-workers=$jobs")
  fi
  [ -d "$work_dir/corpus" ] && lf_args+=("$work_dir/corpus")
  [ -d "$work_dir/crashes" ] && lf_args+=("$work_dir/crashes")
  [ -f "$work_dir/dict" ] && lf_args+=("-dict=$work_dir/dict")
  if [ "${#extra_engine_args[@]}" -gt 0 ]; then
    lf_args+=("${extra_engine_args[@]}")
  fi

  local arg
  for arg in "${lf_args[@]}"; do
    check_no_whitespace "libFuzzer arg" "$arg"
  done

  local lf_args_str
  lf_args_str="$(IFS=' '; printf '%s' "${lf_args[*]}")"

  # Run inside target/fuzz-logs/<safe>/ so worker fuzz-*.log files never touch repo root.
  cd "$logs_dir"
  run_fuzzer_exe "$exe" "$test_name" "$is_harnessed" "$lf_args_str"
}

cmd_minimize() {
  local pkg="ferraid-fuzz"
  local asan=0
  local time_dur="15"
  local pos=()

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --asan)
        asan=1
        shift
        ;;
      --pkg|-p|--package)
        require_value "$1" "$#"
        pkg="$2"
        shift 2
        ;;
      --pkg=*|--package=*)
        pkg="${1#*=}"
        [ -n "$pkg" ] || die "--pkg requires a non-empty value"
        shift
        ;;
      --time|-T)
        require_value "$1" "$#"
        time_dur="$2"
        shift 2
        ;;
      --time=*)
        time_dur="${1#*=}"
        shift
        ;;
      -T?*)
        time_dur="${1#-T}"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      -*)
        die "unknown option to 'minimize': $1"
        ;;
      *)
        pos+=("$1")
        shift
        ;;
    esac
  done

  if [ "${#pos[@]}" -ne 3 ]; then
    die "'minimize' requires 3 positional arguments: <target> <crash_file> <name>"
  fi

  local target="${pos[0]}"
  local crash_file="${pos[1]}"
  local name="${pos[2]}"

  if [[ "$crash_file" != /* ]] && [ ! -f "$crash_file" ] && [ -f "$CALLER_PWD/$crash_file" ]; then
    crash_file="$CALLER_PWD/$crash_file"
  fi
  [ -f "$crash_file" ] || die "crash file not found: $crash_file"

  local crash_abs
  crash_abs="$(realpath "$crash_file")"
  check_no_whitespace "crash file path" "$crash_abs"

  if [ -z "$name" ] || [ "$name" = "." ] || [ "$name" = ".." ] || [[ "$name" == *"/"* ]] || [[ "$name" == *".."* ]]; then
    die "invalid crash name '$name' (must be a single filename without '/' or '..')"
  fi
  if [[ "$name" == -* ]]; then
    die "invalid crash name '$name' (must not start with '-')"
  fi
  check_no_whitespace "crash name" "$name"

  local time_secs
  time_secs="$(parse_duration_secs "$time_dur")"

  local resolved_out
  resolved_out="$(discover_targets "$pkg" "$target")"
  mapfile -t resolved <<< "$resolved_out"
  local cargo_kind="${resolved[0]}"
  local cargo_name="${resolved[1]}"
  local test_name="${resolved[2]}"
  local work_dir="${resolved[3]}"
  local is_harnessed="${resolved[4]}"
  local safe_name="${resolved[5]}"

  local out="$work_dir/crashes/$name"
  check_no_whitespace "output crash path" "$out"

  local mode="stable"
  [ "$asan" -eq 1 ] && mode="asan"

  local exe
  exe="$(build_libfuzzer_exe "$pkg" "$cargo_kind" "$cargo_name" "$mode")"

  local logs_dir="$REPO_DIR/target/fuzz-logs/$safe_name"
  mkdir -p "$logs_dir"

  local tmp_out
  tmp_out="$(mktemp "$logs_dir/.min-${name}.XXXXXX")"
  rm -f "$tmp_out"
  trap "rm -f $(printf '%q' "$tmp_out")" EXIT
  check_no_whitespace "temp output crash path" "$tmp_out"

  local lf_args="-minimize_crash=1 -max_total_time=$time_secs -exact_artifact_path=$tmp_out $crash_abs"
  (
    cd "$logs_dir"
    run_fuzzer_exe "$exe" "$test_name" "$is_harnessed" "$lf_args"
  )

  if [ ! -f "$tmp_out" ]; then
    die "libFuzzer exited 0 but did not write minimized artifact to $tmp_out"
  fi

  mkdir -p "$work_dir/crashes"
  mv -f "$tmp_out" "$out"

  local bytes
  bytes="$(wc -c < "$out" | tr -d '[:space:]')"
  echo "Minimized crash saved to $(rel_to_repo "$out") ($bytes bytes)."
  echo "Replay with: cargo test -p $pkg $test_name -- --exact"
}

cmd_reduce() {
  local pkg="ferraid-fuzz"
  local novel=0
  local target=""

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --novel)
        novel=1
        shift
        ;;
      --pkg|-p|--package)
        require_value "$1" "$#"
        pkg="$2"
        shift 2
        ;;
      --pkg=*|--package=*)
        pkg="${1#*=}"
        [ -n "$pkg" ] || die "--pkg requires a non-empty value"
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      -*)
        die "unknown option to 'reduce': $1"
        ;;
      *)
        if [ -z "$target" ]; then
          target="$1"
        else
          die "unexpected extra argument to 'reduce': $1"
        fi
        shift
        ;;
    esac
  done

  [ -n "$target" ] || die "'reduce' requires a <target> argument"

  local resolved_out
  resolved_out="$(discover_targets "$pkg" "$target")"
  mapfile -t resolved <<< "$resolved_out"
  local cargo_kind="${resolved[0]}"
  local cargo_name="${resolved[1]}"
  local test_name="${resolved[2]}"
  local work_dir="${resolved[3]}"
  local is_harnessed="${resolved[4]}"
  local safe_name="${resolved[5]}"

  local corpus_dir="$REPO_DIR/target/fuzz-corpus/$safe_name"
  if [ ! -d "$corpus_dir" ] || [ -z "$(find "$corpus_dir" -maxdepth 1 -type f -print -quit)" ]; then
    echo "No working corpus files found in $(rel_to_repo "$corpus_dir"); nothing to reduce."
    exit 0
  fi

  local exe
  exe="$(build_libfuzzer_exe "$pkg" "$cargo_kind" "$cargo_name" "stable")"

  mkdir -p "$REPO_DIR/target/fuzz-corpus"
  local tmp_root
  tmp_root="$(mktemp -d "$REPO_DIR/target/fuzz-corpus/.reduce-tmp-${safe_name}.XXXXXX")"
  trap "rm -rf $(printf '%q' "$tmp_root")" EXIT

  check_no_whitespace "temp dir" "$tmp_root"
  check_no_whitespace "working corpus dir" "$corpus_dir"

  if [ "$novel" -eq 0 ]; then
    local before_count after_count
    before_count="$(find "$corpus_dir" -maxdepth 1 -type f | wc -l | tr -d '[:space:]')"
    local merged_dir="$tmp_root/merged"
    mkdir -p "$merged_dir"

    (
      cd "$tmp_root"
      run_fuzzer_exe "$exe" "$test_name" "$is_harnessed" "-merge=1 $merged_dir $corpus_dir"
    )

    local backup_dir="$tmp_root/old"
    mv "$corpus_dir" "$backup_dir"
    if ! mv "$merged_dir" "$corpus_dir"; then
      mv "$backup_dir" "$corpus_dir" || true
      die "failed to swap reduced corpus into $corpus_dir"
    fi
    rm -rf "$backup_dir"

    after_count="$(find "$corpus_dir" -maxdepth 1 -type f | wc -l | tr -d '[:space:]')"
    echo "Reduced $(rel_to_repo "$corpus_dir"): $before_count -> $after_count files (checked-in seeds untouched)."
  else
    local base_dir="$tmp_root/base"
    local novel_dir="$REPO_DIR/target/fuzz-novel/$safe_name"
    local manifest="$tmp_root/baseline.json"
    mkdir -p "$base_dir"

    python3 - "$work_dir/corpus" "$base_dir" "$manifest" <<'PYEOF'
import hashlib
import json
import os
import shutil
import sys

checked_in_dir, base_dir, manifest_path = sys.argv[1], sys.argv[2], sys.argv[3]
names = []
hashes = []

if os.path.isdir(checked_in_dir):
    for entry in sorted(os.listdir(checked_in_dir)):
        src = os.path.join(checked_in_dir, entry)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(base_dir, entry)
        shutil.copy2(src, dst)
        h = hashlib.sha256()
        with open(src, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        names.append(entry)
        hashes.append(h.hexdigest())

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump({"names": names, "hashes": hashes}, f)
PYEOF

    (
      cd "$tmp_root"
      run_fuzzer_exe "$exe" "$test_name" "$is_harnessed" "-merge=1 $base_dir $corpus_dir"
    )

    rm -rf "$novel_dir"
    mkdir -p "$novel_dir"

    python3 - "$base_dir" "$manifest" "$novel_dir" "$work_dir/corpus" "$REPO_DIR" <<'PYEOF'
import hashlib
import json
import os
import shutil
import sys

base_dir, manifest_path, novel_dir, checked_in_dir, repo_dir = sys.argv[1:6]

with open(manifest_path, "r", encoding="utf-8") as f:
    baseline = json.load(f)

baseline_names = set(baseline["names"])
baseline_hashes = set(baseline["hashes"])

novel_files = []
for entry in sorted(os.listdir(base_dir)):
    src = os.path.join(base_dir, entry)
    if not os.path.isfile(src):
        continue
    if entry in baseline_names:
        continue
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest in baseline_hashes:
        continue
    baseline_hashes.add(digest)
    dst = os.path.join(novel_dir, entry)
    shutil.copy2(src, dst)
    novel_files.append((entry, os.path.getsize(dst)))

def rel(p):
    try:
        r = os.path.relpath(p, repo_dir)
        return r if not r.startswith("..") else p
    except ValueError:
        return p

if not novel_files:
    print(f"No novel coverage-adding seeds found beyond checked-in {rel(checked_in_dir)}.")
else:
    print(f"Found {len(novel_files)} novel seed(s) in {rel(novel_dir)}/:")
    rel_novel = rel(novel_dir)
    rel_checked = rel(checked_in_dir)
    for name, size in novel_files:
        print(f"  cp {rel_novel}/{name} {rel_checked}/reg_<descriptive_name>   # {size} bytes")
PYEOF
  fi
}

cmd_cov() {
  local pkg="ferraid-fuzz"
  local html_dir=""
  local checked_in_only=0
  local target=""

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --pkg|-p|--package)
        require_value "$1" "$#"
        pkg="$2"
        shift 2
        ;;
      --pkg=*|--package=*)
        pkg="${1#*=}"
        [ -n "$pkg" ] || die "--pkg requires a non-empty value"
        shift
        ;;
      --html)
        require_value "$1" "$#"
        html_dir="$2"
        shift 2
        ;;
      --html=*)
        html_dir="${1#*=}"
        [ -n "$html_dir" ] || die "--html requires a non-empty directory"
        shift
        ;;
      --checked-in-only)
        checked_in_only=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      -*)
        die "unknown option to 'cov': $1"
        ;;
      *)
        if [ -z "$target" ]; then
          target="$1"
        else
          die "unexpected extra argument to 'cov': $1"
        fi
        shift
        ;;
    esac
  done

  [ -n "$target" ] || die "'cov' requires a <target> argument"

  if [ -n "$html_dir" ] && [[ "$html_dir" != /* ]]; then
    html_dir="$CALLER_PWD/$html_dir"
  fi

  local resolved_out
  resolved_out="$(discover_targets "$pkg" "$target")"
  mapfile -t resolved <<< "$resolved_out"
  local cargo_kind="${resolved[0]}"
  local cargo_name="${resolved[1]}"
  local test_name="${resolved[2]}"
  local work_dir="${resolved[3]}"
  local is_harnessed="${resolved[4]}"
  local safe_name="${resolved[5]}"

  local target_selector=()
  case "$cargo_kind" in
    lib) target_selector=(--lib) ;;
    test) target_selector=(--test "$cargo_name") ;;
    bin) target_selector=(--bin "$cargo_name") ;;
    *) die "internal error: unsupported cargo target kind '$cargo_kind'" ;;
  esac

  if [ "$checked_in_only" -eq 1 ]; then
    cd "$REPO_DIR"
    if [ "$pkg" = "ferraid-fuzz" ]; then
      # ferraid-fuzz has no production src/ of its own; clear stale profile files
      # so consecutive calls stay isolated while keeping compiled artifacts warm,
      # then run --no-report + report so workspace dependency crates are shown.
      rm -f "$REPO_DIR/target/llvm-cov-target"/*.profraw "$REPO_DIR/target/llvm-cov-target"/*.profdata
      BOLERO_RANDOM_ITERATIONS=0 cargo llvm-cov \
        --package "$pkg" \
        "${target_selector[@]}" \
        --no-report \
        -- "$test_name" --exact
      local report_cmd=(cargo llvm-cov report "--ignore-filename-regex=$IGNORE_REGEX")
      if [ -n "$html_dir" ]; then
        mkdir -p "$html_dir"
        report_cmd+=(--html --output-dir "$html_dir")
      fi
      "${report_cmd[@]}"
    else
      local cov_cmd=(
        cargo llvm-cov
        --package "$pkg"
        "${target_selector[@]}"
        "--ignore-filename-regex=$IGNORE_REGEX"
      )
      if [ -n "$html_dir" ]; then
        mkdir -p "$html_dir"
        cov_cmd+=(--html --output-dir "$html_dir")
      fi
      cov_cmd+=(-- "$test_name" --exact)
      BOLERO_RANDOM_ITERATIONS=0 "${cov_cmd[@]}"
    fi
    exit 0
  fi

  local llvm_profdata="${LLVM_PROFDATA:-llvm-profdata}"
  local llvm_cov="${LLVM_COV:-llvm-cov}"

  local exe
  exe="$(build_libfuzzer_exe "$pkg" "$cargo_kind" "$cargo_name" "cov")"

  local tmp_prof
  tmp_prof="$(mktemp -d "${TMPDIR:-/tmp}/ferraid-fuzz-cov.XXXXXX")"
  trap "rm -rf $(printf '%q' "$tmp_prof")" EXIT

  local replay_dirs=()
  local grown_dir="$REPO_DIR/target/fuzz-corpus/$safe_name"
  [ -d "$grown_dir" ] && replay_dirs+=("$grown_dir")
  [ -d "$work_dir/corpus" ] && replay_dirs+=("$work_dir/corpus")
  [ -d "$work_dir/crashes" ] && replay_dirs+=("$work_dir/crashes")
  if [ "${#replay_dirs[@]}" -eq 0 ]; then
    mkdir -p "$tmp_prof/empty_corpus"
    replay_dirs+=("$tmp_prof/empty_corpus")
  fi

  local d
  for d in "${replay_dirs[@]}"; do
    check_no_whitespace "replay corpus dir" "$d"
  done

  local lf_args
  lf_args="-runs=0 $(IFS=' '; printf '%s' "${replay_dirs[*]}")"

  (
    cd "$tmp_prof"
    LLVM_PROFILE_FILE="$tmp_prof/cov-%p-%m.profraw" \
      run_fuzzer_exe "$exe" "$test_name" "$is_harnessed" "$lf_args"
  )

  shopt -s nullglob
  local profraws=("$tmp_prof"/*.profraw)
  shopt -u nullglob
  if [ "${#profraws[@]}" -eq 0 ]; then
    die "no .profraw files generated while replaying $test_name"
  fi

  "$llvm_profdata" merge -sparse "${profraws[@]}" -o "$tmp_prof/merged.profdata"

  local src_dirs=()
  if [ "$pkg" != "ferraid-fuzz" ] && [ -d "$REPO_DIR/crates/$pkg/src" ]; then
    src_dirs=("$REPO_DIR/crates/$pkg/src")
  else
    src_dirs=(
      "$REPO_DIR/crates/ferraid-parity/src"
      "$REPO_DIR/crates/ferraid-core/src"
      "$REPO_DIR/crates/ferraid-proto/src"
      "$REPO_DIR/crates/ferraid-datapath/src"
      "$REPO_DIR/crates/ferraid-control/src"
      "$REPO_DIR/crates/ferraid-cli/src"
    )
  fi

  "$llvm_cov" report "$exe" \
    -instr-profile="$tmp_prof/merged.profdata" \
    "--ignore-filename-regex=$IGNORE_REGEX" \
    "${src_dirs[@]}"

  if [ -n "$html_dir" ]; then
    mkdir -p "$html_dir"
    echo "=== Generating HTML coverage report in $html_dir ==="
    "$llvm_cov" show "$exe" \
      -instr-profile="$tmp_prof/merged.profdata" \
      -format=html \
      -output-dir="$html_dir" \
      "--ignore-filename-regex=$IGNORE_REGEX" \
      "${src_dirs[@]}"
  fi
}

main() {
  if [ "$#" -lt 1 ]; then
    usage >&2
    exit 1
  fi

  local subcmd="$1"
  shift

  case "$subcmd" in
    list)
      cmd_list "$@"
      ;;
    run|explore)
      cmd_run_or_explore "$subcmd" "$@"
      ;;
    minimize)
      cmd_minimize "$@"
      ;;
    reduce)
      cmd_reduce "$@"
      ;;
    cov)
      cmd_cov "$@"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown subcommand '$subcmd' (expected: list, run, explore, minimize, reduce, cov)"
      ;;
  esac
}

main "$@"
