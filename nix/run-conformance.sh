#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ -z "${LIBCLANG_PATH:-}" ]; then
  clang_lib="$(ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true)"
  if [ -n "$clang_lib" ]; then
    export LIBCLANG_PATH="$clang_lib"
  elif [ -d /etc/current-system-sw/lib ]; then
    export LIBCLANG_PATH="/etc/current-system-sw/lib"
  fi
fi

cargo build -p ferraid-cli --bin ferraid

exes=()
while IFS= read -r line; do
  if [[ "$line" == *'"executable":"'* ]]; then
    exe="${line#*\"executable\":\"}"
    exe="${exe%%\"*}"
    if [ -n "$exe" ] && [ "$exe" != "null" ] && [ -x "$exe" ]; then
      exes+=("$exe")
    fi
  fi
done < <(cargo test -p ferraid-test --no-run --message-format=json)

if [ "${#exes[@]}" -eq 0 ]; then
  echo "error: no ferraid-test executables found" >&2
  exit 1
fi

for exe in "${exes[@]}"; do
  bin_dir="$(dirname "$(dirname "$exe")")"
  ln -f "$REPO_DIR/target/debug/ferraid" "$bin_dir/ferraid"
done

# Build a small runner script executed inside the ephemeral VM.
# Serialize tests (--test-threads=1) so ublk/dmsetup devices don't contend.
vm_cmd=$'set -euo pipefail\n'
vm_cmd+=$'mkdir -p /run/ferraid-bin\n'
vm_cmd+="$(printf 'cp -f %q /run/ferraid-bin/ferraid && chmod 0755 /run/ferraid-bin/ferraid' "$REPO_DIR/target/debug/ferraid")"$'\n'
vm_cmd+=$'export FERRAID_BIN=/run/ferraid-bin/ferraid\n'
for var in FERRAID_SOAK_SECS FERRAID_SOAK_OPS FERRAID_SOAK_SEED FERRAID_SOAK_OPS_FILTER; do
  if [ -n "${!var:-}" ]; then
    vm_cmd+="$(printf 'export %s=%q' "$var" "${!var}")"$'\n'
  fi
done
vm_cmd+=$'rc=0\n'
for exe in "${exes[@]}"; do
  vm_cmd+="$(printf '%q ' "$exe" --ignored --test-threads=1 "$@") || rc=1"$'\n'
done
vm_cmd+=$'exit $rc\n'

exec "$REPO_DIR/nix/run-vm.sh" "$vm_cmd"
