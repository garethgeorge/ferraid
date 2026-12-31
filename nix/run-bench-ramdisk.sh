#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$REPO_DIR"

if [ -z "${LIBCLANG_PATH:-}" ]; then
  clang_lib="$(ls -d /nix/store/*clang*-lib/lib 2>/dev/null | head -n 1 || true)"
  if [ -n "$clang_lib" ]; then
    export LIBCLANG_PATH="$clang_lib"
  elif [ -d /etc/current-system-sw/lib ]; then
    export LIBCLANG_PATH="/etc/current-system-sw/lib"
  fi
fi

TARGET_DIR="$REPO_DIR/target/bench-release"
CARGO_PROFILE_RELEASE_DEBUG=2 \
RUSTFLAGS="${RUSTFLAGS:-} -C force-frame-pointers=yes" \
  cargo build --release --target-dir "$TARGET_DIR" -p ferraid-cli --bin ferraid

FERRAID_HOST_BIN="$TARGET_DIR/release/ferraid"
if [ ! -x "$FERRAID_HOST_BIN" ]; then
  echo "error: built ferraid binary missing at $FERRAID_HOST_BIN" >&2
  exit 1
fi

export FERRAID_VM_MEM="${FERRAID_VM_MEM:-12288}"
export FERRAID_VM_CORES="${FERRAID_VM_CORES:-8}"
BENCH_GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

quoted_args=""
for arg in "$@"; do
  quoted_args+="$(printf '%q ' "$arg")"
done

vm_cmd=$'set -euo pipefail\n'
vm_cmd+=$'mkdir -p /run/ferraid-bin\n'
vm_cmd+="$(printf 'cp -f %q /run/ferraid-bin/ferraid && chmod 0755 /run/ferraid-bin/ferraid' "$FERRAID_HOST_BIN")"$'\n'
vm_cmd+=$'export FERRAID_BIN=/run/ferraid-bin/ferraid\n'
vm_cmd+="$(printf 'export FERRAID_BENCH_GIT_REV=%q' "$BENCH_GIT_REV")"$'\n'
vm_cmd+="$(printf 'exec python3 %q %s' "$REPO_DIR/scripts/bench-ramdisk.py" "$quoted_args")"$'\n'

exec "$REPO_DIR/nix/run-vm.sh" "$vm_cmd"
