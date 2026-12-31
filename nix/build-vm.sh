#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO_DIR/target"

VM_MEM="${FERRAID_VM_MEM:-6144}"
VM_CORES="${FERRAID_VM_CORES:-4}"

if [ "$VM_MEM" = "6144" ] && [ "$VM_CORES" = "4" ]; then
  OUT_LINK="$REPO_DIR/target/.vm-out"
  KEY_FILE="$REPO_DIR/target/.vm-out.key"
else
  OUT_LINK="$REPO_DIR/target/.vm-out-${VM_MEM}m-${VM_CORES}c"
  KEY_FILE="$REPO_DIR/target/.vm-out-${VM_MEM}m-${VM_CORES}c.key"
fi
LOCK_FILE="$REPO_DIR/target/.vm-out.lock"

exec 9>"$LOCK_FILE"
flock 9

vm_nix_hash="$(sha256sum "$REPO_DIR/nix/vm.nix" | awk '{print $1}')"
nixpkgs_path="$(nix-instantiate --find-file nixpkgs 2>/dev/null || true)"
if [ -n "$nixpkgs_path" ]; then
  nixpkgs_key="$(readlink -f "$nixpkgs_path" 2>/dev/null || printf '%s' "$nixpkgs_path")"
else
  nixpkgs_key="nix-path:${NIX_PATH:-}"
fi

cache_key="$(printf 'repo=%s\nvm_nix=%s\nnixpkgs=%s\nmem=%s\ncores=%s' "$REPO_DIR" "$vm_nix_hash" "$nixpkgs_key" "$VM_MEM" "$VM_CORES")"

if [ -f "$KEY_FILE" ] && [ -x "$OUT_LINK/bin/run-ferraid-vm-vm" ]; then
  existing_key="$(cat "$KEY_FILE")"
  if [ "$existing_key" = "$cache_key" ]; then
    readlink -f "$OUT_LINK"
    exit 0
  fi
fi

key_tmp=""
trap '[ -n "$key_tmp" ] && rm -f "$key_tmp"' EXIT

nix-build "$REPO_DIR/nix/vm.nix" \
  --argstr repoDir "$REPO_DIR" \
  --arg memorySize "$VM_MEM" \
  --arg cores "$VM_CORES" \
  --out-link "$OUT_LINK" >/dev/null

if [ ! -x "$OUT_LINK/bin/run-ferraid-vm-vm" ]; then
  echo "error: built VM runner missing or not executable at $OUT_LINK/bin/run-ferraid-vm-vm" >&2
  exit 1
fi

key_tmp="$(mktemp "$REPO_DIR/target/.vm-out.key.XXXXXX")"
printf '%s\n' "$cache_key" > "$key_tmp"
mv -f "$key_tmp" "$KEY_FILE"
key_tmp=""

readlink -f "$OUT_LINK"
