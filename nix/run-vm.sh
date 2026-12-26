#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VM_OUT="$("$REPO_DIR/nix/build-vm.sh")"

MKFS_EXT4="$(command -v mkfs.ext4 || true)"
if [ -z "$MKFS_EXT4" ]; then
  MKFS_EXT4="$(grep -oE "/nix/store/[^[:space:]\"']+/bin/mkfs\.ext4" "$VM_OUT/bin/run-ferraid-vm-vm" | head -n 1 || true)"
fi
if [ -z "$MKFS_EXT4" ] || [ ! -x "$MKFS_EXT4" ]; then
  echo "error: could not locate mkfs.ext4 in PATH or inside $VM_OUT/bin/run-ferraid-vm-vm" >&2
  exit 1
fi

TMP_VM="$(mktemp -d "${TMPDIR:-/tmp}/ferraid-vm.XXXXXX")"
trap 'rm -rf "$TMP_VM"' EXIT

RUN_DIR="$TMP_VM/vmrun"
mkdir -p "$RUN_DIR" "$TMP_VM/qemu_tmp"

truncate -s 16G "$TMP_VM/vm-root.raw"
"$MKFS_EXT4" -q -F -L nixos -E lazy_itable_init=1,lazy_journal_init=1,nodiscard "$TMP_VM/vm-root.raw"

export NIX_DISK_IMAGE="$TMP_VM/vm-root.raw"
export TMPDIR="$TMP_VM/qemu_tmp"
export USE_TMPDIR=1
unset QEMU_OPTS

if [ $# -gt 0 ]; then
  cat > "$RUN_DIR/cmd.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO_DIR"
$*
EOF
  chmod +x "$RUN_DIR/cmd.sh"

  "$VM_OUT/bin/run-ferraid-vm-vm" \
    -serial stdio \
    -monitor none \
    -virtfs "local,path=$RUN_DIR,security_model=none,mount_tag=vmrun" \
    </dev/null

  if [ -f "$RUN_DIR/exit_code" ]; then
    exit "$(cat "$RUN_DIR/exit_code")"
  else
    echo "error: VM exited without recording an exit code" >&2
    exit 1
  fi
else
  "$VM_OUT/bin/run-ferraid-vm-vm" \
    -virtfs "local,path=$RUN_DIR,security_model=none,mount_tag=vmrun"
fi
