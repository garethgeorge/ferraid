#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VM_OUT="$(nix-build "$REPO_DIR/nix/vm.nix" --argstr repoDir "$REPO_DIR" --no-out-link)"

TMP_VM="$(mktemp -d "${TMPDIR:-/tmp}/ferraid-vm.XXXXXX")"
trap 'rm -rf "$TMP_VM"' EXIT

RUN_DIR="$TMP_VM/vmrun"
mkdir -p "$RUN_DIR"

export NIX_DISK_IMAGE="$TMP_VM/vm.qcow2"
export QEMU_OPTS="-virtfs local,path=$RUN_DIR,security_model=none,mount_tag=vmrun"

if [ $# -gt 0 ]; then
  cat > "$RUN_DIR/cmd.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO_DIR"
$*
EOF
  chmod +x "$RUN_DIR/cmd.sh"

  "$VM_OUT/bin/run-ferraid-vm-vm" -serial stdio -monitor none </dev/null

  if [ -f "$RUN_DIR/exit_code" ]; then
    exit "$(cat "$RUN_DIR/exit_code")"
  else
    echo "error: VM exited without recording an exit code" >&2
    exit 1
  fi
else
  exec "$VM_OUT/bin/run-ferraid-vm-vm"
fi
