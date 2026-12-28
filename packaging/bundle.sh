#!/bin/sh
set -eu

# Package a ferraid release tarball (`ferraid-<arch>-unknown-linux-gnu.tar.gz`),
# standalone `install.sh` copy, and `SHA256SUMS`.

WORK_DIR=""

cleanup() {
    if [ -n "${WORK_DIR:-}" ] && [ -d "$WORK_DIR" ]; then
        rm -rf "$WORK_DIR"
    fi
    WORK_DIR=""
}

trap cleanup EXIT
trap 'cleanup; exit 129' HUP
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

normalize_arch() {
    case "$1" in
        x86_64|amd64) printf '%s' "x86_64" ;;
        aarch64|arm64) printf '%s' "aarch64" ;;
        *) die "unsupported architecture '$1'" ;;
    esac
}

compute_sha256_file() {
    _dir="$1"
    _name="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$_dir" && sha256sum "$_name" > SHA256SUMS)
    elif command -v shasum >/dev/null 2>&1; then
        (cd "$_dir" && shasum -a 256 "$_name" > SHA256SUMS)
    else
        die "sha256sum or shasum is required to write SHA256SUMS"
    fi
}

print_usage() {
    cat <<'EOF'
Usage: packaging/bundle.sh [OPTIONS]

Build a GitHub Release tarball bundle and SHA256SUMS.

Options:
  --bin <PATH>      Path to built ferraid binary (default: target/release/ferraid)
  --out-dir <DIR>   Output directory (default: target/dist)
  --arch <ARCH>     Target architecture (default: normalized `uname -m`)
  --no-build        Fail if the binary is missing instead of invoking cargo build
  -h, --help        Show this help message
EOF
}

main() {
    SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
    REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)

    BIN_PATH="$REPO_ROOT/target/release/ferraid"
    OUT_DIR="$REPO_ROOT/target/dist"
    ARCH=""
    NO_BUILD=0

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --bin)
                [ "$#" -ge 2 ] || die "missing argument for --bin"
                BIN_PATH="$2"
                shift 2
                ;;
            --out-dir)
                [ "$#" -ge 2 ] || die "missing argument for --out-dir"
                OUT_DIR="$2"
                shift 2
                ;;
            --arch)
                [ "$#" -ge 2 ] || die "missing argument for --arch"
                ARCH="$2"
                shift 2
                ;;
            --no-build)
                NO_BUILD=1
                shift
                ;;
            -h|--help)
                print_usage
                exit 0
                ;;
            *)
                die "unknown option or unexpected argument: $1"
                ;;
        esac
    done

    if [ -z "$ARCH" ]; then
        ARCH=$(normalize_arch "$(uname -m)")
    else
        ARCH=$(normalize_arch "$ARCH")
    fi

    if [ ! -f "$BIN_PATH" ] || [ ! -x "$BIN_PATH" ]; then
        if [ "$NO_BUILD" -eq 1 ]; then
            die "binary '$BIN_PATH' does not exist or is not executable"
        fi
        if ! command -v cargo >/dev/null 2>&1; then
            die "cargo is required to build '$BIN_PATH'"
        fi
        (cd "$REPO_ROOT" && cargo build --release -p ferraid-cli --bin ferraid)
        BIN_PATH="$REPO_ROOT/target/release/ferraid"
    fi

    if [ ! -f "$BIN_PATH" ] || [ ! -x "$BIN_PATH" ]; then
        die "binary '$BIN_PATH' does not exist or is not executable"
    fi

    for _f in \
        "$REPO_ROOT/install.sh" \
        "$REPO_ROOT/LICENSE" \
        "$REPO_ROOT/README.md" \
        "$REPO_ROOT/packaging/systemd/ferraid@.service" \
        "$REPO_ROOT/packaging/systemd/ferraid-scrub@.service" \
        "$REPO_ROOT/packaging/systemd/ferraid-scrub@.timer" \
        "$REPO_ROOT/packaging/systemd/ferraid-notify.service" \
        "$REPO_ROOT/packaging/systemd/ferraid-notify.timer" \
        "$REPO_ROOT/packaging/udev/90-ferraid.rules" \
        "$REPO_ROOT/packaging/tmpfiles.d/ferraid.conf" \
        "$REPO_ROOT/packaging/sysusers.d/ferraid.conf"; do
        [ -f "$_f" ] || die "missing required bundle input: $_f"
    done

    mkdir -p "$OUT_DIR"
    OUT_DIR=$(CDPATH= cd -- "$OUT_DIR" && pwd -P)

    BUNDLE_NAME="ferraid-${ARCH}-unknown-linux-gnu"
    TARBALL_NAME="${BUNDLE_NAME}.tar.gz"

    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ferraid-bundle.XXXXXX")
    STAGE="$WORK_DIR/$BUNDLE_NAME"
    mkdir -p \
        "$STAGE/bin" \
        "$STAGE/packaging/systemd" \
        "$STAGE/packaging/udev" \
        "$STAGE/packaging/tmpfiles.d" \
        "$STAGE/packaging/sysusers.d"

    install -m 0755 "$REPO_ROOT/install.sh" "$STAGE/install.sh"
    install -m 0755 "$BIN_PATH" "$STAGE/bin/ferraid"
    for _unit in \
        ferraid@.service \
        ferraid-scrub@.service \
        ferraid-scrub@.timer \
        ferraid-notify.service \
        ferraid-notify.timer; do
        install -m 0644 "$REPO_ROOT/packaging/systemd/$_unit" "$STAGE/packaging/systemd/$_unit"
    done
    install -m 0644 "$REPO_ROOT/packaging/udev/90-ferraid.rules" "$STAGE/packaging/udev/90-ferraid.rules"
    install -m 0644 "$REPO_ROOT/packaging/tmpfiles.d/ferraid.conf" "$STAGE/packaging/tmpfiles.d/ferraid.conf"
    install -m 0644 "$REPO_ROOT/packaging/sysusers.d/ferraid.conf" "$STAGE/packaging/sysusers.d/ferraid.conf"
    install -m 0644 "$REPO_ROOT/LICENSE" "$STAGE/LICENSE"
    install -m 0644 "$REPO_ROOT/README.md" "$STAGE/README.md"

    tar -czf "$OUT_DIR/$TARBALL_NAME" -C "$WORK_DIR" "$BUNDLE_NAME"
    install -m 0755 "$REPO_ROOT/install.sh" "$OUT_DIR/install.sh"
    compute_sha256_file "$OUT_DIR" "$TARBALL_NAME"

    printf 'Created %s/%s, %s/install.sh, and %s/SHA256SUMS\n' "$OUT_DIR" "$TARBALL_NAME" "$OUT_DIR" "$OUT_DIR"
}

main "$@"
