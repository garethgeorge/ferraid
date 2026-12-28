#!/bin/sh
set -eu

# Ferraid unified POSIX installer.
# Supports local source checkouts, extracted release tarballs, and piped
# `curl | sh` installs from GitHub Releases or `--from-source`.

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

info() {
    printf '%s\n' "$*"
}

strip_trailing_slashes() {
    _s="$1"
    while [ "${#_s}" -gt 1 ]; do
        case "$_s" in
            */) _s="${_s%/}" ;;
            *) break ;;
        esac
    done
    printf '%s' "$_s"
}

validate_prefix() {
    _p="$1"
    case "$_p" in
        /*) ;;
        *) die "invalid --prefix '$_p': must be an absolute path starting with '/'" ;;
    esac
    if [ "$_p" = "/" ]; then
        die "invalid --prefix '/': must not be '/'"
    fi
    _cleaned=$(printf '%s' "$_p" | LC_ALL=C tr -d '[:cntrl:][:space:]|&\\')
    if [ "$_cleaned" != "$_p" ]; then
        die "invalid --prefix '$_p': must not contain whitespace, control characters, '|', '&', or '\\'"
    fi
}

detect_arch() {
    _os=$(uname -s)
    if [ "$_os" != "Linux" ]; then
        die "unsupported OS '$_os': ferraid requires Linux"
    fi
    _machine=$(uname -m)
    case "$_machine" in
        x86_64|amd64) printf '%s' "x86_64" ;;
        aarch64|arm64) printf '%s' "aarch64" ;;
        *) die "no prebuilt release binary for architecture '$_machine'; retry with --from-source" ;;
    esac
}

require_cargo() {
    if ! command -v cargo >/dev/null 2>&1; then
        if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
            die "cargo not found in root's PATH; run ./install.sh without sudo so cargo builds as '${SUDO_USER}', or pass --bin target/release/ferraid"
        fi
        die "cargo is required to build ferraid from source"
    fi
}

validate_bin() {
    _b="$1"
    if [ ! -f "$_b" ] || [ ! -x "$_b" ]; then
        die "binary '$_b' does not exist or is not executable"
    fi
}

validate_packaging_dir() {
    _d="$1"
    for _rel in \
        systemd/ferraid@.service \
        systemd/ferraid-scrub@.service \
        systemd/ferraid-scrub@.timer \
        systemd/ferraid-notify.service \
        systemd/ferraid-notify.timer \
        udev/90-ferraid.rules \
        tmpfiles.d/ferraid.conf \
        sysusers.d/ferraid.conf; do
        if [ ! -f "$_d/$_rel" ]; then
            die "missing required packaging file: $_d/$_rel"
        fi
    done
}

compute_sha256() {
    _file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$_file" | awk '{print $1}' | tr 'A-F' 'a-f'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$_file" | awk '{print $1}' | tr 'A-F' 'a-f'
    else
        die "sha256sum or shasum is required to verify release checksums"
    fi
}

download_file() {
    _url="$1"
    _out="$2"
    if ! command -v curl >/dev/null 2>&1; then
        die "curl is required to download release artifacts"
    fi
    case "$_url" in
        https://*)
            curl --proto '=https' --tlsv1.2 -fSL -o "$_out" "$_url"
            ;;
        http://*|file://*)
            curl -fSL -o "$_out" "$_url"
            ;;
        *)
            die "unsupported download URL scheme: $_url"
            ;;
    esac
}

verify_checksum() {
    _sums_file="$1"
    _tarball_name="$2"
    _tarball_path="$3"

    _expected=$(awk -v target="$_tarball_name" '
        {
            sub(/\r$/, "")
            if (NF == 2) {
                sum = $1
                file = $2
                sub(/^\*/, "", file)
                sub(/^\.\//, "", file)
                if (file == target) {
                    print sum
                    count++
                }
            }
        }
        END {
            if (count != 1) exit 1
        }
    ' "$_sums_file") || die "SHA256SUMS does not contain a unique entry for $_tarball_name"

    _expected=$(printf '%s' "$_expected" | tr 'A-F' 'a-f')
    case "$_expected" in
        *[!0-9a-f]*) die "invalid SHA256 checksum format for $_tarball_name" ;;
    esac
    if [ "${#_expected}" -ne 64 ]; then
        die "invalid SHA256 checksum length for $_tarball_name"
    fi

    _actual=$(compute_sha256 "$_tarball_path")
    if [ "$_actual" != "$_expected" ]; then
        die "SHA256 checksum mismatch for $_tarball_name (expected $_expected, got $_actual)"
    fi
}

run_root() {
    if [ -n "$DESTDIR" ] || [ "$(id -u)" -eq 0 ]; then
        "$@"
    elif [ "$NO_SUDO" -eq 1 ]; then
        die "root privileges are required to install into system paths (re-run as root, omit --no-sudo, or pass --destdir)"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        die "root privileges are required and sudo was not found (re-run as root or pass --destdir)"
    fi
}

has_ferraid_mon_group() {
    if command -v getent >/dev/null 2>&1; then
        getent group ferraid-mon >/dev/null 2>&1
    else
        grep -q '^ferraid-mon:' /etc/group 2>/dev/null
    fi
}

print_usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Install or uninstall ferraid and its systemd, udev, tmpfiles.d, and sysusers.d
integration files.

Options:
  --prefix <DIR>         Install prefix (default: ${PREFIX:-/usr/local})
  --destdir <DIR>        Staging root directory (default: ${DESTDIR:-})
  --bin <PATH>           Use a prebuilt ferraid binary
  --packaging-dir <DIR>  Override packaging template directory
  --from-source          Build from source (local checkout or git clone)
  --from-release         Download a prebuilt release tarball and verify SHA256SUMS
  --version <TAG>        Release tag or git ref (default: ${FERRAID_VERSION:-latest})
  --repo <OWNER/REPO>    GitHub repository (default: ${FERRAID_REPO:-garethgeorge/ferraid})
  --release-url <URL>    Override release download base URL
  --git-url <URL>        Override git clone URL for --from-source
  --no-build             In a local checkout, do not invoke cargo build
  --no-reload            Skip sysusers/tmpfiles/systemd/udev reload commands
  --no-sudo              Refuse to invoke sudo when unprivileged
  --dry-run              Print planned actions without making changes
  --force                Allow installing alongside a distro-packaged unit
  --uninstall            Remove installed binary and packaging files
  -h, --help             Show this help message
EOF
}

dir_is_readonly_dir() {
    _dir="$1"
    if [ -n "$DESTDIR" ] || [ "$(id -u)" -eq 0 ]; then
        [ -d "$_dir" ] && [ ! -w "$_dir" ]
    elif [ "$DRY_RUN" -eq 1 ]; then
        if [ -d "$_dir" ] && command -v readlink >/dev/null 2>&1; then
            _real=$(readlink -f "$_dir" 2>/dev/null || true)
            case "$_real" in
                /nix/store/*) return 0 ;;
            esac
        fi
        return 1
    else
        [ -d "$_dir" ] && ! run_root test -w "$_dir"
    fi
}

resolve_dest_dirs() {
    if [ "$PREFIX" = "/usr" ]; then
        BIN_DST="${DESTDIR}/usr/bin/ferraid"
        SYSTEMD_DIR="${DESTDIR}/usr/lib/systemd/system"
        UDEV_DIR="${DESTDIR}/usr/lib/udev/rules.d"
        TMPFILES_DIR="${DESTDIR}/usr/lib/tmpfiles.d"
        SYSUSERS_DIR="${DESTDIR}/usr/lib/sysusers.d"
    else
        BIN_DST="${DESTDIR}${PREFIX}/bin/ferraid"
        SYSTEMD_DIR="${DESTDIR}/usr/local/lib/systemd/system"
        UDEV_DIR="${DESTDIR}/etc/udev/rules.d"
        TMPFILES_DIR="${DESTDIR}/etc/tmpfiles.d"
        SYSUSERS_DIR="${DESTDIR}/etc/sysusers.d"
        if dir_is_readonly_dir "$UDEV_DIR"; then
            info "Note: $UDEV_DIR is read-only; installing udev rule to ${DESTDIR}/usr/local/lib/udev/rules.d"
            UDEV_DIR="${DESTDIR}/usr/local/lib/udev/rules.d"
        fi
        if dir_is_readonly_dir "$TMPFILES_DIR"; then
            info "Note: $TMPFILES_DIR is read-only; installing tmpfiles.d config to ${DESTDIR}/usr/local/lib/tmpfiles.d"
            TMPFILES_DIR="${DESTDIR}/usr/local/lib/tmpfiles.d"
        fi
        if dir_is_readonly_dir "$SYSUSERS_DIR"; then
            info "Note: $SYSUSERS_DIR is read-only; installing sysusers.d config to ${DESTDIR}/usr/local/lib/sysusers.d"
            SYSUSERS_DIR="${DESTDIR}/usr/local/lib/sysusers.d"
        fi
    fi
}

nearest_existing_dir() {
    _cur="$1"
    while [ ! -d "$_cur" ]; do
        _next=$(dirname -- "$_cur")
        if [ "$_next" = "$_cur" ]; then
            break
        fi
        _cur="$_next"
    done
    printf '%s' "$_cur"
}

preflight_dest_dirs() {
    _bin_dir=$(dirname -- "$BIN_DST")
    _bad=""
    _seen=" "
    for _d in "$_bin_dir" "$SYSTEMD_DIR" "$UDEV_DIR" "$TMPFILES_DIR" "$SYSUSERS_DIR"; do
        case "$_seen" in
            *" $_d "*) continue ;;
        esac
        _seen="${_seen}${_d} "
        _anc=$(nearest_existing_dir "$_d")
        if dir_is_readonly_dir "$_anc"; then
            if [ -n "$_bad" ]; then
                _bad="${_bad}
  $_d (nearest existing dir: $_anc)"
            else
                _bad="  $_d (nearest existing dir: $_anc)"
            fi
        fi
    done
    if [ -n "$_bad" ]; then
        die "preflight failed: destination director(ies) are not writable:
$_bad
No files were modified."
    fi
}

check_distro_conflict() {
    if [ "$PREFIX" = "/usr" ] || [ "$FORCE" -eq 1 ]; then
        return 0
    fi
    if [ -f "${DESTDIR}/usr/lib/systemd/system/ferraid@.service" ] \
        || [ -f "${DESTDIR}/lib/systemd/system/ferraid@.service" ]; then
        die "a distro-packaged ferraid@.service unit already exists under ${DESTDIR}/usr/lib/systemd/system or ${DESTDIR}/lib/systemd/system; manage it via your package manager or pass --force to install into --prefix '${PREFIX}'"
    fi
}

render_unit_or_rule() {
    _src="$1"
    _dst="$2"
    sed "s|/usr/bin/ferraid|${PREFIX}/bin/ferraid|g" "$_src" > "$_dst"
}

run_reloads() {
    _is_uninstall="$1"
    if [ -n "$DESTDIR" ] || [ "$NO_RELOAD" -eq 1 ]; then
        return 0
    fi

    if [ "$_is_uninstall" -eq 0 ]; then
        if command -v systemd-sysusers >/dev/null 2>&1; then
            run_root systemd-sysusers
        fi
        if ! has_ferraid_mon_group && command -v groupadd >/dev/null 2>&1; then
            run_root groupadd --system ferraid-mon
        fi
        if command -v systemd-tmpfiles >/dev/null 2>&1; then
            run_root systemd-tmpfiles --create "${TMPFILES_DIR}/ferraid.conf"
        fi
    fi

    if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        run_root systemctl daemon-reload
    fi
    if [ -d /run/udev ] && command -v udevadm >/dev/null 2>&1; then
        run_root udevadm control --reload-rules
    fi
}

do_uninstall() {
    if [ "$PREFIX" = "/usr" ]; then
        BIN_DST="${DESTDIR}/usr/bin/ferraid"
        SYSTEMD_DIR="${DESTDIR}/usr/lib/systemd/system"
        UDEV_CANDIDATES="${DESTDIR}/usr/lib/udev/rules.d/90-ferraid.rules"
        TMPFILES_CANDIDATES="${DESTDIR}/usr/lib/tmpfiles.d/ferraid.conf"
        SYSUSERS_CANDIDATES="${DESTDIR}/usr/lib/sysusers.d/ferraid.conf"
    else
        BIN_DST="${DESTDIR}${PREFIX}/bin/ferraid"
        SYSTEMD_DIR="${DESTDIR}/usr/local/lib/systemd/system"
        UDEV_CANDIDATES="${DESTDIR}/etc/udev/rules.d/90-ferraid.rules ${DESTDIR}/usr/local/lib/udev/rules.d/90-ferraid.rules"
        TMPFILES_CANDIDATES="${DESTDIR}/etc/tmpfiles.d/ferraid.conf ${DESTDIR}/usr/local/lib/tmpfiles.d/ferraid.conf"
        SYSUSERS_CANDIDATES="${DESTDIR}/etc/sysusers.d/ferraid.conf ${DESTDIR}/usr/local/lib/sysusers.d/ferraid.conf"
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
        info "Mode: uninstall (dry-run)"
        info "Would remove:"
        for _f in \
            "$BIN_DST" \
            "$SYSTEMD_DIR/ferraid@.service" \
            "$SYSTEMD_DIR/ferraid-scrub@.service" \
            "$SYSTEMD_DIR/ferraid-scrub@.timer" \
            "$SYSTEMD_DIR/ferraid-notify.service" \
            "$SYSTEMD_DIR/ferraid-notify.timer" \
            $UDEV_CANDIDATES \
            $TMPFILES_CANDIDATES \
            $SYSUSERS_CANDIDATES; do
            info "  $_f"
        done
        if [ -z "$DESTDIR" ] && [ "$NO_RELOAD" -eq 0 ]; then
            info "Would run: systemctl daemon-reload, udevadm control --reload-rules (if present)"
        else
            info "Would skip host reloads"
        fi
        return 0
    fi

    for _f in \
        "$BIN_DST" \
        "$SYSTEMD_DIR/ferraid@.service" \
        "$SYSTEMD_DIR/ferraid-scrub@.service" \
        "$SYSTEMD_DIR/ferraid-scrub@.timer" \
        "$SYSTEMD_DIR/ferraid-notify.service" \
        "$SYSTEMD_DIR/ferraid-notify.timer" \
        $UDEV_CANDIDATES \
        $TMPFILES_CANDIDATES \
        $SYSUSERS_CANDIDATES; do
        if [ -e "$_f" ] || [ -L "$_f" ]; then
            if ! dir_is_readonly_dir "$(dirname "$_f")"; then
                run_root rm -f "$_f"
            fi
        fi
    done

    run_reloads 1
    info "ferraid uninstalled (pool config under /var/lib/ferraid and /etc/default/ferraid preserved)"
}

main() {
    PREFIX="${PREFIX:-/usr/local}"
    DESTDIR="${DESTDIR:-}"
    BIN_ARG=""
    PACKAGING_ARG=""
    FORCE_MODE=""
    VERSION="${FERRAID_VERSION:-latest}"
    REPO="${FERRAID_REPO:-garethgeorge/ferraid}"
    RELEASE_URL="${FERRAID_RELEASE_URL:-}"
    GIT_URL="${FERRAID_GIT_URL:-}"
    NO_BUILD=0
    NO_RELOAD=0
    NO_SUDO=0
    DRY_RUN=0
    FORCE=0
    UNINSTALL=0

    while [ "$#" -gt 0 ]; do
        case "$1" in
            --prefix)
                [ "$#" -ge 2 ] || die "missing argument for --prefix"
                PREFIX="$2"
                shift 2
                ;;
            --destdir)
                [ "$#" -ge 2 ] || die "missing argument for --destdir"
                DESTDIR="$2"
                shift 2
                ;;
            --bin)
                [ "$#" -ge 2 ] || die "missing argument for --bin"
                BIN_ARG="$2"
                shift 2
                ;;
            --packaging-dir)
                [ "$#" -ge 2 ] || die "missing argument for --packaging-dir"
                PACKAGING_ARG="$2"
                shift 2
                ;;
            --from-source)
                if [ "$FORCE_MODE" = "release" ]; then
                    die "--from-source and --from-release cannot be used together"
                fi
                FORCE_MODE="source"
                shift
                ;;
            --from-release)
                if [ "$FORCE_MODE" = "source" ]; then
                    die "--from-source and --from-release cannot be used together"
                fi
                FORCE_MODE="release"
                shift
                ;;
            --version)
                [ "$#" -ge 2 ] || die "missing argument for --version"
                VERSION="$2"
                shift 2
                ;;
            --repo)
                [ "$#" -ge 2 ] || die "missing argument for --repo"
                REPO="$2"
                shift 2
                ;;
            --release-url)
                [ "$#" -ge 2 ] || die "missing argument for --release-url"
                RELEASE_URL="$2"
                shift 2
                ;;
            --git-url)
                [ "$#" -ge 2 ] || die "missing argument for --git-url"
                GIT_URL="$2"
                shift 2
                ;;
            --no-build)
                NO_BUILD=1
                shift
                ;;
            --no-reload)
                NO_RELOAD=1
                shift
                ;;
            --no-sudo)
                NO_SUDO=1
                shift
                ;;
            --dry-run)
                DRY_RUN=1
                shift
                ;;
            --force)
                FORCE=1
                shift
                ;;
            --uninstall)
                UNINSTALL=1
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

    PREFIX=$(strip_trailing_slashes "$PREFIX")
    validate_prefix "$PREFIX"

    if [ -n "$DESTDIR" ]; then
        DESTDIR=$(strip_trailing_slashes "$DESTDIR")
    fi

    if [ -n "$RELEASE_URL" ]; then
        RELEASE_URL=$(strip_trailing_slashes "$RELEASE_URL")
    fi

    if [ "$UNINSTALL" -eq 1 ]; then
        do_uninstall
        return 0
    fi

    if [ -n "$BIN_ARG" ] && [ "$FORCE_MODE" = "release" ]; then
        die "--bin cannot be used with --from-release"
    fi
    if [ -n "$BIN_ARG" ] && [ "$FORCE_MODE" = "source" ]; then
        die "--bin cannot be used with --from-source"
    fi
    if [ "$FORCE_MODE" = "source" ] && [ "$NO_BUILD" -eq 1 ]; then
        die "--from-source cannot be used with --no-build"
    fi

    SCRIPT_DIR=""
    if [ -n "${0:-}" ] && [ -f "$0" ]; then
        _cand_dir=$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd -P) || _cand_dir=""
        _cand_base=$(basename -- "$0")
        if [ -n "$_cand_dir" ] \
            && [ -f "$_cand_dir/$_cand_base" ] \
            && [ -f "$_cand_dir/packaging/systemd/ferraid@.service" ]; then
            SCRIPT_DIR="$_cand_dir"
        fi
    fi

    resolve_dest_dirs
    check_distro_conflict
    preflight_dest_dirs

    SRC_MODE=""
    BIN_SRC=""
    PKG_SRC=""
    NEEDS_CARGO_BUILD=""
    BUILD_DIR=""

    if [ "$FORCE_MODE" = "release" ]; then
        SRC_MODE="release"
    elif [ -n "$BIN_ARG" ] && [ -n "$PACKAGING_ARG" ]; then
        SRC_MODE="explicit"
        BIN_SRC="$BIN_ARG"
        PKG_SRC="$PACKAGING_ARG"
    elif [ "$FORCE_MODE" = "source" ] && [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Cargo.toml" ]; then
        SRC_MODE="local-source"
        PKG_SRC="${PACKAGING_ARG:-$SCRIPT_DIR/packaging}"
        BIN_SRC="$SCRIPT_DIR/target/release/ferraid"
        NEEDS_CARGO_BUILD=1
        BUILD_DIR="$SCRIPT_DIR"
    elif [ "$FORCE_MODE" = "source" ]; then
        SRC_MODE="git-source"
    elif [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/bin/ferraid" ]; then
        SRC_MODE="tarball"
        BIN_SRC="${BIN_ARG:-$SCRIPT_DIR/bin/ferraid}"
        PKG_SRC="${PACKAGING_ARG:-$SCRIPT_DIR/packaging}"
    elif [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Cargo.toml" ]; then
        SRC_MODE="local-source"
        PKG_SRC="${PACKAGING_ARG:-$SCRIPT_DIR/packaging}"
        if [ -n "$BIN_ARG" ]; then
            BIN_SRC="$BIN_ARG"
        elif [ "$NO_BUILD" -eq 1 ]; then
            BIN_SRC="$SCRIPT_DIR/target/release/ferraid"
        else
            BIN_SRC="$SCRIPT_DIR/target/release/ferraid"
            NEEDS_CARGO_BUILD=1
            BUILD_DIR="$SCRIPT_DIR"
        fi
    elif [ -n "$BIN_ARG" ]; then
        die "when running outside the repository with --bin, also pass --packaging-dir"
    else
        SRC_MODE="release"
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
        info "Mode: $SRC_MODE (dry-run)"
        if [ -n "$NEEDS_CARGO_BUILD" ]; then
            info "Source binary: $BIN_SRC (would build via cargo build --release -p ferraid-cli --bin ferraid)"
        elif [ "$SRC_MODE" = "release" ]; then
            if [ -n "$RELEASE_URL" ]; then
                _dry_base="$RELEASE_URL"
            elif [ "$VERSION" = "latest" ]; then
                _dry_base="https://github.com/${REPO}/releases/latest/download"
            else
                _dry_base="https://github.com/${REPO}/releases/download/${VERSION}"
            fi
            info "Source release URL: $_dry_base"
        elif [ "$SRC_MODE" = "git-source" ]; then
            _dry_git="${GIT_URL:-https://github.com/${REPO}.git}"
            info "Source git URL: $_dry_git (ref: $VERSION)"
        else
            info "Source binary: $BIN_SRC"
        fi
        if [ -n "$PKG_SRC" ]; then
            info "Source packaging: $PKG_SRC"
        fi
        info "Destinations:"
        info "  $BIN_DST (0755)"
        for _dst in \
            "$SYSTEMD_DIR/ferraid@.service" \
            "$SYSTEMD_DIR/ferraid-scrub@.service" \
            "$SYSTEMD_DIR/ferraid-scrub@.timer" \
            "$SYSTEMD_DIR/ferraid-notify.service" \
            "$SYSTEMD_DIR/ferraid-notify.timer" \
            "$UDEV_DIR/90-ferraid.rules" \
            "$TMPFILES_DIR/ferraid.conf" \
            "$SYSUSERS_DIR/ferraid.conf"; do
            info "  $_dst (0644)"
        done
        if [ -z "$DESTDIR" ] && [ "$NO_RELOAD" -eq 0 ]; then
            info "Would run: systemd-sysusers/groupadd, systemd-tmpfiles --create, systemctl daemon-reload, udevadm control --reload-rules (if present)"
        else
            info "Would skip host reloads"
        fi
        return 0
    fi

    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ferraid-install.XXXXXX")

    case "$SRC_MODE" in
        explicit|tarball)
            validate_bin "$BIN_SRC"
            validate_packaging_dir "$PKG_SRC"
            ;;
        local-source)
            validate_packaging_dir "$PKG_SRC"
            if [ -n "$NEEDS_CARGO_BUILD" ]; then
                require_cargo
                info "Building ferraid (release) in $BUILD_DIR..."
                (cd "$BUILD_DIR" && cargo build --release -p ferraid-cli --bin ferraid)
            fi
            validate_bin "$BIN_SRC"
            ;;
        git-source)
            require_cargo
            if ! command -v git >/dev/null 2>&1; then
                die "git is required for standalone --from-source installs"
            fi
            _clone_url="${GIT_URL:-https://github.com/${REPO}.git}"
            _src_dir="$WORK_DIR/src"
            info "Cloning ferraid source from $_clone_url..."
            if [ "$VERSION" != "latest" ]; then
                git clone --depth 1 --branch "$VERSION" "$_clone_url" "$_src_dir"
            else
                git clone --depth 1 "$_clone_url" "$_src_dir"
            fi
            validate_packaging_dir "$_src_dir/packaging"
            info "Building ferraid (release)..."
            (cd "$_src_dir" && cargo build --release -p ferraid-cli --bin ferraid)
            BIN_SRC="$_src_dir/target/release/ferraid"
            PKG_SRC="$_src_dir/packaging"
            validate_bin "$BIN_SRC"
            ;;
        release)
            ARCH=$(detect_arch)
            if ! command -v tar >/dev/null 2>&1; then
                die "tar is required to extract release archives"
            fi
            _bundle_name="ferraid-${ARCH}-unknown-linux-gnu"
            _tarball_name="${_bundle_name}.tar.gz"
            if [ -n "$RELEASE_URL" ]; then
                _base_url="$RELEASE_URL"
            elif [ "$VERSION" = "latest" ]; then
                _base_url="https://github.com/${REPO}/releases/latest/download"
            else
                _base_url="https://github.com/${REPO}/releases/download/${VERSION}"
            fi
            mkdir -p "$WORK_DIR/dl" "$WORK_DIR/extract"
            info "Downloading ${_tarball_name} and SHA256SUMS from ${_base_url}..."
            download_file "${_base_url}/${_tarball_name}" "$WORK_DIR/dl/${_tarball_name}"
            download_file "${_base_url}/SHA256SUMS" "$WORK_DIR/dl/SHA256SUMS"
            verify_checksum "$WORK_DIR/dl/SHA256SUMS" "$_tarball_name" "$WORK_DIR/dl/${_tarball_name}"
            tar -xzf "$WORK_DIR/dl/${_tarball_name}" -C "$WORK_DIR/extract"
            BIN_SRC="$WORK_DIR/extract/${_bundle_name}/bin/ferraid"
            PKG_SRC="$WORK_DIR/extract/${_bundle_name}/packaging"
            validate_bin "$BIN_SRC"
            validate_packaging_dir "$PKG_SRC"
            ;;
        *)
            die "internal error: unexpected mode '$SRC_MODE'"
            ;;
    esac

    # Render all units/rules into an unprivileged staging directory first.
    STAGE_DIR="$WORK_DIR/stage"
    mkdir -p "$STAGE_DIR/systemd" "$STAGE_DIR/udev" "$STAGE_DIR/tmpfiles.d" "$STAGE_DIR/sysusers.d"

    for _unit in \
        ferraid@.service \
        ferraid-scrub@.service \
        ferraid-scrub@.timer \
        ferraid-notify.service \
        ferraid-notify.timer; do
        render_unit_or_rule "$PKG_SRC/systemd/$_unit" "$STAGE_DIR/systemd/$_unit"
    done
    render_unit_or_rule "$PKG_SRC/udev/90-ferraid.rules" "$STAGE_DIR/udev/90-ferraid.rules"
    cp "$PKG_SRC/tmpfiles.d/ferraid.conf" "$STAGE_DIR/tmpfiles.d/ferraid.conf"
    cp "$PKG_SRC/sysusers.d/ferraid.conf" "$STAGE_DIR/sysusers.d/ferraid.conf"

    BIN_DIR=$(dirname "$BIN_DST")
    run_root mkdir -p "$BIN_DIR" "$SYSTEMD_DIR" "$UDEV_DIR" "$TMPFILES_DIR" "$SYSUSERS_DIR"

    run_root install -m 0755 "$BIN_SRC" "$BIN_DST"
    for _unit in \
        ferraid@.service \
        ferraid-scrub@.service \
        ferraid-scrub@.timer \
        ferraid-notify.service \
        ferraid-notify.timer; do
        run_root install -m 0644 "$STAGE_DIR/systemd/$_unit" "$SYSTEMD_DIR/$_unit"
    done
    run_root install -m 0644 "$STAGE_DIR/udev/90-ferraid.rules" "$UDEV_DIR/90-ferraid.rules"
    run_root install -m 0644 "$STAGE_DIR/tmpfiles.d/ferraid.conf" "$TMPFILES_DIR/ferraid.conf"
    run_root install -m 0644 "$STAGE_DIR/sysusers.d/ferraid.conf" "$SYSUSERS_DIR/ferraid.conf"

    run_reloads 0
    info "ferraid installed to $BIN_DST"
    if [ -z "$DESTDIR" ]; then
        case ":${PATH:-}:" in
            *":${BIN_DIR}:"*) ;;
            *) info "Note: ${BIN_DIR} is not in PATH; invoke ${BIN_DST} or add ${BIN_DIR} to PATH." ;;
        esac
        if has_ferraid_mon_group; then
            info "Note: for non-root read-only monitoring (status, events, top), add your user to the ferraid-mon group: sudo usermod -aG ferraid-mon \$USER"
        fi
    fi
}

main "$@"
