//! Compile-time embedded systemd unit, udev rule, and tmpfiles config assets
//! powering `ferraid systemd install`.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

const EMBEDDED_SERVICE_TEMPLATE: &str =
    include_str!("../../../../packaging/systemd/ferraid@.service");
const EMBEDDED_UDEV_TEMPLATE: &str = include_str!("../../../../packaging/udev/90-ferraid.rules");
const EMBEDDED_TMPFILES_TEMPLATE: &str =
    include_str!("../../../../packaging/tmpfiles.d/ferraid.conf");

const DEFAULT_PACKAGED_BIN_PATH: &str = "/usr/bin/ferraid";

/// Relative installation path for the systemd template unit.
pub const SERVICE_REL_PATH: &str = "etc/systemd/system/ferraid@.service";
/// Relative installation path for the udev symlink rule.
pub const UDEV_REL_PATH: &str = "etc/udev/rules.d/90-ferraid.rules";
/// Relative installation path for the `systemd-tmpfiles` configuration.
pub const TMPFILES_REL_PATH: &str = "etc/tmpfiles.d/ferraid.conf";

const RELOAD_SPECS: &[(&str, &[&str])] = &[
    ("systemctl", &["daemon-reload"]),
    ("udevadm", &["control", "--reload-rules"]),
    (
        "systemd-tmpfiles",
        &["--create", "/etc/tmpfiles.d/ferraid.conf"],
    ),
];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// One rendered systemd/udev/tmpfiles asset ready to print or write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RenderedSystemdAsset {
    /// Destination path relative to the target root (no leading `/`).
    pub rel_path: &'static str,
    /// Rendered UTF-8 file contents.
    pub content: String,
}

impl RenderedSystemdAsset {
    /// Resolve the destination path beneath `root`.
    pub fn target_path(&self, root: &Path) -> PathBuf {
        root.join(self.rel_path)
    }
}

/// Outcome of one best-effort post-install reload command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadStep {
    pub command: String,
    pub ok: bool,
    pub detail: String,
}

/// Structured result of [`install_systemd_assets`] (also serialized for `--json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemdInstallOutcome {
    pub root: PathBuf,
    pub bin_path: PathBuf,
    pub installed_files: Vec<PathBuf>,
    pub reloads_attempted: bool,
    pub reloads: Vec<ReloadStep>,
}

fn validate_install_bin_path(path: &Path) -> Result<&str> {
    ensure!(
        path.is_absolute(),
        "binary path `{}` must be an absolute path",
        path.display()
    );
    let Some(s) = path.to_str() else {
        bail!("binary path `{}` must be valid UTF-8", path.display());
    };
    ensure!(!s.is_empty(), "binary path must not be empty");
    if s.bytes()
        .any(|b| b <= 0x20 || matches!(b, b'"' | b'\'' | b'\\' | 0x7f))
    {
        bail!(
            "binary path `{s}` contains unsupported whitespace, quote, backslash, or control characters"
        );
    }
    Ok(s)
}

/// Resolve and validate the `ferraid` executable path to embed into
/// `ferraid@.service` (`ExecStart=`) and `90-ferraid.rules` (`IMPORT{program}=`).
///
/// Uses `override_bin` verbatim if provided; otherwise resolves
/// [`std::env::current_exe`] and canonicalizes it (falling back to the raw
/// `current_exe` path if canonicalization fails).
pub fn resolve_install_bin_path(override_bin: Option<&Path>) -> Result<PathBuf> {
    let candidate = match override_bin {
        Some(p) => p.to_path_buf(),
        None => {
            let exe = std::env::current_exe().map_err(|e| {
                anyhow::Error::new(e).context(
                    "resolve current `ferraid` executable path (pass `--bin-path <PATH>` to override)",
                )
            })?;
            fs::canonicalize(&exe).unwrap_or(exe)
        }
    };
    validate_install_bin_path(&candidate)?;
    Ok(candidate)
}

/// Render all three embedded packaging assets with `bin_path` substituted into
/// `ferraid@.service` and `90-ferraid.rules` (leaving `ferraid.conf` verbatim).
pub fn render_embedded_assets(bin_path: &Path) -> Result<Vec<RenderedSystemdAsset>> {
    let bin_str = validate_install_bin_path(bin_path)?;
    Ok(vec![
        RenderedSystemdAsset {
            rel_path: SERVICE_REL_PATH,
            content: EMBEDDED_SERVICE_TEMPLATE.replace(DEFAULT_PACKAGED_BIN_PATH, bin_str),
        },
        RenderedSystemdAsset {
            rel_path: UDEV_REL_PATH,
            content: EMBEDDED_UDEV_TEMPLATE.replace(DEFAULT_PACKAGED_BIN_PATH, bin_str),
        },
        RenderedSystemdAsset {
            rel_path: TMPFILES_REL_PATH,
            content: EMBEDDED_TMPFILES_TEMPLATE.to_string(),
        },
    ])
}

fn format_command(prog: &str, args: &[&str]) -> String {
    let mut s = String::from(prog);
    for arg in args {
        s.push(' ');
        s.push_str(arg);
    }
    s
}

/// Return the best-effort reload commands that will run when installing under
/// `root` (empty when `root != "/"`).
pub fn planned_reload_commands(root: &Path) -> Vec<String> {
    if root == Path::new("/") {
        RELOAD_SPECS
            .iter()
            .map(|(prog, args)| format_command(prog, args))
            .collect()
    } else {
        Vec::new()
    }
}

fn is_permission_or_rofs(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
    ) || err.raw_os_error() == Some(libc::EROFS)
}

fn map_fs_write_err(err: io::Error, op: &str, path: &Path) -> anyhow::Error {
    let hint = if is_permission_or_rofs(&err) {
        "; re-run with `sudo`, or use `--print` / `--root <DIR>` for unprivileged or read-only systems"
    } else {
        ""
    };
    anyhow::Error::new(err).context(format!("{op} {}{hint}", path.display()))
}

fn atomic_write_0644(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("destination path has no parent: {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid destination filename: {}", path.display()))?;

    fs::create_dir_all(parent).map_err(|e| map_fs_write_err(e, "create directory", parent))?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(&tmp_path)
        .map_err(|e| map_fs_write_err(e, "create temp file", &tmp_path))?;

    let write_res: Result<()> = (|| {
        file.write_all(bytes)
            .map_err(|e| map_fs_write_err(e, "write temp file", &tmp_path))?;
        file.sync_all()
            .map_err(|e| map_fs_write_err(e, "fsync temp file", &tmp_path))?;
        file.set_permissions(fs::Permissions::from_mode(0o644))
            .map_err(|e| map_fs_write_err(e, "chmod 0644 temp file", &tmp_path))?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_fs_write_err(e, "install file", path));
    }

    if let Ok(dir) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(parent)
    {
        let _ = dir.sync_all();
    }

    Ok(())
}

fn collapse_single_line(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_reload_step(prog: &str, args: &[&str]) -> ReloadStep {
    let command = format_command(prog, args);
    match Command::new(prog).args(args).output() {
        Ok(out) if out.status.success() => ReloadStep {
            command,
            ok: true,
            detail: "ok".into(),
        },
        Ok(out) => {
            let stderr = collapse_single_line(&out.stderr);
            let msg = if !stderr.is_empty() {
                stderr
            } else {
                collapse_single_line(&out.stdout)
            };
            let detail = if msg.is_empty() {
                format!("exited with {}", out.status)
            } else {
                format!("exited with {}: {msg}", out.status)
            };
            ReloadStep {
                command,
                ok: false,
                detail,
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => ReloadStep {
            command,
            ok: false,
            detail: format!("`{prog}` not found in PATH"),
        },
        Err(e) => ReloadStep {
            command,
            ok: false,
            detail: format!("failed to execute `{prog}`: {e}"),
        },
    }
}

/// Atomically install the embedded systemd unit, udev rule, and tmpfiles config
/// under `root` with mode `0644`.
///
/// When `run_reloads && root == Path::new("/")`, runs best-effort
/// `systemctl daemon-reload`, `udevadm control --reload-rules`, and
/// `systemd-tmpfiles --create /etc/tmpfiles.d/ferraid.conf`, recording each
/// step's outcome without failing the install if a reload tool is unavailable.
pub fn install_systemd_assets(
    root: &Path,
    bin_path: &Path,
    run_reloads: bool,
) -> Result<SystemdInstallOutcome> {
    let assets = render_embedded_assets(bin_path)?;
    let mut installed_files = Vec::with_capacity(assets.len());
    for asset in &assets {
        let dest = asset.target_path(root);
        atomic_write_0644(&dest, asset.content.as_bytes())?;
        installed_files.push(dest);
    }

    let reloads_attempted = run_reloads && root == Path::new("/");
    let reloads = if reloads_attempted {
        RELOAD_SPECS
            .iter()
            .map(|(prog, args)| run_reload_step(prog, args))
            .collect()
    } else {
        Vec::new()
    };

    Ok(SystemdInstallOutcome {
        root: root.to_path_buf(),
        bin_path: bin_path.to_path_buf(),
        installed_files,
        reloads_attempted,
        reloads,
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    use ferraid_proto::rpc::RpcErrorCode;

    use super::*;
    use crate::control::errors::classify_error;
    use crate::test_support::tempdir;

    #[test]
    fn render_embedded_assets_substitutes_binary_path_and_preserves_tmpfiles() {
        let custom_bin = Path::new("/opt/ferraid/bin/ferraid");
        let assets = render_embedded_assets(custom_bin).unwrap();
        assert_eq!(assets.len(), 3);

        let service = &assets[0];
        assert_eq!(service.rel_path, SERVICE_REL_PATH);
        assert_eq!(
            service.target_path(Path::new("/")),
            PathBuf::from("/etc/systemd/system/ferraid@.service")
        );
        assert!(
            service
                .content
                .contains("ExecStart=/opt/ferraid/bin/ferraid serve %i"),
            "unexpected service content:\n{}",
            service.content
        );
        assert!(!service.content.contains("/usr/bin/ferraid"));

        let udev = &assets[1];
        assert_eq!(udev.rel_path, UDEV_REL_PATH);
        assert_eq!(
            udev.target_path(Path::new("/stage")),
            PathBuf::from("/stage/etc/udev/rules.d/90-ferraid.rules")
        );
        assert!(
            udev.content
                .contains("IMPORT{program}=\"/opt/ferraid/bin/ferraid internal udev-link %k\""),
            "unexpected udev content:\n{}",
            udev.content
        );
        assert!(!udev.content.contains("/usr/bin/ferraid"));

        let tmpfiles = &assets[2];
        assert_eq!(tmpfiles.rel_path, TMPFILES_REL_PATH);
        assert_eq!(tmpfiles.content, EMBEDDED_TMPFILES_TEMPLATE);
    }

    #[test]
    fn resolve_and_render_reject_invalid_binary_paths() {
        let bad_cases = [
            "",
            "ferraid",
            "relative/path/ferraid",
            "./ferraid",
            "/usr/local/bin/fer raid",
            "/usr/local/bin/fer\traid",
            "/usr/local/bin/fer\nraid",
            "/usr/local/bin/fer\rraid",
            "/usr/local/bin/fer\"raid",
            "/usr/local/bin/fer'raid",
            "/usr/local/bin/fer\\raid",
            "/usr/local/bin/fer\x7fraid",
            "/usr/local/bin/fer\x01raid",
        ];
        for bad in bad_cases {
            let p = Path::new(bad);
            assert!(
                resolve_install_bin_path(Some(p)).is_err(),
                "resolve_install_bin_path should reject {bad:?}"
            );
            assert!(
                render_embedded_assets(p).is_err(),
                "render_embedded_assets should reject {bad:?}"
            );
        }

        let non_utf8 = Path::new(OsStr::from_bytes(b"/usr/bin/ferraid-\xff"));
        assert!(resolve_install_bin_path(Some(non_utf8)).is_err());
        assert!(render_embedded_assets(non_utf8).is_err());

        // Valid override path passes even when it does not exist locally.
        let valid = Path::new("/usr/local/bin/ferraid-custom");
        assert_eq!(
            resolve_install_bin_path(Some(valid)).unwrap(),
            valid.to_path_buf()
        );

        // Default resolution uses current_exe() and produces a valid absolute path.
        let auto = resolve_install_bin_path(None).unwrap();
        assert!(auto.is_absolute());
    }

    #[test]
    fn install_systemd_assets_writes_0644_files_atomically_and_skips_reloads_for_non_root() {
        let tmp = tempdir();
        let root = tmp.path();
        let bin = Path::new("/usr/local/bin/ferraid");

        let outcome = install_systemd_assets(root, bin, true).unwrap();
        assert_eq!(outcome.root, root);
        assert_eq!(outcome.bin_path, bin);
        assert!(!outcome.reloads_attempted);
        assert!(outcome.reloads.is_empty());
        assert_eq!(outcome.installed_files.len(), 3);

        let expected = render_embedded_assets(bin).unwrap();
        for (asset, written) in expected.iter().zip(&outcome.installed_files) {
            assert_eq!(*written, asset.target_path(root));
            assert_eq!(fs::read_to_string(written).unwrap(), asset.content);
            let mode = fs::metadata(written).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o644, "expected mode 0644 for {}", written.display());

            // No leftover temp files in parent directory.
            let parent = written.parent().unwrap();
            let temps: Vec<_> = fs::read_dir(parent)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
                .collect();
            assert!(temps.is_empty(), "leftover temp files: {temps:?}");
        }

        // Re-installing with a new binary path atomically overwrites existing files.
        let bin2 = Path::new("/opt/bin/ferraid");
        let outcome2 = install_systemd_assets(root, bin2, true).unwrap();
        let svc_text = fs::read_to_string(&outcome2.installed_files[0]).unwrap();
        assert!(svc_text.contains("ExecStart=/opt/bin/ferraid serve %i"));

        // Planned reloads are populated only for root == "/".
        assert_eq!(planned_reload_commands(Path::new("/")).len(), 3);
        assert!(planned_reload_commands(root).is_empty());
    }

    #[test]
    fn permission_and_rofs_errors_carry_actionable_hint_and_preserve_io_classification() {
        let perm_err = map_fs_write_err(
            io::Error::from(io::ErrorKind::PermissionDenied),
            "create directory",
            Path::new("/etc/systemd/system"),
        );
        let perm_msg = format!("{perm_err:#}");
        assert!(perm_msg.contains("sudo"), "got: {perm_msg}");
        assert!(perm_msg.contains("--print"), "got: {perm_msg}");
        assert!(perm_msg.contains("--root <DIR>"), "got: {perm_msg}");
        assert_eq!(
            classify_error(&perm_err).rpc_code,
            RpcErrorCode::PermissionDenied
        );

        let rofs_err = map_fs_write_err(
            io::Error::from_raw_os_error(libc::EROFS),
            "install file",
            Path::new("/etc/systemd/system/ferraid@.service"),
        );
        let rofs_msg = format!("{rofs_err:#}");
        assert!(rofs_msg.contains("sudo"), "got: {rofs_msg}");
        assert!(rofs_msg.contains("--print"), "got: {rofs_msg}");
        assert!(rofs_msg.contains("--root <DIR>"), "got: {rofs_msg}");

        let missing_reload = run_reload_step("ferraid-nonexistent-reload-tool-xyz", &["--check"]);
        assert!(!missing_reload.ok);
        assert!(missing_reload.detail.contains("not found in PATH"));
    }
}
