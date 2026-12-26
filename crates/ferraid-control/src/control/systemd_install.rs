//! Compile-time embedded systemd unit, udev rule, and tmpfiles config assets
//! powering `ferraid systemd install`.

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Result, bail, ensure};
use ferraid_datapath::disk::fs_atomic::{CreatedPathsGuard, atomic_write};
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

/// Typed status of executing one post-install reload command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReloadStatus {
    /// Reload command exited with status 0.
    Ok,
    /// Reload tool binary was not found in `PATH` (`ENOENT`).
    NotFound,
    /// Installed reload tool exited non-zero or failed to execute.
    Failed {
        /// Numeric exit code when the process exited normally, or `None` on
        /// signal / spawn failure.
        status: Option<i32>,
        detail: String,
    },
}

/// Outcome of one best-effort post-install reload command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadStep {
    pub command: String,
    pub status: ReloadStatus,
}

impl ReloadStep {
    /// True iff the reload command exited cleanly (`ReloadStatus::Ok`).
    pub const fn is_ok(&self) -> bool {
        matches!(self.status, ReloadStatus::Ok)
    }

    /// True iff an installed reload tool exited non-zero or failed to execute
    /// (`ReloadStatus::Failed`). Absent tools (`ReloadStatus::NotFound`) do not
    /// count as reload failures.
    pub const fn is_failed(&self) -> bool {
        matches!(self.status, ReloadStatus::Failed { .. })
    }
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

impl SystemdInstallOutcome {
    /// True iff any installed reload tool failed (`ReloadStatus::Failed`).
    pub fn has_reload_failures(&self) -> bool {
        self.reloads.iter().any(ReloadStep::is_failed)
    }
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

fn attach_fs_write_hint(err: anyhow::Error, op: &str, path: &Path) -> anyhow::Error {
    let hint = if err
        .chain()
        .filter_map(|cause| cause.downcast_ref::<io::Error>())
        .any(is_permission_or_rofs)
    {
        "; re-run with `sudo`, or use `--print` / `--root <DIR>` for unprivileged or read-only systems"
    } else {
        ""
    };
    err.context(format!("{op} {}{hint}", path.display()))
}

enum PriorAsset {
    Absent,
    Existing { bytes: Vec<u8>, mode: u32 },
}

/// RAII rollback guard across multi-asset installation: restores overwritten
/// pre-existing files to their prior bytes + mode and removes any newly created
/// files and ancestor directories via [`CreatedPathsGuard`] on error.
struct InstallRollbackGuard {
    created: CreatedPathsGuard,
    restorations: Vec<(PathBuf, Vec<u8>, u32)>,
    armed: bool,
}

impl InstallRollbackGuard {
    fn new() -> Self {
        Self {
            created: CreatedPathsGuard::new(),
            restorations: Vec::new(),
            armed: true,
        }
    }

    fn record_installed(&mut self, dest: PathBuf, prior: PriorAsset) {
        match prior {
            PriorAsset::Absent => self.created.push_file(dest),
            PriorAsset::Existing { bytes, mode } => self.restorations.push((dest, bytes, mode)),
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
        self.created.disarm();
    }
}

impl Drop for InstallRollbackGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for (path, bytes, mode) in self.restorations.drain(..).rev() {
            let _ = atomic_write(&path, &bytes, mode);
        }
        // `self.created` drops next, removing newly created files then dirs in reverse order.
    }
}

fn create_dir_all_guarded(path: &Path, guard: &mut CreatedPathsGuard) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    match fs::create_dir(path) {
        Ok(()) => {
            guard.push_dirs([path.to_path_buf()]);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if path.is_dir() {
                Ok(())
            } else {
                Err(attach_fs_write_hint(
                    anyhow::Error::new(e),
                    "create directory",
                    path,
                ))
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
                return Err(attach_fs_write_hint(
                    anyhow::Error::new(e),
                    "create directory",
                    path,
                ));
            };
            create_dir_all_guarded(parent, guard)?;
            match fs::create_dir(path) {
                Ok(()) => {
                    guard.push_dirs([path.to_path_buf()]);
                    Ok(())
                }
                Err(e2) if e2.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
                Err(e2) => Err(attach_fs_write_hint(
                    anyhow::Error::new(e2),
                    "create directory",
                    path,
                )),
            }
        }
        Err(e) => Err(attach_fs_write_hint(
            anyhow::Error::new(e),
            "create directory",
            path,
        )),
    }
}

fn snapshot_prior_asset(path: &Path) -> Result<PriorAsset> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(PriorAsset::Absent),
        Err(e) => {
            return Err(attach_fs_write_hint(
                anyhow::Error::new(e),
                "read existing file",
                path,
            ));
        }
    };
    let mode = fs::metadata(path)
        .map_err(|e| attach_fs_write_hint(anyhow::Error::new(e), "stat existing file", path))?
        .permissions()
        .mode()
        & 0o7777;
    Ok(PriorAsset::Existing { bytes, mode })
}

fn atomic_write_0644_guarded(
    path: &Path,
    bytes: &[u8],
    rollback: &mut InstallRollbackGuard,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("destination path has no parent: {}", path.display()))?;

    create_dir_all_guarded(parent, &mut rollback.created)?;
    let prior = snapshot_prior_asset(path)?;
    atomic_write(path, bytes, 0o644).map_err(|e| attach_fs_write_hint(e, "install file", path))?;
    rollback.record_installed(path.to_path_buf(), prior);
    Ok(())
}

fn collapse_single_line(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_reload_step(prog: &str, args: &[&str]) -> ReloadStatus {
    match Command::new(prog).args(args).output() {
        Ok(out) if out.status.success() => ReloadStatus::Ok,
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
            ReloadStatus::Failed {
                status: out.status.code(),
                detail,
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => ReloadStatus::NotFound,
        Err(e) => ReloadStatus::Failed {
            status: None,
            detail: format!("failed to execute `{prog}`: {e}"),
        },
    }
}

fn execute_reload_step(prog: &str, args: &[&str]) -> ReloadStep {
    ReloadStep {
        command: format_command(prog, args),
        status: run_reload_step(prog, args),
    }
}

/// Atomically install the embedded systemd unit, udev rule, and tmpfiles config
/// under `root` with mode `0644`, rolling back all prior writes and newly
/// created directories if any asset fails to write.
///
/// When `run_reloads && root == Path::new("/")`, runs best-effort
/// `systemctl daemon-reload`, `udevadm control --reload-rules`, and
/// `systemd-tmpfiles --create /etc/tmpfiles.d/ferraid.conf`, recording each
/// step's typed [`ReloadStatus`] so callers can distinguish absent reload tools
/// (`NotFound`) from non-zero reload failures (`Failed`).
pub fn install_systemd_assets(
    root: &Path,
    bin_path: &Path,
    run_reloads: bool,
) -> Result<SystemdInstallOutcome> {
    let specs: &[(&str, &[&str])] = if run_reloads && root == Path::new("/") {
        RELOAD_SPECS
    } else {
        &[]
    };
    install_systemd_assets_inner(root, bin_path, specs)
}

/// Like [`install_systemd_assets`], running an explicit list of post-install
/// reload commands (exposed for host-tier tests).
#[cfg(any(test, feature = "test-utils"))]
pub fn install_systemd_assets_with_reloads(
    root: &Path,
    bin_path: &Path,
    reload_specs: &[(&str, &[&str])],
) -> Result<SystemdInstallOutcome> {
    install_systemd_assets_inner(root, bin_path, reload_specs)
}

fn install_systemd_assets_inner(
    root: &Path,
    bin_path: &Path,
    reload_specs: &[(&str, &[&str])],
) -> Result<SystemdInstallOutcome> {
    let assets = render_embedded_assets(bin_path)?;
    let mut installed_files = Vec::with_capacity(assets.len());
    let mut rollback = InstallRollbackGuard::new();
    for asset in &assets {
        let dest = asset.target_path(root);
        atomic_write_0644_guarded(&dest, asset.content.as_bytes(), &mut rollback)?;
        installed_files.push(dest);
    }
    rollback.disarm();

    let reloads_attempted = !reload_specs.is_empty();
    let reloads = reload_specs
        .iter()
        .map(|(prog, args)| execute_reload_step(prog, args))
        .collect();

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
    use std::os::unix::fs::PermissionsExt;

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
        let perm_err = attach_fs_write_hint(
            anyhow::Error::new(io::Error::from(io::ErrorKind::PermissionDenied)),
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

        let rofs_err = attach_fs_write_hint(
            anyhow::Error::new(io::Error::from_raw_os_error(libc::EROFS)),
            "install file",
            Path::new("/etc/systemd/system/ferraid@.service"),
        );
        let rofs_msg = format!("{rofs_err:#}");
        assert!(rofs_msg.contains("sudo"), "got: {rofs_msg}");
        assert!(rofs_msg.contains("--print"), "got: {rofs_msg}");
        assert!(rofs_msg.contains("--root <DIR>"), "got: {rofs_msg}");

        let missing_status = run_reload_step("ferraid-nonexistent-reload-tool-xyz", &["--check"]);
        assert_eq!(missing_status, ReloadStatus::NotFound);
        let missing_step = execute_reload_step("ferraid-nonexistent-reload-tool-xyz", &["--check"]);
        assert!(!missing_step.is_ok());
        assert!(!missing_step.is_failed());
        assert_eq!(missing_step.status, ReloadStatus::NotFound);
    }

    #[test]
    fn install_systemd_assets_rolls_back_prior_and_new_files_on_partial_failure() {
        let bin = Path::new("/opt/new/bin/ferraid");

        // 1. Read-only asset-2 dir (when non-root) restores pre-existing asset 1 content & mode.
        if !crate::control::pool_service::is_root() {
            let tmp = tempdir();
            let root = tmp.path();
            let svc_path = root.join(SERVICE_REL_PATH);
            let udev_dir = root.join(UDEV_REL_PATH).parent().unwrap().to_path_buf();
            fs::create_dir_all(svc_path.parent().unwrap()).unwrap();
            fs::create_dir_all(&udev_dir).unwrap();
            let old_content = b"# prior service content\nExecStart=/usr/old/ferraid serve %i\n";
            fs::write(&svc_path, old_content).unwrap();
            fs::set_permissions(&svc_path, fs::Permissions::from_mode(0o640)).unwrap();

            struct RestoreDirMode(PathBuf);
            impl Drop for RestoreDirMode {
                fn drop(&mut self) {
                    let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
                }
            }
            let _restore = RestoreDirMode(udev_dir.clone());
            fs::set_permissions(&udev_dir, fs::Permissions::from_mode(0o555)).unwrap();

            let err = install_systemd_assets(root, bin, false).unwrap_err();
            assert_eq!(
                classify_error(&err).rpc_code,
                RpcErrorCode::PermissionDenied,
                "err: {err:#}"
            );
            assert_eq!(
                fs::read(&svc_path).unwrap(),
                old_content,
                "asset 1 must be restored to prior content after asset 2 fails"
            );
            assert_eq!(
                fs::metadata(&svc_path).unwrap().permissions().mode() & 0o777,
                0o640,
                "asset 1 must restore prior mode"
            );
            assert!(!root.join(UDEV_REL_PATH).exists());
            assert!(!root.join(TMPFILES_REL_PATH).exists());
        }

        // 2. Root-safe rollback when asset 2 fails at rename (non-empty directory at target path):
        //    pre-existing asset 1 is restored verbatim.
        {
            let tmp = tempdir();
            let root = tmp.path();
            let svc_path = root.join(SERVICE_REL_PATH);
            let udev_blocker = root.join(UDEV_REL_PATH);
            fs::create_dir_all(svc_path.parent().unwrap()).unwrap();
            fs::create_dir_all(udev_blocker.join("child")).unwrap();
            let old_content = b"# existing service\n";
            fs::write(&svc_path, old_content).unwrap();

            assert!(install_systemd_assets(root, bin, false).is_err());
            assert_eq!(fs::read(&svc_path).unwrap(), old_content);
            assert!(!root.join(TMPFILES_REL_PATH).exists());
        }

        // 3. Fresh install rollback when asset 2 fails creating parent dir:
        //    newly created asset 1 and its newly created parent dirs are removed.
        {
            let tmp = tempdir();
            let root = tmp.path();
            let udev_parent = root.join(UDEV_REL_PATH).parent().unwrap().to_path_buf();
            fs::create_dir_all(udev_parent.parent().unwrap()).unwrap();
            // Place a regular file where `etc/udev/rules.d` dir must be created.
            fs::write(&udev_parent, b"blocking-file").unwrap();

            let err = install_systemd_assets(root, bin, false).unwrap_err();
            assert!(
                format!("{err:#}").contains("create directory"),
                "expected create directory context, got: {err:#}"
            );
            assert_eq!(
                err.chain()
                    .find_map(|c| c.downcast_ref::<io::Error>())
                    .map(io::Error::kind),
                Some(io::ErrorKind::AlreadyExists),
                "expected AlreadyExists cause, got: {err:#}"
            );
            assert!(!root.join(SERVICE_REL_PATH).exists());
            assert!(!root.join("etc/systemd/system").exists());
            assert!(!root.join("etc/systemd").exists());
            assert!(udev_parent.is_file());
        }
    }

    #[test]
    fn run_reload_step_distinguishes_ok_not_found_and_failed() {
        let tmp = tempdir();
        let ok_script = tmp.path().join("reload_ok.sh");
        fs::write(&ok_script, b"#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&ok_script, fs::Permissions::from_mode(0o755)).unwrap();

        let fail_script = tmp.path().join("reload_fail.sh");
        fs::write(
            &fail_script,
            b"#!/bin/sh\necho 'systemd reload boom' >&2\nexit 7\n",
        )
        .unwrap();
        fs::set_permissions(&fail_script, fs::Permissions::from_mode(0o755)).unwrap();

        let ok_str = ok_script.to_str().unwrap();
        let fail_str = fail_script.to_str().unwrap();

        assert_eq!(run_reload_step(ok_str, &[]), ReloadStatus::Ok);
        assert_eq!(
            run_reload_step("ferraid-nonexistent-reload-tool-xyz", &[]),
            ReloadStatus::NotFound
        );
        match run_reload_step(fail_str, &[]) {
            ReloadStatus::Failed { status, detail } => {
                assert_eq!(status, Some(7));
                assert!(detail.contains("systemd reload boom"), "detail: {detail}");
            }
            other => panic!("expected Failed, got {other:?}"),
        }

        let root_ok = tmp.path().join("root_ok");
        let bin = Path::new("/usr/local/bin/ferraid");
        let outcome_ok = install_systemd_assets_with_reloads(
            &root_ok,
            bin,
            &[
                (ok_str, &[]),
                ("ferraid-nonexistent-reload-tool-xyz", &["--check"]),
            ],
        )
        .unwrap();
        assert!(outcome_ok.reloads_attempted);
        assert!(!outcome_ok.has_reload_failures());
        assert_eq!(outcome_ok.reloads[0].status, ReloadStatus::Ok);
        assert_eq!(outcome_ok.reloads[1].status, ReloadStatus::NotFound);

        let root_fail = tmp.path().join("root_fail");
        let outcome_fail = install_systemd_assets_with_reloads(
            &root_fail,
            bin,
            &[
                ("ferraid-nonexistent-reload-tool-xyz", &[]),
                (fail_str, &[]),
            ],
        )
        .unwrap();
        assert!(outcome_fail.reloads_attempted);
        assert!(outcome_fail.has_reload_failures());
        assert!(outcome_fail.reloads[1].is_failed());

        // Verify multiline stderr collapse, stdout-only error, and empty output via /bin/sh -c.
        match run_reload_step(
            "/bin/sh",
            &["-c", "printf 'first line\\n  second\\tline\\n' >&2; exit 3"],
        ) {
            ReloadStatus::Failed { status, detail } => {
                assert_eq!(status, Some(3));
                assert!(
                    detail.contains("first line second line"),
                    "multiline stderr must collapse to one line, got: {detail}"
                );
            }
            other => panic!("expected Failed for multiline stderr, got {other:?}"),
        }
        match run_reload_step("/bin/sh", &["-c", "echo 'stdout only detail'; exit 4"]) {
            ReloadStatus::Failed { status, detail } => {
                assert_eq!(status, Some(4));
                assert!(
                    detail.contains("stdout only detail"),
                    "stdout-only failure must populate detail, got: {detail}"
                );
            }
            other => panic!("expected Failed for stdout-only failure, got {other:?}"),
        }
        match run_reload_step("/bin/sh", &["-c", "exit 5"]) {
            ReloadStatus::Failed { status, detail } => {
                assert_eq!(status, Some(5));
                assert_eq!(detail, "exited with exit status: 5");
            }
            other => panic!("expected Failed for empty output, got {other:?}"),
        }
    }
}
