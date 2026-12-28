//! Hermetic integration tests for `install.sh` and `packaging/bundle.sh`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use ferraid_control::control::systemd::unit_installed_in;
use tempfile::TempDir;

const SYSTEMD_UNITS: &[&str] = &[
    "ferraid@.service",
    "ferraid-scrub@.service",
    "ferraid-scrub@.timer",
    "ferraid-notify.service",
    "ferraid-notify.timer",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn install_sh_path() -> PathBuf {
    repo_root().join("install.sh")
}

fn bundle_sh_path() -> PathBuf {
    repo_root().join("packaging/bundle.sh")
}

fn write_executable(path: &Path, content: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn create_dummy_bin(dir: &Path) -> PathBuf {
    let bin = dir.join("ferraid");
    write_executable(&bin, b"#!/bin/sh\necho ferraid-stub\n");
    bin
}

fn expected_rel_files(prefix: &str) -> Vec<(String, u32)> {
    let mut files = Vec::new();
    let (bin_rel, systemd_rel, udev_rel, tmpfiles_rel, sysusers_rel) = if prefix == "/usr" {
        (
            "usr/bin/ferraid".to_string(),
            "usr/lib/systemd/system",
            "usr/lib/udev/rules.d",
            "usr/lib/tmpfiles.d",
            "usr/lib/sysusers.d",
        )
    } else {
        let trimmed = prefix.trim_start_matches('/').trim_end_matches('/');
        (
            format!("{trimmed}/bin/ferraid"),
            "usr/local/lib/systemd/system",
            "etc/udev/rules.d",
            "etc/tmpfiles.d",
            "etc/sysusers.d",
        )
    };
    files.push((bin_rel, 0o755));
    for unit in SYSTEMD_UNITS {
        files.push((format!("{systemd_rel}/{unit}"), 0o644));
    }
    files.push((format!("{udev_rel}/90-ferraid.rules"), 0o644));
    files.push((format!("{tmpfiles_rel}/ferraid.conf"), 0o644));
    files.push((format!("{sysusers_rel}/ferraid.conf"), 0o644));
    files
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let Ok(entries) = fs::read_dir(cur) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let ft = entry.file_type().unwrap();
            if ft.is_dir() {
                walk(base, &path, out);
            } else {
                let rel = path
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                out.insert(rel, fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn assert_output_ok(out: &Output, label: &str) {
    assert!(
        out.status.success(),
        "{label} failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn run_piped_install(
    script_bytes: &[u8],
    args: &[&str],
    cwd: &Path,
    path_env: Option<&str>,
) -> Output {
    let mut cmd = Command::new("sh");
    cmd.arg("-s").arg("--").args(args);
    cmd.current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(p) = path_env {
        cmd.env("PATH", p);
    }
    let mut child = cmd.spawn().unwrap();
    child.stdin.take().unwrap().write_all(script_bytes).unwrap();
    child.wait_with_output().unwrap()
}

fn command_in_path(name: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {name} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|s| s.success())
}

fn copy_packaging_dir(src: &Path, dst: &Path) {
    fn walk(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).unwrap();
        for entry in fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let sp = entry.path();
            let dp = dst.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                walk(&sp, &dp);
            } else {
                fs::copy(&sp, &dp).unwrap();
            }
        }
    }
    walk(src, dst);
}

fn norm_arch() -> &'static str {
    let out = Command::new("uname").arg("-m").output().unwrap();
    assert_output_ok(&out, "uname -m");
    match String::from_utf8_lossy(&out.stdout).trim() {
        "x86_64" | "amd64" => "x86_64",
        "aarch64" | "arm64" => "aarch64",
        other => panic!("unexpected host arch: {other}"),
    }
}

struct StaticHttpServer {
    addr: String,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl StaticHttpServer {
    fn start(dir: PathBuf) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let join = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Acquire) {
                    break;
                }
                let Ok(mut stream) = stream else {
                    continue;
                };
                let mut req_buf = [0u8; 4096];
                let n = stream.read(&mut req_buf).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let raw_path = req
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");
                let rel = raw_path.trim_start_matches('/');
                if rel.is_empty() || rel.contains("..") || rel.contains('/') {
                    let body = b"not found";
                    let header = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(body);
                    continue;
                }
                let target = dir.join(rel);
                match fs::read(&target) {
                    Ok(body) => {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                    Err(_) => {
                        let body = b"not found";
                        let header = format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    }
                }
            }
        });

        Self {
            addr: format!("http://{addr}"),
            stop,
            join: Some(join),
        }
    }

    fn url(&self) -> &str {
        &self.addr
    }
}

impl Drop for StaticHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let host_port = self.addr.trim_start_matches("http://");
        let _ = TcpStream::connect(host_port);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

#[test]
fn installer_scripts_pass_posix_syntax_and_pipe_safety_checks() {
    for script in [install_sh_path(), bundle_sh_path()] {
        let mode = fs::metadata(&script).unwrap().permissions().mode();
        assert_ne!(mode & 0o111, 0, "{} must be executable", script.display());

        let sh_out = Command::new("sh").arg("-n").arg(&script).output().unwrap();
        assert_output_ok(&sh_out, &format!("sh -n {}", script.display()));

        if command_in_path("bash") {
            let bash_out = Command::new("bash")
                .args(["--posix", "-n"])
                .arg(&script)
                .output()
                .unwrap();
            assert_output_ok(&bash_out, &format!("bash --posix -n {}", script.display()));
        }
    }

    let install_src = fs::read_to_string(install_sh_path()).unwrap();
    let last_line = install_src
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap();
    assert_eq!(
        last_line.trim(),
        "main \"$@\"",
        "install.sh must invoke main \"$@\" on its final non-empty line for curl-pipe safety"
    );
}

#[test]
fn installer_local_repo_staged_install_rewrites_paths_verifies_units_and_uninstalls() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");

    let out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&out, "local staged install");

    for (rel, expected_mode) in expected_rel_files("/usr/local") {
        let p = stage.join(&rel);
        assert!(p.is_file(), "missing installed file: {}", p.display());
        let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, expected_mode, "wrong mode for {}", p.display());
    }

    for rel in [
        "usr/local/lib/systemd/system/ferraid@.service",
        "usr/local/lib/systemd/system/ferraid-scrub@.service",
        "usr/local/lib/systemd/system/ferraid-notify.service",
        "etc/udev/rules.d/90-ferraid.rules",
    ] {
        let text = fs::read_to_string(stage.join(rel)).unwrap();
        assert!(
            !text.contains("/usr/bin/ferraid"),
            "{rel} still contains /usr/bin/ferraid:\n{text}"
        );
        assert!(
            text.contains("/usr/local/bin/ferraid"),
            "{rel} missing /usr/local/bin/ferraid:\n{text}"
        );
    }

    let staged_unit = stage.join("usr/local/lib/systemd/system/ferraid@.service");
    assert!(unit_installed_in(&[staged_unit.as_path()]));

    if command_in_path("systemd-analyze") {
        let stage_bin_sh = stage.join("bin/sh");
        write_executable(&stage_bin_sh, b"#!/bin/sh\nexit 0\n");

        let unit_paths: Vec<PathBuf> = SYSTEMD_UNITS
            .iter()
            .map(|u| stage.join("usr/local/lib/systemd/system").join(u))
            .collect();
        let verify_out = Command::new("systemd-analyze")
            .args([
                "verify",
                "--man=no",
                "--recursive-errors=no",
                &format!("--root={}", stage.display()),
            ])
            .args(&unit_paths)
            .output()
            .unwrap();
        let _ = fs::remove_file(&stage_bin_sh);
        let _ = fs::remove_dir(stage.join("bin"));
        assert_output_ok(&verify_out, "systemd-analyze verify staged units");
    }

    // Create sentinel config files that uninstall must preserve.
    let pool_cfg = stage.join("var/lib/ferraid/pools/keep/config.img");
    fs::create_dir_all(pool_cfg.parent().unwrap()).unwrap();
    fs::write(&pool_cfg, b"keep-pool-config").unwrap();
    let env_file = stage.join("etc/default/ferraid");
    fs::create_dir_all(env_file.parent().unwrap()).unwrap();
    fs::write(&env_file, b"FERRAID_SCAN_DIRS=\n").unwrap();

    let uninst = Command::new(install_sh_path())
        .args(["--uninstall", "--destdir", stage.to_str().unwrap()])
        .output()
        .unwrap();
    assert_output_ok(&uninst, "staged uninstall");

    for (rel, _) in expected_rel_files("/usr/local") {
        assert!(
            !stage.join(&rel).exists(),
            "uninstall left behind {}",
            stage.join(&rel).display()
        );
    }
    assert_eq!(fs::read(&pool_cfg).unwrap(), b"keep-pool-config");
    assert_eq!(fs::read(&env_file).unwrap(), b"FERRAID_SCAN_DIRS=\n");

    // Second uninstall is idempotent.
    let uninst2 = Command::new(install_sh_path())
        .args(["--uninstall", "--destdir", stage.to_str().unwrap()])
        .output()
        .unwrap();
    assert_output_ok(&uninst2, "second staged uninstall");
}

#[test]
fn installer_usr_prefix_targets_distro_lib_dirs_and_preserves_usr_bin() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");

    let out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--prefix",
            "/usr",
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&out, "usr prefix install");

    for (rel, expected_mode) in expected_rel_files("/usr") {
        let p = stage.join(&rel);
        assert!(p.is_file(), "missing installed file: {}", p.display());
        let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, expected_mode, "wrong mode for {}", p.display());
    }

    let unit = fs::read_to_string(stage.join("usr/lib/systemd/system/ferraid@.service")).unwrap();
    assert!(
        unit.contains("ExecStart=/usr/bin/ferraid serve %i"),
        "expected /usr/bin/ferraid preserved verbatim:\n{unit}"
    );

    let uninst = Command::new(install_sh_path())
        .args([
            "--uninstall",
            "--prefix",
            "/usr",
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&uninst, "usr prefix uninstall");

    for (rel, _) in expected_rel_files("/usr") {
        assert!(!stage.join(&rel).exists(), "left behind {rel}");
    }
}

#[test]
fn installer_refuses_shadowing_distro_packaged_unit_unless_forced() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");
    let distro_unit = stage.join("usr/lib/systemd/system/ferraid@.service");
    fs::create_dir_all(distro_unit.parent().unwrap()).unwrap();
    fs::write(&distro_unit, b"[Unit]\nDescription=distro\n").unwrap();

    let denied = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !denied.status.success(),
        "must refuse shadowing distro unit"
    );
    let stderr = String::from_utf8_lossy(&denied.stderr);
    assert!(stderr.contains("distro-packaged"), "got: {stderr}");
    assert!(stderr.contains("--force"), "got: {stderr}");
    assert!(
        !stage
            .join("usr/local/lib/systemd/system/ferraid@.service")
            .exists()
    );

    let forced = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage.to_str().unwrap(),
            "--force",
        ])
        .output()
        .unwrap();
    assert_output_ok(&forced, "forced install alongside distro unit");
    assert!(
        stage
            .join("usr/local/lib/systemd/system/ferraid@.service")
            .is_file()
    );
}

#[test]
fn installer_bundle_and_extracted_tarball_install_matches_local_install() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let dist = tmp.path().join("dist");
    let stage_local = tmp.path().join("stage-local");
    let stage_tar = tmp.path().join("stage-tar");
    let extract = tmp.path().join("extract");
    fs::create_dir_all(&extract).unwrap();

    let local_out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage_local.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&local_out, "local reference install");

    let bundle_out = Command::new(bundle_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--out-dir",
            dist.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&bundle_out, "bundle.sh");

    assert!(dist.join("install.sh").is_file());
    let sum_check = Command::new("sha256sum")
        .args(["-c", "SHA256SUMS"])
        .current_dir(&dist)
        .output()
        .unwrap();
    assert_output_ok(&sum_check, "sha256sum -c SHA256SUMS");

    let arch = norm_arch();
    let bundle_name = format!("ferraid-{arch}-unknown-linux-gnu");
    let tarball = dist.join(format!("{bundle_name}.tar.gz"));
    let untar = Command::new("tar")
        .args([
            "-xzf",
            tarball.to_str().unwrap(),
            "-C",
            extract.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&untar, "extract release tarball");

    // Put a failing cargo stub ahead on PATH to prove tarball install never invokes cargo.
    let stub_bin = tmp.path().join("stub-bin");
    write_executable(
        &stub_bin.join("cargo"),
        b"#!/bin/sh\necho unexpected cargo >&2\nexit 99\n",
    );
    let path_env = format!(
        "{}:{}",
        stub_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let tar_install = Command::new(extract.join(&bundle_name).join("install.sh"))
        .args(["--destdir", stage_tar.to_str().unwrap()])
        .current_dir(extract.join(&bundle_name))
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_output_ok(&tar_install, "extracted tarball install");

    assert_eq!(snapshot_tree(&stage_local), snapshot_tree(&stage_tar));
}

#[test]
fn installer_piped_over_stdin_downloads_verifies_sha256_and_rejects_tampered_tarball() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let dist = tmp.path().join("dist");
    let stage_local = tmp.path().join("stage-local");
    let stage_piped = tmp.path().join("stage-piped");
    let stage_bad = tmp.path().join("stage-bad");

    let local_out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage_local.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&local_out, "local reference install");

    let bundle_out = Command::new(bundle_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--out-dir",
            dist.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_output_ok(&bundle_out, "bundle.sh");

    let server = StaticHttpServer::start(dist.clone());
    let script_bytes = fs::read(install_sh_path()).unwrap();

    // Run from repo_root() intentionally to prove piped `sh` does NOT mistake
    // the working directory for a local repo checkout.
    let piped_ok = run_piped_install(
        &script_bytes,
        &[
            "--release-url",
            server.url(),
            "--destdir",
            stage_piped.to_str().unwrap(),
        ],
        &repo_root(),
        None,
    );
    assert_output_ok(&piped_ok, "piped release install");
    assert_eq!(snapshot_tree(&stage_local), snapshot_tree(&stage_piped));

    // Flip 1 byte in the tarball and verify SHA256 verification aborts cleanly.
    let arch = norm_arch();
    let tarball = dist.join(format!("ferraid-{arch}-unknown-linux-gnu.tar.gz"));
    let mut bytes = fs::read(&tarball).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    fs::write(&tarball, &bytes).unwrap();

    let piped_bad = run_piped_install(
        &script_bytes,
        &[
            "--release-url",
            server.url(),
            "--destdir",
            stage_bad.to_str().unwrap(),
        ],
        &repo_root(),
        None,
    );
    assert!(
        !piped_bad.status.success(),
        "tampered tarball must fail checksum check"
    );
    let stderr = String::from_utf8_lossy(&piped_bad.stderr);
    assert!(
        stderr.contains("SHA256") || stderr.contains("checksum"),
        "expected checksum error, got: {stderr}"
    );
    assert!(
        snapshot_tree(&stage_bad).is_empty(),
        "failed checksum install must leave staging dir empty"
    );
}

#[test]
fn installer_piped_from_source_clones_git_repo_and_builds_with_cargo() {
    let tmp = TempDir::new().unwrap();
    let fake_repo = tmp.path().join("fake-repo");
    fs::create_dir_all(&fake_repo).unwrap();
    fs::write(fake_repo.join("Cargo.toml"), b"[workspace]\nmembers = []\n").unwrap();
    copy_packaging_dir(&repo_root().join("packaging"), &fake_repo.join("packaging"));
    fs::copy(install_sh_path(), fake_repo.join("install.sh")).unwrap();

    let git_env = [
        ("GIT_AUTHOR_NAME", "Test User"),
        ("GIT_AUTHOR_EMAIL", "test@example.com"),
        ("GIT_COMMITTER_NAME", "Test User"),
        ("GIT_COMMITTER_EMAIL", "test@example.com"),
    ];
    let init = Command::new("git")
        .args(["-c", "init.defaultBranch=main", "init"])
        .current_dir(&fake_repo)
        .output()
        .unwrap();
    assert_output_ok(&init, "git init");
    let add = Command::new("git")
        .args(["add", "."])
        .current_dir(&fake_repo)
        .output()
        .unwrap();
    assert_output_ok(&add, "git add");
    let commit = Command::new("git")
        .args(["commit", "-m", "initial"])
        .current_dir(&fake_repo)
        .envs(git_env)
        .output()
        .unwrap();
    assert_output_ok(&commit, "git commit");

    let stub_bin = tmp.path().join("stub-bin");
    write_executable(
        &stub_bin.join("cargo"),
        br#"#!/bin/sh
set -eu
if [ "$*" != "build --release -p ferraid-cli --bin ferraid" ]; then
    echo "unexpected cargo args: $*" >&2
    exit 98
fi
mkdir -p target/release
printf '#!/bin/sh\necho built-from-git-stub\n' > target/release/ferraid
chmod 0755 target/release/ferraid
"#,
    );
    let path_env = format!(
        "{}:{}",
        stub_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let stage = tmp.path().join("stage");
    let script_bytes = fs::read(install_sh_path()).unwrap();
    let git_url = format!("file://{}", fake_repo.display());
    let out = run_piped_install(
        &script_bytes,
        &[
            "--from-source",
            "--git-url",
            &git_url,
            "--destdir",
            stage.to_str().unwrap(),
        ],
        tmp.path(),
        Some(&path_env),
    );
    assert_output_ok(&out, "piped --from-source install");

    for (rel, expected_mode) in expected_rel_files("/usr/local") {
        let p = stage.join(&rel);
        assert!(p.is_file(), "missing {}", p.display());
        let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, expected_mode, "wrong mode for {}", p.display());
    }
    let bin_bytes = fs::read(stage.join("usr/local/bin/ferraid")).unwrap();
    assert_eq!(bin_bytes, b"#!/bin/sh\necho built-from-git-stub\n");
}

#[test]
fn installer_local_repo_cargo_build_no_build_dry_run_and_destdir_skips_reloads() {
    let tmp = TempDir::new().unwrap();
    let fake_repo = tmp.path().join("local-repo");
    fs::create_dir_all(&fake_repo).unwrap();
    fs::write(fake_repo.join("Cargo.toml"), b"[workspace]\nmembers = []\n").unwrap();
    copy_packaging_dir(&repo_root().join("packaging"), &fake_repo.join("packaging"));
    let local_install = fake_repo.join("install.sh");
    fs::copy(install_sh_path(), &local_install).unwrap();
    let mut perms = fs::metadata(&local_install).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&local_install, perms).unwrap();

    let stub_bin = tmp.path().join("stub-bin");
    write_executable(
        &stub_bin.join("cargo"),
        br#"#!/bin/sh
set -eu
if [ "$*" != "build --release -p ferraid-cli --bin ferraid" ]; then
    echo "unexpected cargo args: $*" >&2
    exit 98
fi
mkdir -p target/release
printf '#!/bin/sh\necho built-local-stub\n' > target/release/ferraid
chmod 0755 target/release/ferraid
"#,
    );
    for forbidden in [
        "systemctl",
        "udevadm",
        "systemd-tmpfiles",
        "systemd-sysusers",
        "groupadd",
        "sudo",
    ] {
        write_executable(
            &stub_bin.join(forbidden),
            format!("#!/bin/sh\necho forbidden command {forbidden} invoked >&2\nexit 97\n")
                .as_bytes(),
        );
    }
    let path_env = format!(
        "{}:{}",
        stub_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let stage = tmp.path().join("stage");

    // 1. --dry-run must not invoke cargo or write any files.
    let dry = Command::new(&local_install)
        .args(["--dry-run", "--destdir", stage.to_str().unwrap()])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_output_ok(&dry, "dry-run");
    assert!(snapshot_tree(&stage).is_empty());
    assert!(!fake_repo.join("target/release/ferraid").exists());

    // 2. --no-build fails when target/release/ferraid is missing.
    let no_build_fail = Command::new(&local_install)
        .args(["--no-build", "--destdir", stage.to_str().unwrap()])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert!(
        !no_build_fail.status.success(),
        "--no-build must fail without target/release/ferraid"
    );

    // 3. Default local install invokes stub cargo, installs all 9 files, and
    //    succeeds despite failing reload/sudo stubs on PATH.
    let built = Command::new(&local_install)
        .args(["--destdir", stage.to_str().unwrap()])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_output_ok(&built, "local install with stub cargo");
    for (rel, expected_mode) in expected_rel_files("/usr/local") {
        let p = stage.join(&rel);
        assert!(p.is_file(), "missing {}", p.display());
        let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, expected_mode);
    }
    assert_eq!(
        fs::read(stage.join("usr/local/bin/ferraid")).unwrap(),
        b"#!/bin/sh\necho built-local-stub\n"
    );

    // 4. --no-build now succeeds using the existing target/release/ferraid.
    let stage2 = tmp.path().join("stage2");
    let no_build_ok = Command::new(&local_install)
        .args(["--no-build", "--destdir", stage2.to_str().unwrap()])
        .env("PATH", &path_env)
        .output()
        .unwrap();
    assert_output_ok(&no_build_ok, "--no-build with prebuilt binary");
    assert_eq!(snapshot_tree(&stage), snapshot_tree(&stage2));
}

#[test]
fn installer_rejects_invalid_prefixes_conflicting_flags_and_unknown_args() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");
    let bin_s = dummy_bin.to_str().unwrap();
    let stage_s = stage.to_str().unwrap();

    let help = Command::new(install_sh_path())
        .arg("--help")
        .output()
        .unwrap();
    assert_output_ok(&help, "--help");

    let bad_cases: &[&[&str]] = &[
        &["--prefix", "relative/path", "--destdir", stage_s],
        &["--prefix", "/", "--destdir", stage_s],
        &["--prefix", "/tmp/has space", "--destdir", stage_s],
        &["--prefix", "/tmp/bad&char", "--destdir", stage_s],
        &["--from-source", "--from-release", "--destdir", stage_s],
        &["--bin", bin_s, "--from-release", "--destdir", stage_s],
        &["--bin", bin_s, "--from-source", "--destdir", stage_s],
        &["--from-source", "--no-build", "--destdir", stage_s],
        &["--prefix"],
        &["--unknown-flag"],
    ];

    for args in bad_cases {
        let out = Command::new(install_sh_path())
            .args(*args)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success:\n{}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
    assert!(snapshot_tree(&stage).is_empty());
}

#[test]
fn installer_falls_back_to_usr_local_lib_when_etc_udev_is_readonly() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");
    let etc_udev = stage.join("etc/udev/rules.d");
    fs::create_dir_all(&etc_udev).unwrap();
    let mut ro = fs::metadata(&etc_udev).unwrap().permissions();
    ro.set_mode(0o555);
    fs::set_permissions(&etc_udev, ro).unwrap();

    let out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let fallback_rule = stage.join("usr/local/lib/udev/rules.d/90-ferraid.rules");
    let etc_rule = etc_udev.join("90-ferraid.rules");

    if !out.status.success() {
        let mut rw = fs::metadata(&etc_udev).unwrap().permissions();
        rw.set_mode(0o755);
        let _ = fs::set_permissions(&etc_udev, rw);
        assert_output_ok(&out, "install with read-only /etc/udev/rules.d");
    }

    assert!(
        fallback_rule.is_file(),
        "expected fallback udev rule at {}",
        fallback_rule.display()
    );
    let mode = fs::metadata(&fallback_rule).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o644);
    let text = fs::read_to_string(&fallback_rule).unwrap();
    assert!(!text.contains("/usr/bin/ferraid"), "{text}");
    assert!(text.contains("/usr/local/bin/ferraid"), "{text}");
    assert!(!etc_rule.exists());

    let uninst = Command::new(install_sh_path())
        .args(["--uninstall", "--destdir", stage.to_str().unwrap()])
        .output()
        .unwrap();

    let mut rw = fs::metadata(&etc_udev).unwrap().permissions();
    rw.set_mode(0o755);
    fs::set_permissions(&etc_udev, rw).unwrap();

    assert_output_ok(&uninst, "uninstall with fallback udev rule");
    assert!(!fallback_rule.exists());
}

#[test]
fn installer_preflight_aborts_before_writing_anything_when_target_dir_is_readonly() {
    let tmp = TempDir::new().unwrap();
    let dummy_bin = create_dummy_bin(tmp.path());
    let stage = tmp.path().join("stage");
    let ro_parent = stage.join("usr/local/lib/systemd");
    fs::create_dir_all(&ro_parent).unwrap();
    let mut ro = fs::metadata(&ro_parent).unwrap().permissions();
    ro.set_mode(0o555);
    fs::set_permissions(&ro_parent, ro).unwrap();

    let out = Command::new(install_sh_path())
        .args([
            "--bin",
            dummy_bin.to_str().unwrap(),
            "--destdir",
            stage.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    let mut rw = fs::metadata(&ro_parent).unwrap().permissions();
    rw.set_mode(0o755);
    fs::set_permissions(&ro_parent, rw).unwrap();

    assert!(
        !out.status.success(),
        "expected preflight failure on read-only target parent"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("preflight") && stderr.contains("not writable"),
        "expected preflight not-writable message, got: {stderr}"
    );
    assert!(
        !stage.join("usr/local/bin/ferraid").exists(),
        "preflight failure must not partially install the binary"
    );
}
