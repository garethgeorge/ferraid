//! VM conformance test for the clean-break Doc 2 `ferraid` CLI: drives the
//! REAL `ferraid` binary end to end with `std::process::Command` — `pool create`,
//! `pool list` / `status --all`, `up --foreground --run-dir`, `status` +
//! `--json` + exit codes (`0`/`2`/`3`), `scrub`, `disk fail`/`replace`/
//! `reattach`/`add`/`remove`, `down`, and `PoolLockGuard` double-start refusal.
//!
//! Root + ublk_drv required; run in the VM with:
//!
//! ```text
//! just conformance pool_cli
//! ```

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::{OpKind, OpUnit};
use ferraid_core::layout::DEFAULT_GRANULE_SIZE;
use ferraid_core::meta::MemberRole;
use ferraid_engine::control::ipc;
use ferraid_proto::rpc::{RpcRequest, RpcResponse};
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{
    RIG_REGION_SIZE, create_sized_file, data_backing_len, parity_backing_len,
};

const POOL: &str = "clipool";
/// Usable bytes per data disk (small keeps the two full parity syncs quick).
const DATA_USABLE: u64 = 64 << 20;

/// Run the `ferraid` binary with `args`, returning combined stdout+stderr;
/// panics on a non-zero exit (the message carries the output for diagnosis).
fn cli_ok(binary: &Path, args: &[&std::ffi::OsStr]) -> String {
    let out = Command::new(binary)
        .args(args)
        .env("RUST_LOG", "info")
        .output()
        .expect("run ferraid");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success(),
        "ferraid {:?} failed ({}):\n{text}",
        args,
        out.status
    );
    text
}

fn os(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}

/// Short `/tmp/fr-XXXXXX` runtime dir so `<run_dir>/pools/<64-hex>/pool.sock`
/// fits strictly under Linux's 108-byte `SUN_LEN` limit.
fn short_run_dir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .expect("short run_dir under /tmp")
}

/// Run the `ferraid` binary with `args`, returning `(exit_code, stdout, combined)`
/// for cases asserting exact exit codes (`0`, `1`, `2`, `3`).
fn cli_run(binary: &Path, args: &[&std::ffi::OsStr]) -> (Option<i32>, String, String) {
    let out = Command::new(binary)
        .args(args)
        .env("RUST_LOG", "info")
        .output()
        .expect("run ferraid");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let combined = format!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
    (out.status.code(), stdout, combined)
}

// ---- raw-marker data oracle ------------------------------------------------

const MARK_OFF: u64 = 8 * 1024 * 1024;
const MARK_LEN: usize = 128 * 1024;

fn marker(salt: u8) -> Vec<u8> {
    (0..MARK_LEN).map(|i| (i as u8) ^ salt ^ 0xA5).collect()
}

fn write_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for marker write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (issues FLUSH)")?;
    Ok(())
}

fn read_marker(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let status = Command::new("blockdev")
        .arg("--flushbufs")
        .arg(dev)
        .status()
        .context("run blockdev --flushbufs")?;
    anyhow::ensure!(
        status.success(),
        "blockdev --flushbufs failed on {}",
        dev.display()
    );
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read")?;
    Ok(buf)
}

fn parse_seqno(text: &str) -> u64 {
    text.split("config seqno ")
        .nth(1)
        .and_then(|rest| {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
        .unwrap_or_else(|| panic!("no 'config seqno' in:\n{text}"))
}

/// End-to-end pool CLI walk: `pool create` -> `pool list` -> `up --foreground`
/// -> `status` + `--json` -> `scrub` -> `down` -> offline `disk add` -> `up`
/// by scan -> `disk fail`/`replace`/`reattach` -> `down`.
#[test]
#[ignore]
fn pool_cli_end_to_end() {
    env_logger::try_init().ok();

    let dir = tempfile::Builder::new()
        .prefix("ferraid-cli-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir_guard = short_run_dir();
    let run_dir = _run_dir_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let d2 = dir.path().join("d2.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1, &d2] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();

    // 1. pool create --meta-mode tail-all --yes
    let out = cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(POOL),
            os("--meta-mode"),
            os("tail-all"),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(
        out.contains(&format!("pool '{POOL}' created")),
        "create output:\n{out}"
    );

    // 2. pool list --scan-dir <dir>: shows the stopped pool.
    let out = cli_ok(
        &binary,
        &[
            os("pool"),
            os("list"),
            os("--scan-dir"),
            dir.path().as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--plain"),
        ],
    );
    assert!(out.contains(POOL), "pool list:\n{out}");
    assert!(out.contains("stopped"), "no worker yet:\n{out}");

    // 3. up <pool> --foreground --run-dir <run_dir> --device ...
    let devices = [d0.clone(), d1.clone(), p0.clone()];
    {
        let daemon = DaemonChild::spawn(&binary, POOL, &devices, &run_dir, &host_dir, 2)
            .expect("spawn daemon #1");
        assert!(
            daemon.online_line.contains("clean=false"),
            "first start performs the initial parity sync: {}",
            daemon.online_line
        );
        let conv_sock = daemon
            .socket_path
            .clone()
            .expect("daemon printed its socket");
        wait_for_ping(&conv_sock, Duration::from_secs(30)).expect("daemon #1 answers ping");

        // 4. status <pool> --plain (TailAll carries LegacyMetadataFormat warning -> exit 2).
        let (code, status_out, _) = cli_run(
            &binary,
            &[
                os("status"),
                os(POOL),
                os("--plain"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(
            matches!(code, Some(0) | Some(2)),
            "status exit code {:?}:\n{status_out}",
            code
        );
        assert!(status_out.contains("healthy"), "status:\n{status_out}");
        assert!(status_out.contains("ARRAY IO"), "status:\n{status_out}");
        for member in ["d0", "d1", "p0"] {
            assert!(
                status_out
                    .lines()
                    .any(|l| l.trim_start().starts_with(member)
                        && (l.contains(" data ") || l.contains(" parity "))),
                "status missing member {member} in DISKS table:\n{status_out}"
            );
        }
        assert!(
            status_out.contains("(not mounted)"),
            "mount column:\n{status_out}"
        );

        // 4a. --json parses cleanly as StatusInfo.
        let (jcode, jout, _) = cli_run(
            &binary,
            &[
                os("status"),
                os(POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(jcode, code, "JSON and human exit codes must match");
        let parsed: ferraid_proto::rpc::StatusInfo =
            serde_json::from_str(jout.trim()).expect("status --json must parse as StatusInfo");
        assert_eq!(parsed.status.state, ArrayState::Healthy);
        assert_eq!(parsed.status.members.len(), 3);

        // 4b. scrub RPC + CLI wrapper (default wait + --no-wait).
        let expected_granules = pcover / DEFAULT_GRANULE_SIZE;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match ipc::request(&conv_sock, &RpcRequest::Scrub { verify_only: false })
                .expect("scrub rpc")
            {
                RpcResponse::Ok | RpcResponse::Accepted { .. } => break,
                RpcResponse::Error { message, .. } if message.contains("recovering") => {
                    assert!(Instant::now() < deadline, "array never finished recovering");
                    std::thread::sleep(Duration::from_millis(100));
                }
                other => panic!("unexpected scrub reply: {other:?}"),
            }
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        let last = loop {
            match ipc::request(&conv_sock, &RpcRequest::Status).expect("status rpc") {
                RpcResponse::Status(info) => {
                    if let Some(s) = info.status.op(OpKind::Scrub) {
                        assert_eq!(s.progress().unit, OpUnit::Granules);
                        assert_eq!(s.progress().total, expected_granules);
                    } else {
                        break info
                            .status
                            .last_scrub
                            .expect("scrub finished without a summary");
                    }
                }
                other => panic!("expected Status, got {other:?}"),
            }
            assert!(Instant::now() < deadline, "scrub did not finish in time");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert_eq!(last.report.progress.total, expected_granules);
        assert!(last.error.is_none());

        let out = cli_ok(
            &binary,
            &[
                os("scrub"),
                os(POOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(out.contains("scrub started"), "cli scrub:\n{out}");
        assert!(out.contains("scrub complete:"), "cli scrub:\n{out}");
        let out = cli_ok(
            &binary,
            &[
                os("scrub"),
                os(POOL),
                os("--no-wait"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(
            out.contains("scrub started") && !out.contains("scrub complete"),
            "cli scrub --no-wait:\n{out}"
        );
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            match ipc::request(&conv_sock, &RpcRequest::Status).expect("status rpc") {
                RpcResponse::Status(info) if info.status.op(OpKind::Scrub).is_none() => break,
                RpcResponse::Status(_) => {}
                other => panic!("expected Status, got {other:?}"),
            }
            assert!(Instant::now() < deadline, "no-wait scrub did not finish");
            std::thread::sleep(Duration::from_millis(50));
        }

        // Write durable marker through vdev0.
        write_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, &marker(0x4D))
            .expect("write marker through vdev0");

        // Offline `disk add` must be refused with exit 3 while worker is live.
        let (code, _, refused_text) = cli_run(
            &binary,
            &[
                os("disk"),
                os("add"),
                os(POOL),
                os("--data"),
                d2.as_os_str(),
                os("--device"),
                d0.as_os_str(),
                os("--device"),
                d1.as_os_str(),
                os("--device"),
                p0.as_os_str(),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        assert_eq!(
            code,
            Some(3),
            "disk add must exit 3 while pool is running:\n{refused_text}"
        );

        // 5. down <pool>
        let out = cli_ok(
            &binary,
            &[
                os("down"),
                os(POOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(out.contains("stopped"), "down:\n{out}");
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon #1 exits");
    }

    // 6. disk add <pool> --data d2 --yes (offline).
    let out = cli_ok(
        &binary,
        &[
            os("disk"),
            os("add"),
            os(POOL),
            os("--data"),
            d2.as_os_str(),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(out.contains("added data disk d2"), "disk add:\n{out}");
    assert!(out.contains("FULL parity resync"), "disk add:\n{out}");

    // 7. up again BY SCAN; verify resync, marker survival, and fail/replace/reattach.
    {
        let daemon = DaemonChild::spawn_scan(&binary, POOL, dir.path(), &run_dir, &host_dir, 3)
            .expect("spawn daemon #2");
        let socket = daemon.socket_path.clone().expect("daemon #2 socket");
        assert!(daemon.online_line.contains("clean=false"));
        assert!(parse_recovered_regions(&daemon.online_line) >= 1);
        assert_eq!(daemon.vdev_paths.len(), 3);
        wait_for_ping(&socket, Duration::from_secs(30)).expect("daemon #2 answers ping");

        wait_for_status(&socket, Duration::from_secs(30), |info| {
            let data_members = info
                .status
                .members
                .iter()
                .filter(|m| m.role == MemberRole::Data)
                .count();
            data_members == 3
                && info.status.state == ArrayState::Healthy
                && info.status.op(OpKind::Rebuild).is_none()
        })
        .expect("status settles with 3 data members");

        assert_eq!(
            read_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, MARK_LEN)
                .expect("read marker after resync"),
            marker(0x4D),
        );

        // (a) disk fail d1 by NAME.
        let out = cli_ok(
            &binary,
            &[
                os("disk"),
                os("fail"),
                os(POOL),
                os("d1"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        assert!(out.contains("disk d1 marked failed"), "fail d1:\n{out}");

        // (b) status on degraded pool exits 2 and reports d1 GUID in JSON; fail by GUID prefix.
        let (code, jout, _) = cli_run(
            &binary,
            &[
                os("status"),
                os(POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(code, Some(2), "degraded status must exit 2:\n{jout}");
        let st_info: ferraid_proto::rpc::StatusInfo =
            serde_json::from_str(jout.trim()).expect("parse status json");
        assert_eq!(st_info.status.state, ArrayState::Degraded);
        let d1_prefix = st_info
            .status
            .members
            .iter()
            .find(|m| m.name == "d1")
            .unwrap()
            .guid
            .to_hex()[..8]
            .to_string();
        let out = cli_ok(
            &binary,
            &[
                os("disk"),
                os("fail"),
                os(POOL),
                os(&d1_prefix),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        assert!(
            out.contains(&format!("disk {d1_prefix} marked failed")),
            "fail by guid prefix:\n{out}"
        );

        // (c) disk replace d1 onto fresh spare.
        let spare = dir.path().join("spare1.img");
        create_sized_file(&spare, data_backing_len(DATA_USABLE)).expect("spare backing file");
        let out = cli_ok(
            &binary,
            &[
                os("disk"),
                os("replace"),
                os(POOL),
                os("d1"),
                spare.as_os_str(),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        assert!(out.contains("rebuild complete:"), "replace summary:\n{out}");
        wait_for_status(&socket, Duration::from_secs(60), |info| {
            info.status.state == ArrayState::Healthy && info.status.op(OpKind::Rebuild).is_none()
        })
        .expect("array healthy after replace");

        // (d) fail d1 then disk reattach onto its own recorded device.
        cli_ok(
            &binary,
            &[
                os("disk"),
                os("fail"),
                os(POOL),
                os("d1"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        let out = cli_ok(
            &binary,
            &[
                os("disk"),
                os("reattach"),
                os(POOL),
                os("d1"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        assert!(
            out.contains("rebuild complete:"),
            "reattach summary:\n{out}"
        );
        wait_for_status(&socket, Duration::from_secs(60), |info| {
            info.status.state == ArrayState::Healthy && info.status.op(OpKind::Rebuild).is_none()
        })
        .expect("array healthy after reattach");

        assert_eq!(
            read_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, MARK_LEN)
                .expect("read marker after reattach"),
            marker(0x4D),
        );

        let out = cli_ok(
            &binary,
            &[
                os("down"),
                os(POOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(out.contains("stopped"), "down #2:\n{out}");
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon #2 exits");
    }
}

/// Exit codes as a monitoring contract (Doc 2 §7.2): default `parity-meta` pool
/// exits `0` while healthy and `2` once degraded (honored identically in human
/// and `--json` modes).
#[test]
#[ignore]
fn status_exit_codes() {
    env_logger::try_init().ok();
    const POOL3: &str = "codepool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-exitcode-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir_guard = short_run_dir();
    let run_dir = _run_dir_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1] {
        create_sized_file(p, 80 << 20).expect("data backing file");
    }
    create_sized_file(&p0, 128 << 20).expect("parity backing file");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();

    // Default `--meta-mode parity-meta` (zero LegacyMetadataFormat warnings).
    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(POOL3),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    let devices = [d0.clone(), d1.clone(), p0.clone()];
    let daemon =
        DaemonChild::spawn(&binary, POOL3, &devices, &run_dir, &host_dir, 2).expect("spawn daemon");
    let socket = daemon.socket_path.clone().expect("socket path");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("daemon answers ping");

    let run_status = |json: bool| {
        let mut args = vec![
            os("status"),
            os(POOL3),
            os("--plain"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ];
        if json {
            args.push(os("--json"));
        }
        cli_run(&binary, &args)
    };

    // Wait for healthy -> exit 0 (both human and --json).
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let (code, stdout, _) = run_status(false);
        if code == Some(0) {
            assert!(stdout.contains("healthy"), "exit 0 status:\n{stdout}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "status never reached exit 0 (healthy): last exit {:?}\n{stdout}",
            code
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    let (jcode, _, _) = run_status(true);
    assert_eq!(jcode, Some(0), "healthy --json status must exit 0");

    // Fail d1 -> degraded -> exit 2 (both human and --json).
    cli_ok(
        &binary,
        &[
            os("disk"),
            os("fail"),
            os(POOL3),
            os("d1"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    let (code, _, text) = run_status(false);
    assert_eq!(code, Some(2), "degraded human status must exit 2:\n{text}");
    assert!(text.contains("degraded"), "status:\n{text}");
    let (jcode2, _, jtext2) = run_status(true);
    assert_eq!(
        jcode2,
        Some(2),
        "degraded --json status must exit 2:\n{jtext2}"
    );

    cli_ok(
        &binary,
        &[
            os("down"),
            os(POOL3),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon exits");
}

/// A second `up --foreground` for a pool already served by a live worker must
/// fail with exit code `3` (`PoolLockGuard` flock contention), leaving worker #1
/// untouched.
#[test]
#[ignore]
fn double_start_refused() {
    env_logger::try_init().ok();
    const POOL2: &str = "dblpool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-dblstart-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir_guard = short_run_dir();
    let run_dir = _run_dir_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();

    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(POOL2),
            os("--meta-mode"),
            os("tail-all"),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );

    let devices = [d0.clone(), d1.clone(), p0.clone()];
    let daemon = DaemonChild::spawn(&binary, POOL2, &devices, &run_dir, &host_dir, 2)
        .expect("spawn daemon #1");
    let socket = daemon.socket_path.clone().expect("socket path");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("daemon #1 answers ping");

    // Second `up --foreground` on SAME run-dir must exit 3.
    let (code, _, text) = cli_run(
        &binary,
        &[
            os("up"),
            os(POOL2),
            os("--foreground"),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    assert_eq!(
        code,
        Some(3),
        "second start for a live pool must exit 3 (PoolLocked):\n{text}"
    );

    // Worker #1 untouched.
    assert!(socket.exists(), "live worker socket must survive");
    wait_for_ping(&socket, Duration::from_secs(5)).expect("daemon #1 still answers ping");

    let out = cli_ok(
        &binary,
        &[
            os("down"),
            os(POOL2),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    assert!(out.contains("stopped"), "down:\n{out}");
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon #1 exits");
}

/// Offline `disk remove` end-to-end: parity removal, refusal of ok data member,
/// and failed-data removal with marker survival.
#[test]
#[ignore]
fn remove_end_to_end() {
    env_logger::try_init().ok();
    const RPOOL: &str = "rmpool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-remove-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir_guard = short_run_dir();
    let run_dir = _run_dir_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    for p in [&d0, &d1] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    for p in [&p0, &p1] {
        create_sized_file(p, parity_backing_len(pcover, RIG_REGION_SIZE))
            .expect("parity backing file");
    }
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();
    let mark = marker(0x7C);

    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(RPOOL),
            os("--meta-mode"),
            os("tail-all"),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--parity"),
            p1.as_os_str(),
            os("--region-size"),
            os(&region),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );

    // Write marker on vdev0 then clean stop.
    {
        let devices = [d0.clone(), d1.clone(), p0.clone(), p1.clone()];
        let daemon = DaemonChild::spawn(&binary, RPOOL, &devices, &run_dir, &host_dir, 2)
            .expect("spawn daemon");
        let socket = daemon.socket_path.clone().expect("socket");
        wait_for_ping(&socket, Duration::from_secs(30)).expect("daemon answers ping");
        write_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, &mark)
            .expect("write marker through vdev0");
        cli_ok(
            &binary,
            &[
                os("down"),
                os(RPOOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon exits");
    }

    // Remove p1 (parity).
    let out = cli_ok(
        &binary,
        &[
            os("disk"),
            os("remove"),
            os(RPOOL),
            os("p1"),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--device"),
            p1.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(
        out.contains("removed parity member p1"),
        "remove p1:\n{out}"
    );
    assert!(out.contains("FULL parity resync"), "remove p1:\n{out}");
    let seqno1 = parse_seqno(&out);

    // Restart on 3 surviving members.
    {
        let devices = [d0.clone(), d1.clone(), p0.clone()];
        let daemon = DaemonChild::spawn(&binary, RPOOL, &devices, &run_dir, &host_dir, 2)
            .expect("spawn daemon after parity removal");
        let socket = daemon.socket_path.clone().expect("socket");
        assert!(daemon.online_line.contains("clean=false"));
        wait_for_ping(&socket, Duration::from_secs(30)).expect("ping");
        assert_eq!(
            read_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, MARK_LEN).expect("read marker"),
            mark,
        );
        cli_ok(
            &binary,
            &[
                os("down"),
                os(RPOOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon exits");
    }

    // Remove ok data member d0 must be refused.
    let (code, _, text) = cli_run(
        &binary,
        &[
            os("disk"),
            os("remove"),
            os(RPOOL),
            os("d0"),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert_ne!(code, Some(0), "removing ok data member must fail:\n{text}");
    assert!(
        text.contains("orphan"),
        "expected orphan explanation:\n{text}"
    );

    // Fail d1 online, stop, then remove failed d1 offline.
    {
        let devices = [d0.clone(), d1.clone(), p0.clone()];
        let daemon = DaemonChild::spawn(&binary, RPOOL, &devices, &run_dir, &host_dir, 2)
            .expect("spawn daemon to fail d1");
        let socket = daemon.socket_path.clone().expect("socket");
        wait_for_ping(&socket, Duration::from_secs(30)).expect("ping");
        cli_ok(
            &binary,
            &[
                os("disk"),
                os("fail"),
                os(RPOOL),
                os("d1"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
                os("--yes"),
            ],
        );
        cli_ok(
            &binary,
            &[
                os("down"),
                os(RPOOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon exits");
    }

    let out = cli_ok(
        &binary,
        &[
            os("disk"),
            os("remove"),
            os(RPOOL),
            os("d1"),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(out.contains("removed data member d1"), "remove d1:\n{out}");
    assert!(parse_seqno(&out) > seqno1);

    // Final restart on d0 + p0.
    {
        let devices = [d0.clone(), p0.clone()];
        let daemon = DaemonChild::spawn(&binary, RPOOL, &devices, &run_dir, &host_dir, 1)
            .expect("spawn daemon after data removal");
        let socket = daemon.socket_path.clone().expect("socket");
        assert!(daemon.online_line.contains("clean=false"));
        assert_eq!(daemon.vdev_paths.len(), 1);
        wait_for_ping(&socket, Duration::from_secs(30)).expect("ping");
        assert_eq!(
            read_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, MARK_LEN).expect("read marker"),
            mark,
        );
        cli_ok(
            &binary,
            &[
                os("down"),
                os(RPOOL),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon exits");
    }
}

/// Alternate `--run-dir` cannot bypass `flock` exclusivity: an offline `disk add`
/// pointing at a DIFFERENT `--run-dir` still hits member-device `flock` held by
/// the live worker and exits `3`.
#[test]
#[ignore]
fn add_alternate_run_dir_flock_guard() {
    env_logger::try_init().ok();
    const SPOOL: &str = "sockpool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-sockguard-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir1_guard = short_run_dir();
    let _run_dir2_guard = short_run_dir();
    let run_dir1 = _run_dir1_guard.path().to_path_buf();
    let run_dir2 = _run_dir2_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let d2 = dir.path().join("d2.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1, &d2] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();

    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(SPOOL),
            os("--meta-mode"),
            os("tail-all"),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
            os("--run-dir"),
            run_dir1.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );

    let devices = [d0.clone(), d1.clone(), p0.clone()];
    let daemon = DaemonChild::spawn(&binary, SPOOL, &devices, &run_dir1, &host_dir, 2)
        .expect("spawn daemon");
    let socket = daemon.socket_path.clone().expect("socket");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("daemon answers ping");

    // `disk add` using an ALTERNATE `--run-dir` must still be refused with exit 3
    // by kernel `flock` on the member devices!
    let (code, _, text) = cli_run(
        &binary,
        &[
            os("disk"),
            os("add"),
            os(SPOOL),
            os("--data"),
            d2.as_os_str(),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir2.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert_eq!(
        code,
        Some(3),
        "disk add via alternate --run-dir must exit 3 (flock contention):\n{text}"
    );

    let out = cli_ok(
        &binary,
        &[
            os("down"),
            os(SPOOL),
            os("--run-dir"),
            run_dir1.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    assert!(out.contains("stopped"), "down:\n{out}");
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon exits");
}

fn parse_recovered_regions(line: &str) -> u64 {
    line.split("regions=")
        .nth(1)
        .and_then(|rest| {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Child-daemon helper
// ---------------------------------------------------------------------------

struct DaemonChild {
    child: Child,
    online_line: String,
    vdev_paths: Vec<String>,
    run_dir: PathBuf,
    socket_path: Option<PathBuf>,
}

impl DaemonChild {
    fn spawn(
        binary: &Path,
        pool: &str,
        devices: &[PathBuf],
        run_dir: &Path,
        host_dir: &Path,
        num_vdevs: usize,
    ) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.arg("up")
            .arg(pool)
            .arg("--foreground")
            .arg("--run-dir")
            .arg(run_dir)
            .arg("--host-config-dir")
            .arg(host_dir);
        for d in devices {
            cmd.arg("--device").arg(d);
        }
        Self::spawn_cmd(cmd, run_dir.to_path_buf(), num_vdevs)
    }

    fn spawn_scan(
        binary: &Path,
        pool: &str,
        scan_dir: &Path,
        run_dir: &Path,
        host_dir: &Path,
        num_vdevs: usize,
    ) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.arg("up")
            .arg(pool)
            .arg("--foreground")
            .arg("--scan-dir")
            .arg(scan_dir)
            .arg("--run-dir")
            .arg(run_dir)
            .arg("--host-config-dir")
            .arg(host_dir);
        Self::spawn_cmd(cmd, run_dir.to_path_buf(), num_vdevs)
    }

    fn spawn_cmd(mut cmd: Command, run_dir: PathBuf, num_vdevs: usize) -> Result<Self> {
        let mut child = cmd
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraid up --foreground")?;

        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    log::info!("[daemon stderr] {line}");
                }
            });
        }

        let stdout = child.stdout.take().context("child stdout missing")?;
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                log::info!("[daemon stdout] {line}");
                let _ = tx.send(line);
            }
        });

        let mut online_line = String::new();
        let mut vdev_paths = Vec::with_capacity(num_vdevs);
        let mut socket_path: Option<PathBuf> = None;
        let deadline = Instant::now() + Duration::from_secs(120);
        while vdev_paths.len() < num_vdevs || socket_path.is_none() || online_line.is_empty() {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .context("timed out waiting for the daemon to report vdevs + socket")?;
            match rx.recv_timeout(remaining) {
                Ok(line) => {
                    if line.contains("' online") {
                        online_line = line;
                    } else if let Some(p) = line.strip_prefix("control socket: ") {
                        socket_path = Some(PathBuf::from(p.trim()));
                    } else if let Some(idx) = line.find("/dev/ublkb") {
                        let rest = &line[idx..];
                        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                        vdev_paths.push(rest[..end].to_string());
                    }
                }
                Err(_) => anyhow::bail!(
                    "daemon did not report {num_vdevs} vdevs + socket in time (got {})",
                    vdev_paths.len()
                ),
            }
        }
        Ok(Self {
            child,
            online_line,
            vdev_paths,
            run_dir,
            socket_path,
        })
    }

    fn wait_exit(mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if self.child.try_wait().context("try_wait daemon")?.is_some() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                anyhow::bail!("daemon did not exit after stop");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Ok(entries) = ferraid_engine::storage::pool_lock::scan_runtime_pools(&self.run_dir) {
            for (dir, _) in entries {
                let upath = dir.join(ferraid_engine::storage::pool_lock::UBLK_JSON_FILENAME);
                if let Ok(Some(table)) = ferraid_engine::storage::pool_lock::read_ublk_table(&upath)
                {
                    let _ =
                        ferraid_engine::datapath::ublk::array_target::force_delete_quiesced_vdevs(
                            &table,
                        );
                    let _ = ferraid_engine::storage::pool_lock::remove_ublk_table(&upath);
                }
            }
        }
        if let Some(p) = &self.socket_path {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Locate the built `ferraid` binary, or build it into an isolated target dir.
fn ferraid_binary() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("current_exe")?;
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraid"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::env::temp_dir().join("ferraid_test_ferraid_target");
    log::info!(
        "ferraid binary not prebuilt; building into {}",
        out.display()
    );
    let status = Command::new(&cargo)
        .args(["build", "-p", "ferraid-cli", "--bin", "ferraid"])
        .env("CARGO_TARGET_DIR", &out)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .context("run cargo build -p ferraid-cli --bin ferraid")?;
    anyhow::ensure!(
        status.success(),
        "cargo build -p ferraid-cli --bin ferraid failed"
    );
    let bin = out.join("debug").join("ferraid");
    anyhow::ensure!(
        bin.exists(),
        "ferraid missing after build: {}",
        bin.display()
    );
    Ok(bin)
}

fn wait_for_status(
    sock: &Path,
    timeout: Duration,
    pred: impl Fn(&ferraid_proto::rpc::StatusInfo) -> bool,
) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Status)? {
            RpcResponse::Status(info) if pred(&info) => return Ok(()),
            RpcResponse::Status(_) => {}
            RpcResponse::Error { message, .. } => anyhow::bail!("status error: {message}"),
            other => anyhow::bail!("unexpected status reply: {other:?}"),
        }
        anyhow::ensure!(Instant::now() < deadline, "status predicate never held");
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn wait_for_ping(sock: &Path, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => return Ok(()),
            Ok(other) => anyhow::bail!("unexpected ping reply: {other:?}"),
            Err(_) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(e).context("daemon never answered ping"),
        }
    }
}
