//! VM conformance test for the `ferraid` CLI: drives the REAL `ferraid`
//! binary end to end with `std::process::Command` — `pool create` (`--mode gpt`,
//! `--intent-log-dir`, `--no-intent-bitmap`), `pool list` / `status --all`,
//! `up --foreground --run-dir`, `internal udev-link`, `status` + `--json` +
//! `--plain` / `--color never` + exit codes (`0`/`2`/`3`), `scrub` /
//! `--verify-only` / `pause` / `resume` / `cancel` `--json`, `disk fail`/
//! `replace`/`reattach`/`add`/`remove`, `down --json`, unprivileged
//! `--scan-disks` privilege checks, and `PoolLockGuard` double-start refusal.
//!
//! Root + ublk_drv required; run in the VM with:
//!
//! ```text
//! just conformance pool_cli
//! ```

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::control::ipc;
use ferraid_core::array::{OpKind, OpUnit};
use ferraid_core::layout::DEFAULT_GRANULE_SIZE;
use ferraid_core::meta::MemberRole;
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

    // 1. pool create --mode gpt --yes
    let out = cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(POOL),
            os("--mode"),
            os("gpt"),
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

    // 2. pool list --scan-dir <dir>: shows the stopped pool (plain + --json).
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
    assert!(
        !out.contains('\x1b'),
        "--plain emitted ANSI escapes:\n{out}"
    );

    let (lcode, ljout, lcomb) = cli_run(
        &binary,
        &[
            os("pool"),
            os("list"),
            os("--json"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    assert_eq!(lcode, Some(0), "stopped pool list --json failed:\n{lcomb}");
    let list_items: serde_json::Value =
        serde_json::from_str(ljout.trim()).expect("pool list --json must parse");
    let list_arr = list_items
        .as_array()
        .expect("pool list --json must be an array");
    let stopped_entry = list_arr
        .iter()
        .find(|item| item["name"] == POOL)
        .unwrap_or_else(|| panic!("pool '{POOL}' missing from pool list --json:\n{ljout}"));
    assert_eq!(stopped_entry["status"], "stopped");
    assert_eq!(stopped_entry["metadata_mode"], "gpt");
    assert_eq!(stopped_entry["exit_code"], 0);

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

        // 3a. Verify `ferraid internal udev-link ublkb<id>` resolves pool + member
        //     immediately once online (validating pre-start `ublk.json` ordering).
        for (idx, vdev_path) in daemon.vdev_paths.iter().enumerate() {
            let devname = vdev_path.strip_prefix("/dev/").unwrap_or(vdev_path);
            let udev_out = cli_ok(
                &binary,
                &[
                    os("--run-dir"),
                    run_dir.as_os_str(),
                    os("internal"),
                    os("udev-link"),
                    os(devname),
                ],
            );
            assert!(
                udev_out.contains(&format!("ID_FERRAID_POOL={POOL}")),
                "udev-link missing ID_FERRAID_POOL for {devname}:\n{udev_out}"
            );
            assert!(
                udev_out.contains(&format!("ID_FERRAID_MEMBER=d{idx}")),
                "udev-link missing ID_FERRAID_MEMBER=d{idx} for {devname}:\n{udev_out}"
            );
        }

        // 3b. `pool list --json` while online reports status=online and live StatusInfo.
        let (ol_code, ol_jout, ol_comb) = cli_run(
            &binary,
            &[
                os("pool"),
                os("list"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert!(
            matches!(ol_code, Some(0) | Some(2)),
            "online pool list --json exit {:?}:\n{ol_comb}",
            ol_code
        );
        let ol_items: serde_json::Value =
            serde_json::from_str(ol_jout.trim()).expect("online pool list --json must parse");
        let ol_entry = ol_items
            .as_array()
            .expect("pool list --json array")
            .iter()
            .find(|item| item["name"] == POOL)
            .expect("online pool present in pool list --json");
        assert_eq!(ol_entry["status"], "online");
        assert!(
            ol_entry["live"].is_object(),
            "expected live StatusInfo:\n{ol_jout}"
        );

        // 4. status <pool> --plain.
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
                            .last_job(OpKind::Scrub)
                            .cloned()
                            .expect("scrub finished without a summary");
                    }
                }
                other => panic!("expected Status, got {other:?}"),
            }
            assert!(Instant::now() < deadline, "scrub did not finish in time");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert_eq!(
            last.scrub_report().unwrap().progress.total,
            expected_granules
        );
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
        let (nw_code, nw_jout, nw_comb) = cli_run(
            &binary,
            &[
                os("scrub"),
                os(POOL),
                os("--no-wait"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(nw_code, Some(0), "scrub --no-wait --json:\n{nw_comb}");
        let nw_val: serde_json::Value =
            serde_json::from_str(nw_jout.trim()).expect("parse scrub --no-wait --json");
        assert_eq!(nw_val["status"], "accepted");
        assert_eq!(nw_val["pool"], POOL);
        assert_eq!(nw_val["job"], "scrub");
        assert_eq!(nw_val["waited"], false);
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

        // Read-only `scrub --verify-only --json` parses uniformly with 0 mismatches.
        let (vcode, vjout, vcomb) = cli_run(
            &binary,
            &[
                os("scrub"),
                os(POOL),
                os("--verify-only"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(vcode, Some(0), "scrub --verify-only --json:\n{vcomb}");
        let vval: serde_json::Value =
            serde_json::from_str(vjout.trim()).expect("parse scrub --verify-only --json");
        assert_eq!(vval["status"], "ok");
        assert_eq!(vval["pool"], POOL);
        assert_eq!(vval["job"], "verify");
        assert_eq!(vval["waited"], true);
        assert_eq!(vval["mismatched_granules"], 0);
        assert_eq!(vval["exit_code"], 0);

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

        // 5. down <pool> --json
        let (dcode, djout, dcomb) = cli_run(
            &binary,
            &[
                os("down"),
                os(POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(dcode, Some(0), "down --json:\n{dcomb}");
        let dval: serde_json::Value =
            serde_json::from_str(djout.trim()).expect("parse down --json");
        assert_eq!(dval["status"], "ok");
        assert_eq!(dval["pool"], POOL);
        assert_eq!(dval["exit_code"], 0);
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

/// Exit codes as a monitoring contract: symmetric `--mode gpt` pool exits `0`
/// while healthy and `2` once degraded — both while live and after `down`
/// (stopped degraded pool) — honored identically across `status <pool>`,
/// `pool list`, human `--plain` / `--color never` (zero `\x1b` ANSI escapes),
/// and `--json`.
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

    // Default `--mode gpt` (clean symmetric GPT).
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

    let run_status = |extra: &[&str]| {
        let mut args = vec![
            os("status"),
            os(POOL3),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ];
        for flag in extra {
            args.push(os(flag));
        }
        cli_run(&binary, &args)
    };
    let run_pool_list = |extra: &[&str]| {
        let mut args = vec![
            os("pool"),
            os("list"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ];
        for flag in extra {
            args.push(os(flag));
        }
        cli_run(&binary, &args)
    };

    // Wait for healthy -> exit 0 (human --plain, --color never, and --json).
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let (code, stdout, _) = run_status(&["--plain"]);
        if code == Some(0) {
            assert!(stdout.contains("healthy"), "exit 0 status:\n{stdout}");
            assert!(
                !stdout.contains('\x1b'),
                "--plain healthy status emitted ANSI escapes:\n{stdout}"
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "status never reached exit 0 (healthy): last exit {:?}\n{stdout}",
            code
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    let (ccode, cstdout, _) = run_status(&["--color", "never"]);
    assert_eq!(ccode, Some(0), "healthy --color never status must exit 0");
    assert!(
        !cstdout.contains('\x1b'),
        "--color never healthy status emitted ANSI escapes:\n{cstdout}"
    );
    let (jcode, _, _) = run_status(&["--json"]);
    assert_eq!(jcode, Some(0), "healthy --json status must exit 0");

    // Fail d1 -> degraded -> exit 2 (live human --plain, --color never, and --json).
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
    let (code, stdout, text) = run_status(&["--plain"]);
    assert_eq!(code, Some(2), "degraded human status must exit 2:\n{text}");
    assert!(text.contains("degraded"), "status:\n{text}");
    assert!(
        !stdout.contains('\x1b'),
        "--plain degraded status emitted ANSI escapes:\n{stdout}"
    );
    let (ccode2, cstdout2, ctext2) = run_status(&["--color", "never"]);
    assert_eq!(
        ccode2,
        Some(2),
        "degraded --color never status must exit 2:\n{ctext2}"
    );
    assert!(
        !cstdout2.contains('\x1b'),
        "--color never degraded status emitted ANSI escapes:\n{cstdout2}"
    );
    let (jcode2, _, jtext2) = run_status(&["--json"]);
    assert_eq!(
        jcode2,
        Some(2),
        "degraded --json status must exit 2:\n{jtext2}"
    );

    // Stop the degraded pool cleanly via `down --json`.
    let (down_code, down_jout, down_comb) = cli_run(
        &binary,
        &[
            os("down"),
            os(POOL3),
            os("--json"),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
        ],
    );
    assert_eq!(down_code, Some(0), "down --json failed:\n{down_comb}");
    let down_val: serde_json::Value =
        serde_json::from_str(down_jout.trim()).expect("parse down --json");
    assert_eq!(down_val["status"], "ok");
    assert_eq!(down_val["pool"], POOL3);
    assert_eq!(down_val["exit_code"], 0);
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon exits");

    // Stopped degraded pool MUST still exit 2 on BOTH `pool list` and `status <pool>`,
    // across `--plain`, `--color never` (zero ANSI escapes), and `--json`!
    let (spl_code, spl_out, spl_comb) = run_pool_list(&["--plain"]);
    assert_eq!(
        spl_code,
        Some(2),
        "stopped degraded `pool list --plain` must exit 2:\n{spl_comb}"
    );
    assert!(
        spl_out.contains(POOL3) && spl_out.contains("stopped") && spl_out.contains("degraded"),
        "stopped degraded pool list:\n{spl_out}"
    );
    assert!(
        !spl_out.contains('\x1b'),
        "--plain stopped `pool list` emitted ANSI escapes:\n{spl_out}"
    );

    let (splc_code, splc_out, splc_comb) = run_pool_list(&["--color", "never"]);
    assert_eq!(
        splc_code,
        Some(2),
        "stopped degraded `pool list --color never` must exit 2:\n{splc_comb}"
    );
    assert!(
        !splc_out.contains('\x1b'),
        "--color never stopped `pool list` emitted ANSI escapes:\n{splc_out}"
    );

    let (splj_code, splj_out, splj_comb) = run_pool_list(&["--json"]);
    assert_eq!(
        splj_code,
        Some(2),
        "stopped degraded `pool list --json` must exit 2:\n{splj_comb}"
    );
    let spl_items: serde_json::Value =
        serde_json::from_str(splj_out.trim()).expect("parse stopped pool list --json");
    let spl_entry = spl_items
        .as_array()
        .expect("pool list --json must be an array")
        .iter()
        .find(|item| item["name"] == POOL3)
        .unwrap_or_else(|| panic!("pool '{POOL3}' missing from stopped pool list:\n{splj_out}"));
    assert_eq!(spl_entry["status"], "stopped");
    assert_eq!(spl_entry["exit_code"], 2);

    let (sst_code, sst_out, sst_comb) = run_status(&["--plain"]);
    assert_eq!(
        sst_code,
        Some(2),
        "stopped degraded `status --plain` must exit 2:\n{sst_comb}"
    );
    assert!(
        sst_out.contains(POOL3) && sst_out.contains("stopped"),
        "stopped degraded status:\n{sst_out}"
    );
    assert!(
        !sst_out.contains('\x1b'),
        "--plain stopped `status` emitted ANSI escapes:\n{sst_out}"
    );

    let (sstc_code, sstc_out, sstc_comb) = run_status(&["--color", "never"]);
    assert_eq!(
        sstc_code,
        Some(2),
        "stopped degraded `status --color never` must exit 2:\n{sstc_comb}"
    );
    assert!(
        !sstc_out.contains('\x1b'),
        "--color never stopped `status` emitted ANSI escapes:\n{sstc_out}"
    );

    let (sstj_code, sstj_out, sstj_comb) = run_status(&["--json"]);
    assert_eq!(
        sstj_code,
        Some(2),
        "stopped degraded `status --json` must exit 2:\n{sstj_comb}"
    );
    let sst_val: serde_json::Value =
        serde_json::from_str(sstj_out.trim()).expect("parse stopped status --json");
    assert_eq!(sst_val["name"], POOL3);
    assert_eq!(sst_val["status"], "stopped");
    assert_eq!(sst_val["exit_code"], 2);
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
            os("--mode"),
            os("gpt"),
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
            os("--mode"),
            os("gpt"),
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
            os("--mode"),
            os("gpt"),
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

/// Unprivileged (`nobody` uid=65534, gid=65534) `ferraid pool list --scan-disks`
/// fails cleanly with `--scan-disks requires root privileges`, while
/// unprivileged `ferraid pool list` (without `--scan-disks`) succeeds in both
/// `--plain` and `--json`.
#[test]
#[ignore]
fn unprivileged_pool_list_and_scan_disks_guard() {
    env_logger::try_init().ok();

    const NOBODY_UID: u32 = 65_534;
    const NOBODY_GID: u32 = 65_534;

    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let unpriv_tmp = tempfile::Builder::new()
        .prefix("fr-unpriv-")
        .tempdir_in("/tmp")
        .expect("create /tmp unpriv tempdir");
    std::fs::set_permissions(unpriv_tmp.path(), std::fs::Permissions::from_mode(0o755))
        .expect("chmod 0755 unpriv_tmp");

    let run_dir = unpriv_tmp.path().join("run");
    let host_dir = unpriv_tmp.path().join("var");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::set_permissions(&host_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Ensure the binary itself is executable by `nobody` (in VM runs
    // `FERRAID_BIN=/run/ferraid-bin/ferraid` is already 0755; copy locally
    // otherwise so a 0700 workspace parent dir never causes EACCES on exec).
    let exec_bin = if binary.starts_with("/run/") || binary.starts_with("/usr/") {
        binary
    } else {
        let local_copy = unpriv_tmp.path().join("ferraid");
        std::fs::copy(&binary, &local_copy).expect("copy ferraid for nobody exec");
        std::fs::set_permissions(&local_copy, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 0755 copied ferraid");
        local_copy
    };

    let run_as_nobody = |args: &[&std::ffi::OsStr]| -> (Option<i32>, String, String) {
        let mut cmd = Command::new(&exec_bin);
        cmd.args(args).env("RUST_LOG", "info");
        // Safety: `pre_exec` invokes only async-signal-safe syscalls before `execve`.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setgroups(0, std::ptr::null()) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::setgid(NOBODY_GID) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::setuid(NOBODY_UID) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let out = cmd.output().expect("spawn unprivileged ferraid");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let combined = format!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
        (out.status.code(), stdout, combined)
    };

    // 1. `--scan-disks` as unprivileged `nobody` fails cleanly with root-required message.
    let (scan_code, _, scan_comb) = run_as_nobody(&[
        os("pool"),
        os("list"),
        os("--scan-disks"),
        os("--run-dir"),
        run_dir.as_os_str(),
        os("--host-config-dir"),
        host_dir.as_os_str(),
    ]);
    assert_eq!(
        scan_code,
        Some(1),
        "unprivileged `pool list --scan-disks` must exit 1:\n{scan_comb}"
    );
    assert!(
        scan_comb.contains("--scan-disks requires root privileges"),
        "expected root-privileges error message, got:\n{scan_comb}"
    );

    // 2. Plain `pool list` (without `--scan-disks`) as unprivileged `nobody` succeeds!
    let (plain_code, plain_out, plain_comb) = run_as_nobody(&[
        os("pool"),
        os("list"),
        os("--plain"),
        os("--run-dir"),
        run_dir.as_os_str(),
        os("--host-config-dir"),
        host_dir.as_os_str(),
    ]);
    assert_eq!(
        plain_code,
        Some(0),
        "unprivileged `pool list --plain` must exit 0:\n{plain_comb}"
    );
    assert!(
        !plain_out.contains('\x1b'),
        "--plain emitted ANSI escapes:\n{plain_out}"
    );

    let (json_code, json_out, json_comb) = run_as_nobody(&[
        os("pool"),
        os("list"),
        os("--json"),
        os("--run-dir"),
        run_dir.as_os_str(),
        os("--host-config-dir"),
        host_dir.as_os_str(),
    ]);
    assert_eq!(
        json_code,
        Some(0),
        "unprivileged `pool list --json` must exit 0:\n{json_comb}"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(json_out.trim()).expect("unprivileged pool list --json must parse");
    assert!(
        parsed.is_array(),
        "expected JSON array from pool list --json:\n{json_out}"
    );
}

/// `--mode gpt --intent-log-dir <DIR>` creates `intent_p0.img` inside `<DIR>`,
/// boots, exercises uniform `--json` job control (`scrub --no-wait --json`,
/// `pause`/`resume`/`cancel --json`, `scrub --verify-only --json`, `down --json`),
/// and scrubs cleanly; `--no-intent-bitmap` skips `intent_p0.img` creation and
/// uses `clean_state.json`.
#[test]
#[ignore]
fn gpt_intent_log_dir_no_intent_bitmap_and_job_control_json() {
    env_logger::try_init().ok();
    const INT_POOL: &str = "intpool";
    const NB_POOL: &str = "nbpool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-intentdir-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let _run_dir_guard = short_run_dir();
    let run_dir = _run_dir_guard.path().to_path_buf();
    let host_dir = dir.path().join("var");
    let intent_dir = dir.path().join("intent_ext");
    let intent_dir_nb = dir.path().join("intent_nobitmap");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::create_dir_all(&intent_dir).unwrap();
    std::fs::create_dir_all(&intent_dir_nb).unwrap();

    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let region = RIG_REGION_SIZE.to_string();

    // ---- Part 1: `--mode gpt --intent-log-dir <DIR>` + job control `--json` ----
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");

    // Use 4 KiB granules (16,384 granules over 64 MiB) so a live scrub runs long
    // enough for `pause` / `resume` / `cancel --json` to catch it deterministically.
    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(INT_POOL),
            os("--mode"),
            os("gpt"),
            os("--intent-log-dir"),
            intent_dir.as_os_str(),
            os("--granule-size"),
            os("4096"),
            os("--region-size"),
            os(&region),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(
        intent_dir.join("intent_p0.img").is_file(),
        "`--mode gpt --intent-log-dir` must create intent_p0.img inside intent_dir"
    );

    {
        let devices = [d0.clone(), d1.clone(), p0.clone()];
        let daemon = DaemonChild::spawn(&binary, INT_POOL, &devices, &run_dir, &host_dir, 2)
            .expect("spawn intpool daemon");
        let sock = daemon.socket_path.clone().expect("intpool socket");
        wait_for_ping(&sock, Duration::from_secs(30)).expect("intpool answers ping");

        // Verify `udev-link` immediately resolves both vdevs from pre-start `ublk.json`.
        for (idx, vdev_path) in daemon.vdev_paths.iter().enumerate() {
            let devname = vdev_path.strip_prefix("/dev/").unwrap_or(vdev_path);
            let udev_out = cli_ok(
                &binary,
                &[
                    os("--run-dir"),
                    run_dir.as_os_str(),
                    os("internal"),
                    os("udev-link"),
                    os(devname),
                ],
            );
            assert!(
                udev_out.contains(&format!("ID_FERRAID_POOL={INT_POOL}"))
                    && udev_out.contains(&format!("ID_FERRAID_MEMBER=d{idx}")),
                "unexpected udev-link output for {devname}:\n{udev_out}"
            );
        }

        // Wait for initial parity sync to settle before starting scrub job control checks.
        wait_for_status(&sock, Duration::from_secs(60), |info| {
            info.status.state == ArrayState::Healthy && info.status.op(OpKind::Recovery).is_none()
        })
        .expect("intpool settles healthy");

        // Start scrub `--no-wait --json`, then exercise `pause`, `resume`, `cancel` `--json`.
        let start_and_pause_scrub = || -> serde_json::Value {
            for _ in 0..5 {
                let (sc, sj, scomb) = cli_run(
                    &binary,
                    &[
                        os("scrub"),
                        os(INT_POOL),
                        os("--no-wait"),
                        os("--json"),
                        os("--run-dir"),
                        run_dir.as_os_str(),
                        os("--host-config-dir"),
                        host_dir.as_os_str(),
                    ],
                );
                assert_eq!(sc, Some(0), "scrub --no-wait --json failed:\n{scomb}");
                let sv: serde_json::Value =
                    serde_json::from_str(sj.trim()).expect("parse scrub --no-wait --json");
                assert_eq!(sv["status"], "accepted");
                assert_eq!(sv["pool"], INT_POOL);
                assert_eq!(sv["job"], "scrub");
                assert_eq!(sv["waited"], false);

                let (pc, pj, pcomb) = cli_run(
                    &binary,
                    &[
                        os("pause"),
                        os(INT_POOL),
                        os("scrub"),
                        os("--json"),
                        os("--run-dir"),
                        run_dir.as_os_str(),
                        os("--host-config-dir"),
                        host_dir.as_os_str(),
                    ],
                );
                if pc == Some(0) {
                    return serde_json::from_str(pj.trim()).expect("parse pause --json");
                }
                assert!(
                    pcomb.contains("no scrub job is currently running"),
                    "unexpected pause failure:\n{pcomb}"
                );
            }
            panic!("scrub finished before pause could catch it in 5 attempts");
        };

        let pause_val = start_and_pause_scrub();
        assert_eq!(pause_val["status"], "ok");
        assert_eq!(pause_val["pool"], INT_POOL);
        assert_eq!(pause_val["job"], "scrub");
        assert_eq!(pause_val["action"], "pause");

        // While paused, `resume --json` is guaranteed to succeed.
        let (rc, rj, rcomb) = cli_run(
            &binary,
            &[
                os("resume"),
                os(INT_POOL),
                os("scrub"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(rc, Some(0), "resume --json failed:\n{rcomb}");
        let resume_val: serde_json::Value =
            serde_json::from_str(rj.trim()).expect("parse resume --json");
        assert_eq!(resume_val["status"], "ok");
        assert_eq!(resume_val["pool"], INT_POOL);
        assert_eq!(resume_val["job"], "scrub");
        assert_eq!(resume_val["action"], "resume");

        // Immediately cancel; if the resumed scrub raced to completion first, pause a fresh
        // scrub and cancel while paused so `cancel --json` is always verified.
        let cancel_val: serde_json::Value = {
            let (cc, cj, ccomb) = cli_run(
                &binary,
                &[
                    os("cancel"),
                    os(INT_POOL),
                    os("scrub"),
                    os("--json"),
                    os("--run-dir"),
                    run_dir.as_os_str(),
                    os("--host-config-dir"),
                    host_dir.as_os_str(),
                ],
            );
            if cc == Some(0) {
                serde_json::from_str(cj.trim()).expect("parse cancel --json")
            } else {
                assert!(
                    ccomb.contains("no scrub job is currently running"),
                    "unexpected cancel failure:\n{ccomb}"
                );
                let _ = start_and_pause_scrub();
                let (cc2, cj2, ccomb2) = cli_run(
                    &binary,
                    &[
                        os("cancel"),
                        os(INT_POOL),
                        os("scrub"),
                        os("--json"),
                        os("--run-dir"),
                        run_dir.as_os_str(),
                        os("--host-config-dir"),
                        host_dir.as_os_str(),
                    ],
                );
                assert_eq!(cc2, Some(0), "cancel paused scrub --json failed:\n{ccomb2}");
                serde_json::from_str(cj2.trim()).expect("parse cancel --json")
            }
        };
        assert_eq!(cancel_val["status"], "ok");
        assert_eq!(cancel_val["pool"], INT_POOL);
        assert_eq!(cancel_val["job"], "scrub");
        assert_eq!(cancel_val["action"], "cancel");

        wait_for_status(&sock, Duration::from_secs(60), |info| {
            info.status.op(OpKind::Scrub).is_none()
        })
        .expect("cancelled scrub exits");

        // Run a full clean scrub + read-only verify (`--json`) over the external intent log pool.
        let (fc, fj, fcomb) = cli_run(
            &binary,
            &[
                os("scrub"),
                os(INT_POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(fc, Some(0), "full scrub --json failed:\n{fcomb}");
        let fval: serde_json::Value =
            serde_json::from_str(fj.trim()).expect("parse full scrub --json");
        assert_eq!(fval["status"], "ok");
        assert_eq!(fval["job"], "scrub");
        assert_eq!(fval["repaired_parity"], 0);
        assert_eq!(fval["aborted"], false);

        let (vc, vj, vcomb) = cli_run(
            &binary,
            &[
                os("scrub"),
                os(INT_POOL),
                os("--verify-only"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(vc, Some(0), "scrub --verify-only --json failed:\n{vcomb}");
        let vval: serde_json::Value =
            serde_json::from_str(vj.trim()).expect("parse scrub --verify-only --json");
        assert_eq!(vval["status"], "ok");
        assert_eq!(vval["job"], "verify");
        assert_eq!(vval["mismatched_granules"], 0);
        assert_eq!(vval["exit_code"], 0);

        let (dc, dj, dcomb) = cli_run(
            &binary,
            &[
                os("down"),
                os(INT_POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(dc, Some(0), "down --json failed:\n{dcomb}");
        let dval: serde_json::Value = serde_json::from_str(dj.trim()).expect("parse down --json");
        assert_eq!(dval["status"], "ok");
        assert_eq!(dval["pool"], INT_POOL);
        assert_eq!(dval["exit_code"], 0);
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("intpool daemon exits");
    }

    // ---- Part 2: `--mode gpt --intent-log-dir <DIR> --no-intent-bitmap` ----
    let d0_nb = dir.path().join("d0_nb.img");
    let p0_nb = dir.path().join("p0_nb.img");
    create_sized_file(&d0_nb, data_backing_len(DATA_USABLE)).expect("nb data backing");
    create_sized_file(&p0_nb, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("nb parity backing");

    cli_ok(
        &binary,
        &[
            os("pool"),
            os("create"),
            os(NB_POOL),
            os("--mode"),
            os("gpt"),
            os("--intent-log-dir"),
            intent_dir_nb.as_os_str(),
            os("--no-intent-bitmap"),
            os("--region-size"),
            os(&region),
            os("--data"),
            d0_nb.as_os_str(),
            os("--parity"),
            p0_nb.as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("--yes"),
        ],
    );
    assert!(
        !intent_dir_nb.join("intent_p0.img").exists(),
        "`--no-intent-bitmap` must skip intent_p0.img creation"
    );

    {
        let devices = [d0_nb.clone(), p0_nb.clone()];
        let daemon = DaemonChild::spawn_with_args(
            &binary,
            NB_POOL,
            &devices,
            &run_dir,
            &host_dir,
            &["--no-intent-bitmap"],
            1,
        )
        .expect("spawn nbpool daemon");
        let sock = daemon.socket_path.clone().expect("nbpool socket");
        wait_for_ping(&sock, Duration::from_secs(30)).expect("nbpool answers ping");
        assert!(
            !intent_dir_nb.join("intent_p0.img").exists(),
            "`--no-intent-bitmap` boot must not create intent_p0.img"
        );
        assert!(
            intent_dir_nb
                .join(ferraid_datapath::disk::host_config::CLEAN_STATE_FILENAME)
                .is_file(),
            "`--no-intent-bitmap` boot must track state in clean_state.json"
        );

        let (vc, vj, vcomb) = cli_run(
            &binary,
            &[
                os("scrub"),
                os(NB_POOL),
                os("--verify-only"),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(vc, Some(0), "nbpool verify-only --json:\n{vcomb}");
        let vval: serde_json::Value = serde_json::from_str(vj.trim()).expect("parse verify json");
        assert_eq!(vval["mismatched_granules"], 0);

        let (dc, dj, dcomb) = cli_run(
            &binary,
            &[
                os("down"),
                os(NB_POOL),
                os("--json"),
                os("--run-dir"),
                run_dir.as_os_str(),
                os("--host-config-dir"),
                host_dir.as_os_str(),
            ],
        );
        assert_eq!(dc, Some(0), "nbpool down --json:\n{dcomb}");
        let dval: serde_json::Value = serde_json::from_str(dj.trim()).expect("parse down json");
        assert_eq!(dval["status"], "ok");
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("nbpool daemon exits");
    }

    assert!(
        !intent_dir_nb.join("intent_p0.img").exists(),
        "`--no-intent-bitmap` must still have no intent_p0.img after clean shutdown"
    );
    let clean_st = ferraid_datapath::disk::host_config::read_clean_state(&intent_dir_nb)
        .expect("read clean_state.json")
        .expect("clean_state.json present");
    assert!(
        clean_st.clean,
        "clean shutdown must mark clean_state.json clean=true"
    );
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
        Self::spawn_with_args(binary, pool, devices, run_dir, host_dir, &[], num_vdevs)
    }

    fn spawn_with_args(
        binary: &Path,
        pool: &str,
        devices: &[PathBuf],
        run_dir: &Path,
        host_dir: &Path,
        extra_args: &[&str],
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
        for extra in extra_args {
            cmd.arg(extra);
        }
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
        if let Ok(entries) = ferraid_datapath::disk::pool_lock::scan_runtime_pools(&self.run_dir) {
            for (dir, _) in entries {
                let upath = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
                if let Ok(Some(table)) = ferraid_datapath::disk::pool_lock::read_ublk_table(&upath)
                {
                    let _ =
                        ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(&table);
                    let _ = ferraid_datapath::disk::pool_lock::remove_ublk_table(&upath);
                }
            }
        }
        if let Some(p) = &self.socket_path {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Locate the built `ferraid` binary (`FERRAID_BIN`, workspace target dir), or
/// build it into an isolated target dir.
fn ferraid_binary() -> Result<PathBuf> {
    if let Some(env_bin) = std::env::var_os("FERRAID_BIN")
        && !env_bin.is_empty()
    {
        let p = PathBuf::from(env_bin);
        if p.exists() {
            return Ok(p);
        }
    }

    let exe = std::env::current_exe().context("current_exe")?;
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraid"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }
    if let Some(parent) = exe.parent() {
        for anc in parent.ancestors() {
            if anc.file_name().and_then(|n| n.to_str()) == Some("build")
                && let Some(profile_bin) = anc.parent().map(|d| d.join("ferraid"))
                && profile_bin.exists()
            {
                return Ok(profile_bin);
            }
        }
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
