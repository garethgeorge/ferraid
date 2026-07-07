//! M4 VM conformance test for the pool-oriented CLI: drives the REAL
//! `ferraidd` binary end to end with `std::process::Command` — create,
//! offline status listing (scan), start by name, status over the socket,
//! stop, offline `add`, and the post-add full parity resync.
//!
//! Root + ublk_drv required; run in the Lima VM with:
//!
//! ```text
//! just conformance pool_cli
//! ```

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_common::array::{OpKind, OpUnit};
use ferraid_common::layout::DEFAULT_GRANULE_SIZE;
use ferraid_common::meta::MemberRole;
use ferraid_common::rpc::{RpcRequest, RpcResponse};
use ferraid_common::status::ArrayState;
use ferraid_test::array_rig::{
    RIG_REGION_SIZE, create_sized_file, data_backing_len, parity_backing_len,
};
use ferraidd::ipc;

const POOL: &str = "clipool";
/// Usable bytes per data disk (small keeps the two full parity syncs quick).
const DATA_USABLE: u64 = 64 << 20;

/// Run the CLI binary with `args`, returning combined stdout+stderr; panics
/// on a non-zero exit (the message carries the output for diagnosis).
fn cli_ok(binary: &Path, args: &[&std::ffi::OsStr]) -> String {
    let out = Command::new(binary)
        .args(args)
        .env("RUST_LOG", "info")
        .output()
        .expect("run ferraidd");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success(),
        "ferraidd {:?} failed ({}):\n{text}",
        args,
        out.status
    );
    text
}

fn os(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}

/// End-to-end pool CLI walk: create → offline listing → start (explicit
/// devices) → socket status → stop → offline `add` of a fourth disk → start
/// by scan → assert the full resync ran → stop.
#[test]
#[ignore]
fn pool_cli_end_to_end() {
    env_logger::try_init().ok();

    let dir = tempfile::Builder::new()
        .prefix("ferraid-cli-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let d2 = dir.path().join("d2.img");
    let p0 = dir.path().join("p0.img");
    let socket = dir.path().join("ctl.sock");
    for p in [&d0, &d1, &d2] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraidd_binary().expect("locate/build ferraidd binary");
    let region = RIG_REGION_SIZE.to_string();

    // 1. create <pool> --data ... --parity ...
    let out = cli_ok(
        &binary,
        &[
            os("create"),
            os(POOL),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
        ],
    );
    assert!(
        out.contains(&format!("pool '{POOL}' created")),
        "create output:\n{out}"
    );

    // 2. status (no pool): the offline scan listing must show the pool with
    //    all three members and where they were found.
    let out = cli_ok(
        &binary,
        &[os("status"), os("--scan-dir"), dir.path().as_os_str()],
    );
    assert!(out.contains(&format!("pool {POOL}")), "listing:\n{out}");
    for member in ["d0", "d1", "p0"] {
        assert!(
            out.contains(&format!("{member} [")),
            "listing missing member {member}:\n{out}"
        );
    }
    assert!(
        !out.contains("(device not found)"),
        "every member should be located:\n{out}"
    );
    assert!(out.contains("not running"), "no daemon yet:\n{out}");

    // 3. start <pool> --device ... (explicit paths) as a child daemon. NO
    //    --socket: the daemon must pick the conventional socket for the
    //    pool, and every client below resolves it by name alone.
    let devices = [d0.clone(), d1.clone(), p0.clone()];
    {
        let daemon = DaemonChild::spawn(&binary, POOL, &devices, None, 2).expect("spawn daemon #1");
        assert!(
            daemon.online_line.contains("clean=false"),
            "first start performs the initial parity sync: {}",
            daemon.online_line
        );
        let conv_sock = daemon
            .socket_path
            .clone()
            .expect("daemon printed its socket");
        assert!(
            conv_sock == Path::new(&format!("/run/ferraid/{POOL}.sock"))
                || conv_sock == Path::new(&format!("/tmp/ferraid-{POOL}.sock")),
            "unexpected conventional socket: {}",
            conv_sock.display()
        );
        wait_for_ping(&conv_sock, Duration::from_secs(30)).expect("daemon #1 answers ping");

        // 4. status <pool> (socket resolved by name): members with short
        //    GUIDs + dev paths.
        let out = cli_ok(&binary, &[os("status"), os(POOL)]);
        assert!(out.contains("STATE   healthy"), "status:\n{out}");
        for member in ["d0", "d1", "p0"] {
            // Whitespace-tolerant: the disks table column-aligns names.
            assert!(
                out.lines().any(|l| l.trim_start().starts_with(member)
                    && (l.contains(" data ") || l.contains(" parity "))),
                "status missing member {member} in the disks table:\n{out}"
            );
        }
        assert!(
            out.contains("NAME") && out.contains("HEALTH") && out.contains("ERRORS"),
            "status must render the disks table header:\n{out}"
        );
        assert!(out.contains("guid"), "status should print guids:\n{out}");
        assert!(out.contains('…'), "guids print in short form:\n{out}");
        assert!(
            out.contains(&d0.display().to_string()),
            "status should print member dev paths:\n{out}"
        );
        assert!(out.contains("(not mounted)"), "mount column:\n{out}");

        // 4a. --json: the machine-readable form parses back into the wire
        // type and matches the human view's state.
        let out = cli_ok(&binary, &[os("status"), os(POOL), os("--json")]);
        let parsed: ferraid_common::rpc::StatusInfo =
            serde_json::from_str(out.trim()).expect("status --json must parse as StatusInfo");
        assert_eq!(parsed.status.state, ArrayState::Healthy);
        assert_eq!(parsed.status.members.len(), 3);

        // 4b. scrub kicks off in the background: the RPC replies Ok
        // IMMEDIATELY (never the old blocking ScrubDone); progress and the
        // outcome are served via Status. The array may still be finishing
        // its initial sync, so retry a "recovering" rejection.
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match ipc::request(&conv_sock, &RpcRequest::Scrub).expect("scrub rpc") {
                RpcResponse::Ok => break,
                RpcResponse::Error { message } if message.contains("recovering") => {
                    assert!(Instant::now() < deadline, "array never finished recovering");
                    std::thread::sleep(Duration::from_millis(100));
                }
                other => panic!("scrub must reply Ok (or a recovering error), got {other:?}"),
            }
        }
        // Poll until the scrub finishes (tolerate it finishing between
        // polls — small rigs are fast); the recorded outcome must cover the
        // whole parity extent.
        let expected_granules = pcover / DEFAULT_GRANULE_SIZE;
        let deadline = Instant::now() + Duration::from_secs(120);
        let last = loop {
            match ipc::request(&conv_sock, &RpcRequest::Status).expect("status rpc") {
                RpcResponse::Status(info) => {
                    if let Some(s) = info.status.op(OpKind::Scrub) {
                        // The typed op carries its unit and total.
                        assert_eq!(s.progress.unit, OpUnit::Granules);
                        assert_eq!(
                            s.progress.total, expected_granules,
                            "scrub op must cover the whole parity extent: {:?}",
                            info.status.ops
                        );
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
        assert_eq!(
            last.report.progress.total, expected_granules,
            "last_scrub must cover the whole parity extent"
        );
        assert!(last.error.is_none(), "clean scrub must carry no error");

        // 4c. the CLI wrapper: default waits and prints the summary; with
        // --no-wait it returns right after the kick-off.
        let out = cli_ok(&binary, &[os("scrub"), os(POOL)]);
        assert!(out.contains("scrub started"), "cli scrub:\n{out}");
        assert!(out.contains("scrub complete:"), "cli scrub:\n{out}");
        assert!(
            out.contains(&format!("checked:   {expected_granules} granules")),
            "cli scrub:\n{out}"
        );
        let out = cli_ok(&binary, &[os("scrub"), os(POOL), os("--no-wait")]);
        assert!(
            out.contains("scrub started") && !out.contains("scrub complete"),
            "cli scrub --no-wait:\n{out}"
        );
        // Let the --no-wait scrub finish before stopping (stop settles the
        // array; the scrub driver is inflight-counted, so this just keeps
        // the log tidy).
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

        // Offline `add` must be refused while the daemon answers on the
        // pool's conventional socket (the guard, not a scan failure: the
        // member devices are given explicitly).
        let refused = Command::new(&binary)
            .args([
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
            ])
            .output()
            .expect("run add against a live pool");
        let refused_text = format!(
            "{}{}",
            String::from_utf8_lossy(&refused.stdout),
            String::from_utf8_lossy(&refused.stderr)
        );
        assert!(
            !refused.status.success(),
            "add must be refused while the pool is running:\n{refused_text}"
        );
        assert!(
            refused_text.contains("stop the pool first"),
            "refusal must come from the running-daemon guard:\n{refused_text}"
        );

        // 5. stop <pool> (socket resolved by name).
        let out = cli_ok(&binary, &[os("stop"), os(POOL)]);
        assert!(out.contains("stopped"), "stop:\n{out}");
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon #1 exits");
    }

    // 6. add <pool> --data d2 (offline, explicit member devices).
    let out = cli_ok(
        &binary,
        &[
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
        ],
    );
    assert!(out.contains("added data disk d2"), "add:\n{out}");
    assert!(
        out.contains("FULL parity resync"),
        "add must warn loudly about the resync:\n{out}"
    );

    // 7. start again, this time BY SCAN (the new member must be discovered),
    //    and require that recovery resynced the parity in full. While the
    //    start is still initializing (the post-add resync), a background
    //    thread polls Status on the socket: the daemon must serve it DURING
    //    recovery — once the socket answers, Status must never error — and
    //    we may observe the "recovering" state (timing-tolerant: a small rig
    //    can finish the resync before the first poll connects; the required
    //    invariants are only "no status errors" + a healthy final state).
    {
        let poller_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let poller = {
            let stop = poller_stop.clone();
            let socket = socket.clone();
            std::thread::spawn(move || {
                let mut answered = false;
                let mut saw_recovering = false;
                let mut errors: Vec<String> = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    match ipc::request(&socket, &RpcRequest::Status) {
                        Ok(RpcResponse::Status(info)) => {
                            answered = true;
                            if info.status.state == ArrayState::Recovering {
                                saw_recovering = true;
                                if info.status.op(OpKind::Recovery).is_none() {
                                    errors.push(format!(
                                        "recovering state without a recovery op: {:?}",
                                        info.status.ops
                                    ));
                                }
                            }
                        }
                        Ok(RpcResponse::Error { message }) => {
                            errors.push(format!("status error response: {message}"))
                        }
                        Ok(other) => errors.push(format!("unexpected status reply: {other:?}")),
                        // Connection errors before the socket first answered
                        // just mean the server is not up yet.
                        Err(_) if !answered => {}
                        Err(e) => errors.push(format!("status request failed: {e:#}")),
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                (saw_recovering, errors)
            })
        };
        let daemon = DaemonChild::spawn_scan(&binary, POOL, dir.path(), &socket, 3)
            .expect("spawn daemon #2");
        poller_stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let (saw_recovering, errors) = poller.join().expect("status poller panicked");
        assert!(
            errors.is_empty(),
            "status must never fail while the daemon initializes: {errors:?}"
        );
        log::info!("observed 'recovering' state during start: {saw_recovering}");
        assert!(
            daemon.online_line.contains("clean=false"),
            "post-add start must run recovery: {}",
            daemon.online_line
        );
        let regions = parse_recovered_regions(&daemon.online_line);
        assert!(
            regions >= 1,
            "post-add recovery must resync >=1 region, got {regions} ({})",
            daemon.online_line
        );
        assert_eq!(daemon.vdev_paths.len(), 3, "three data vdevs after add");
        wait_for_ping(&socket, Duration::from_secs(30)).expect("daemon #2 answers ping");

        // Status settles: healthy, 3 data members, no rebuild in flight.
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match ipc::request(&socket, &RpcRequest::Status).expect("status rpc") {
                RpcResponse::Status(info) => {
                    let data_members = info
                        .status
                        .members
                        .iter()
                        .filter(|m| m.role == MemberRole::Data)
                        .count();
                    assert_eq!(data_members, 3, "config must list 3 data members");
                    if info.status.state == ArrayState::Healthy
                        && info.status.op(OpKind::Rebuild).is_none()
                    {
                        break;
                    }
                }
                other => panic!("expected Status, got {other:?}"),
            }
            assert!(Instant::now() < deadline, "status did not settle in time");
            std::thread::sleep(Duration::from_millis(200));
        }

        let out = cli_ok(
            &binary,
            &[os("stop"), os(POOL), os("--socket"), socket.as_os_str()],
        );
        assert!(out.contains("stopped"), "stop #2:\n{out}");
        daemon
            .wait_exit(Duration::from_secs(30))
            .expect("daemon #2 exits");
    }
}

/// Exit codes as a monitoring contract: `status <pool>` exits 0 while the
/// array is healthy and 2 once it needs operator attention (here: a failed
/// member), so `ferraidd status <pool> || alert` works without parsing text.
#[test]
#[ignore]
fn status_exit_codes() {
    env_logger::try_init().ok();
    const POOL3: &str = "codepool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-exitcode-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let socket = dir.path().join("ctl.sock");
    for p in [&d0, &d1] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraidd_binary().expect("locate/build ferraidd binary");
    let region = RIG_REGION_SIZE.to_string();

    cli_ok(
        &binary,
        &[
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
        ],
    );
    let devices = [d0.clone(), d1.clone(), p0.clone()];
    let daemon =
        DaemonChild::spawn(&binary, POOL3, &devices, Some(&socket), 2).expect("spawn daemon");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("daemon answers ping");

    let run_status = || {
        Command::new(&binary)
            .args([os("status"), os(POOL3), os("--socket"), socket.as_os_str()])
            .env("RUST_LOG", "info")
            .output()
            .expect("run status")
    };
    // Healthy: exit 0. (Recovery may still be finishing; state "recovering"
    // also reads needs-attention, so wait for healthy first.)
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let out = run_status();
        let text = String::from_utf8_lossy(&out.stdout).to_string();
        if out.status.code() == Some(0) {
            assert!(text.contains("STATE   healthy"), "exit 0 status:\n{text}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "status never reached exit 0 (healthy): last exit {:?}\n{text}",
            out.status.code()
        );
        std::thread::sleep(Duration::from_millis(200));
    }

    // Fail a member: status still succeeds but signals needs-attention.
    cli_ok(
        &binary,
        &[
            os("fail"),
            os(POOL3),
            os("--disk"),
            os("d1"),
            os("--socket"),
            socket.as_os_str(),
        ],
    );
    let out = run_status();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "a degraded array must exit 2:\n{text}"
    );
    assert!(text.contains("STATE   degraded"), "status:\n{text}");

    cli_ok(
        &binary,
        &[os("stop"), os(POOL3), os("--socket"), socket.as_os_str()],
    );
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon exits");
}

/// P1: a second `start` for a pool already served by a live daemon must be
/// refused cleanly — before it opens the member disks read-write from a second
/// process — and daemon #1 must keep serving, untouched, its socket intact.
#[test]
#[ignore]
fn double_start_refused() {
    env_logger::try_init().ok();
    const POOL2: &str = "dblpool";

    let dir = tempfile::Builder::new()
        .prefix("ferraid-dblstart-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let socket = dir.path().join("ctl.sock");
    for p in [&d0, &d1] {
        create_sized_file(p, data_backing_len(DATA_USABLE)).expect("data backing file");
    }
    let pcover = DATA_USABLE.next_multiple_of(DEFAULT_GRANULE_SIZE);
    create_sized_file(&p0, parity_backing_len(pcover, RIG_REGION_SIZE))
        .expect("parity backing file");
    let binary = ferraidd_binary().expect("locate/build ferraidd binary");
    let region = RIG_REGION_SIZE.to_string();

    cli_ok(
        &binary,
        &[
            os("create"),
            os(POOL2),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--region-size"),
            os(&region),
        ],
    );

    // Daemon #1 on an explicit socket in the scratch dir (isolated from any
    // other daemon in the VM, e.g. the demo pool).
    let devices = [d0.clone(), d1.clone(), p0.clone()];
    let daemon =
        DaemonChild::spawn(&binary, POOL2, &devices, Some(&socket), 2).expect("spawn daemon #1");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("daemon #1 answers ping");

    // Second `start` for the SAME pool + socket: must fail cleanly and fast
    // (the guard fires before any disk is opened, so no vdev lines ever print).
    let refused = Command::new(&binary)
        .args([
            os("start"),
            os(POOL2),
            os("--device"),
            d0.as_os_str(),
            os("--device"),
            d1.as_os_str(),
            os("--device"),
            p0.as_os_str(),
            os("--socket"),
            socket.as_os_str(),
        ])
        .env("RUST_LOG", "info")
        .output()
        .expect("run second start");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(
        !refused.status.success(),
        "a second start for a live pool must fail:\n{text}"
    );
    assert!(
        text.contains("already being served by a running daemon"),
        "refusal must name the running daemon:\n{text}"
    );

    // Daemon #1 is untouched: socket intact, ping + status still answered.
    assert!(
        socket.exists(),
        "the live daemon's socket must survive the refused start"
    );
    wait_for_ping(&socket, Duration::from_secs(5)).expect("daemon #1 still answers ping");
    let out = cli_ok(
        &binary,
        &[os("status"), os(POOL2), os("--socket"), socket.as_os_str()],
    );
    assert!(
        out.contains("STATE"),
        "daemon #1 must still serve status:\n{out}"
    );

    // Normal stop of daemon #1.
    let out = cli_ok(
        &binary,
        &[os("stop"), os(POOL2), os("--socket"), socket.as_os_str()],
    );
    assert!(out.contains("stopped"), "stop:\n{out}");
    daemon
        .wait_exit(Duration::from_secs(30))
        .expect("daemon #1 exits");
}

/// Pull `N` out of `... recovery: clean=false regions=N)` in the online line.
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
// Child-daemon helper (CLI-shaped variant of array_conformance's DaemonChild)
// ---------------------------------------------------------------------------

struct DaemonChild {
    child: Child,
    /// The `array '<pool>' online (...)` line (carries the recovery report).
    online_line: String,
    /// `/dev/ublkbN` paths parsed from stdout, in vdev order.
    vdev_paths: Vec<String>,
    /// The socket path the daemon printed (`control socket: <path>`).
    socket_path: Option<PathBuf>,
}

impl DaemonChild {
    /// `start <pool> --device <p>... [--socket <sock>]` (no socket = the
    /// daemon picks its conventional path).
    fn spawn(
        binary: &Path,
        pool: &str,
        devices: &[PathBuf],
        socket: Option<&Path>,
        num_vdevs: usize,
    ) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.arg("start").arg(pool);
        for d in devices {
            cmd.arg("--device").arg(d);
        }
        if let Some(socket) = socket {
            cmd.arg("--socket").arg(socket);
        }
        Self::spawn_cmd(cmd, num_vdevs)
    }

    /// `start <pool> --scan-dir <dir> --socket <sock>`.
    fn spawn_scan(
        binary: &Path,
        pool: &str,
        scan_dir: &Path,
        socket: &Path,
        num_vdevs: usize,
    ) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.arg("start")
            .arg(pool)
            .arg("--scan-dir")
            .arg(scan_dir)
            .arg("--socket")
            .arg(socket);
        Self::spawn_cmd(cmd, num_vdevs)
    }

    fn spawn_cmd(mut cmd: Command, num_vdevs: usize) -> Result<Self> {
        let mut child = cmd
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraidd start")?;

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

        // Read until the daemon has reported its vdevs AND its control
        // socket (the socket line now prints FIRST — the RPC server comes
        // up before recovery — and the vdev lines print once recovery is
        // done; the loop is order-agnostic).
        let mut online_line = String::new();
        let mut vdev_paths = Vec::with_capacity(num_vdevs);
        let mut socket_path: Option<PathBuf> = None;
        let deadline = Instant::now() + Duration::from_secs(120);
        while vdev_paths.len() < num_vdevs || socket_path.is_none() {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .context("timed out waiting for the daemon to report vdevs + socket")?;
            match rx.recv_timeout(remaining) {
                Ok(line) => {
                    if line.contains("' online (") {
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
        anyhow::ensure!(
            !online_line.is_empty(),
            "daemon never printed its online line"
        );
        Ok(Self {
            child,
            online_line,
            vdev_paths,
            socket_path,
        })
    }

    /// Wait (bounded) for the child to exit on its own (after `stop`).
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
    }
}

/// Locate the built `ferraidd` binary (same strategy as array_conformance):
/// prefer the sibling of the test executable, else build one into an
/// isolated target dir.
fn ferraidd_binary() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("current_exe")?;
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraidd"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::env::temp_dir().join("ferraid_test_ferraidd_target");
    log::info!(
        "ferraidd binary not prebuilt; building into {}",
        out.display()
    );
    let status = Command::new(&cargo)
        .args(["build", "--bin", "ferraidd"])
        .env("CARGO_TARGET_DIR", &out)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .context("run cargo build --bin ferraidd")?;
    anyhow::ensure!(status.success(), "cargo build --bin ferraidd failed");
    let bin = out.join("debug").join("ferraidd");
    anyhow::ensure!(
        bin.exists(),
        "ferraidd missing after build: {}",
        bin.display()
    );
    Ok(bin)
}

/// Poll the control socket with `Ping` until it answers `Pong` or `timeout`.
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
