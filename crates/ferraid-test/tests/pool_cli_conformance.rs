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
use ferraid_common::layout::DEFAULT_GRANULE_SIZE;
use ferraid_common::rpc::{RpcRequest, RpcResponse};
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

fn os<'a>(s: &'a str) -> &'a std::ffi::OsStr {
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
        .tempdir_in("/var/tmp")
        .expect("scratch dir under /var/tmp");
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
        assert!(out.contains("state:   healthy"), "status:\n{out}");
        for member in ["d0", "d1", "p0"] {
            assert!(out.contains(&format!("{member} [")), "status:\n{out}");
        }
        assert!(out.contains("guid"), "status should print guids:\n{out}");
        assert!(out.contains('…'), "guids print in short form:\n{out}");
        assert!(
            out.contains(&d0.display().to_string()),
            "status should print member dev paths:\n{out}"
        );
        assert!(out.contains("[not mounted]"), "mount column:\n{out}");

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
    //    and require that recovery resynced the parity in full.
    {
        let daemon = DaemonChild::spawn_scan(&binary, POOL, dir.path(), &socket, 3)
            .expect("spawn daemon #2");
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
                    let data_members = info.members.iter().filter(|m| m.role == "data").count();
                    assert_eq!(data_members, 3, "config must list 3 data members");
                    if info.state == "healthy" && info.rebuild.is_none() {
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
        // socket (the socket line prints last, once the RPC server is up).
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
