//! Nightly-tier daemon-LIFECYCLE conformance stories: three timing-dependent
//! scenarios that a wall-clock simulation cannot reach, driven against the real
//! `ferraid` binary over real ublk devices (so `kill -9` is an honest crash).
//! All three live in `tests/dm_faults` and run via `just conformance-faults`
//! alongside the `dm_faults` scenarios (sharing `DaemonChild`-with-socket-cleanup,
//! whitespace-tolerant status parsing, and durable-marker patterns).
//!
//! ```text
//! just conformance-faults          # the whole tests/dm_faults binary
//! just conformance dm_mounted      # test 1 only
//! just conformance dm_kill9_during # test 2 only
//! just conformance dm_clear_idle   # test 3 only
//! ```
//!
//! The three tests pin, in order:
//!
//! 1. [`dm_mounted_xfs_daemon_crash_story`] — crash behind a mounted XFS:
//!    `kill -9` behind a mounted XFS shuts the filesystem down; recovery is
//!    umount + restart (new device ids) + remount, and every flushed byte
//!    survives (a regression guard for that story BEFORE `UBLK_F_USER_RECOVERY`
//!    changes it, and for the write-back-vdev flush fix, commit 8736bb5).
//! 2. [`dm_kill9_during_initial_recovery`] — a `kill -9` *during* a multi-second
//!    parity resync re-runs recovery to completion on the next start
//!    (`clean=false`), leaves no write hole (`scrub` finds nothing), and does
//!    not lose a pre-crash durable marker; plus the `stop`-mid-recovery leg
//!    (abort cleanly, the next start redoes the resync).
//! 3. [`dm_clear_idle_ticker`] — the 2 s ticker + 10 s dwell settlement
//!    (`coordinator::{TICK_MS, DWELL_MS}`) clears a write-idle
//!    dirty region, so a `kill -9` after the array has gone idle recovers
//!    (near-)nothing — bounded crash recovery after idle.
//!
//! Every resource is RAII-owned: the daemon child kills and removes its socket
//! on drop; mounts force-unmount (lazy + retries) on drop; the rig's scratch dir
//! drops last. A panicking test leaks no daemon, socket, or mount.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::OpKind;
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{ArrayRig, create_sized_file, data_backing_len};
use ferraid_test::fs::{self, FsType, XfsMount};
use ferraid_test::harness::{
    DaemonChild, DaemonOpts, read_marker_flushed, rpc_status, stop_via_events, wait_devices_gone,
    wait_for_ping, wait_status, write_marker,
};
use ferraid_test::workload::{self, WorkloadConfig};

/// Rig pools are always named "rig" (see `ArrayRig`).
const POOL: &str = "rig";

// ===========================================================================
// Shared plumbing (binary lookup)
// ===========================================================================

use ferraid_test::harness::{cli_with_var_dir as cli, ferraid_binary, os, scrub_assert_zero};

// ===========================================================================
// Test 1: daemon crash behind a mounted XFS.
// ===========================================================================

/// `kill -9` of the daemon behind a mounted, actively-used XFS: the mount
/// dies (IO errors / log shutdown), umount + a restart onto NEW device ids +
/// remount recovers it, and every flushed byte survives the crash. Pins the
/// pre-`UBLK_F_USER_RECOVERY` crash-recovery path and write-back-vdev flush
/// durability: the synced workload must re-verify fully after the remount.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_mounted
fn dm_mounted_xfs_daemon_crash_story() {
    env_logger::try_init().ok();

    // One data vdev sized for XFS (mkfs.xfs refuses < 300 MB).
    let rig = ArrayRig::create_mb(&[512], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let scan_dir = rig.scan_dir().to_path_buf();
    let scratch = rig.data_backing(0).parent().unwrap().to_path_buf();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    let wl = WorkloadConfig {
        seed: 0xF00D,
        num_files: 40,
        min_file_size: 1,
        max_file_size: 256 * 1024,
    };

    // ---- Phase 1: pool up, mkfs + mount + workload (which fsyncs) ----------
    let host_config_dir = var_dir.join("pools");
    let mut daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            1,
        )
    })
    .expect("spawn daemon #1");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
    let vdev1 = PathBuf::from(daemon.vdev(0).to_string());
    let dev_ids1 = daemon.dev_ids();

    fs::mkfs(&vdev1, FsType::Xfs).expect("mkfs.xfs");
    // The live mount that the kill will shut down. `run_workload` writes +
    // `sync`s (durable through the write-back vdev, commit 8736bb5) + reads
    // back, all through this mount.
    let mount_live =
        XfsMount::mount_retry(&vdev1, scratch.join("mnt_live"), Duration::from_secs(15))
            .expect("mount #1");
    let res = workload::run_workload(mount_live.path(), &wl).expect("workload");
    log::info!(
        "workload: {} files, {} bytes, {} verified",
        res.files_written,
        res.bytes_written,
        res.files_verified
    );

    // ---- Phase 2: kill -9 the daemon behind the live mount -----------------
    log::info!("kill -9 the daemon behind the live XFS mount");
    daemon.kill9();
    drop(daemon);
    wait_devices_gone(&dev_ids1, Duration::from_secs(15));

    // The mount must go dead: a write to it must start erroring within a
    // bounded window (XFS shuts its log down once the vdev is gone).
    let dead_by = Instant::now() + Duration::from_secs(30);
    let mut saw_eio = false;
    while Instant::now() < dead_by {
        let r = (|| -> std::io::Result<()> {
            let mut f = File::create(mount_live.path().join("post_crash_probe"))?;
            f.write_all(b"dead?")?;
            f.sync_all()
        })();
        if r.is_err() {
            saw_eio = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(
        saw_eio,
        "the mounted XFS must go dead (IO error) after the daemon behind it was killed"
    );

    // Force-unmount the dead mount (plain umount may say busy; lazy detaches).
    drop(mount_live);

    // ---- Phase 3: restart (new device ids) + remount SAME filesystem -------
    let daemon2 = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            1,
        )
    })
    .expect("spawn daemon #2");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
    let vdev2 = PathBuf::from(daemon2.vdev(0).to_string());
    log::info!("restarted daemon exposes {}", vdev2.display());

    // Remount the SAME filesystem from the NEW vdev path. Bounded retries: the
    // old lazily-unmounted XFS instance may briefly still hold the UUID.
    let mount2 = XfsMount::mount_retry(&vdev2, scratch.join("mnt_b"), Duration::from_secs(45))
        .expect("remount after restart");

    // Every flushed byte survives: the synced workload re-verifies fully.
    let n = workload::verify_workload(mount2.path(), &wl).expect("verify after remount");
    assert_eq!(
        n, wl.num_files,
        "all synced workload files must survive the crash + remount"
    );

    drop(mount2);
    daemon2.stop().expect("clean stop");
}

// ===========================================================================
// Test 2: kill -9 (and stop) DURING a multi-second parity resync.
// ===========================================================================

/// Usable size of each data member. Sized so a full parity resync takes well
/// over the ~3 s needed for the mid-recovery kill/stop window to be reliably
/// observable, without making this nightly test a time hog: at 1 GiB the resync
/// runs ~9 s in the VM (measured; 2 GiB gave ~18-25 s, 10x the needed margin
/// but ~2x the wall time). Sparse-backed, so real disk usage stays low. Tune up
/// if a slower VM ever shrinks the window below ~3 s.
const REC_USABLE: u64 = 1 << 30; // 1 GiB
const REC_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (4 KiB-aligned, region 0)
const REC_MARK_LEN: usize = 256 * 1024; // 256 KiB

/// Poll until a parity resync is genuinely in flight (`state == "resyncing"`
/// with the recovery op's cursor past 0) — the window in which a `kill -9` or
/// `stop` lands mid-recovery.
fn wait_recovering(sock: &Path, timeout: Duration) -> Result<()> {
    wait_status(sock, "recovery in flight", timeout, |i| {
        i.status.state == ArrayState::Resyncing
            && i.status
                .op(OpKind::Resync)
                .is_some_and(|o| o.progress().cursor > 0)
    })
    .map(|_| ())
}

/// Offline `add` a GPT-partitioned data member with `--keep-existing-data
/// --allow-parity-invalidation` (changes N → marks all parity dirty → the next
/// `start` runs a multi-second full parity resync to interrupt with `kill -9`).
fn offline_add_data(
    binary: &Path,
    run_dir: &Path,
    var_dir: &Path,
    scan_dir: &Path,
    new_file: &Path,
) -> Result<()> {
    use ferraid_datapath::disk::gpt::{
        GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, write_gpt_layout,
    };

    let backing_len = data_backing_len(REC_USABLE);
    create_sized_file(new_file, backing_len).context("create added member")?;
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(new_file)
            .context("open added member for GPT layout")?;
        let first_lba = 2048u64;
        let last_lba = first_lba + (REC_USABLE / 512) - 1;
        let part = GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().context("generate GPT partition UUID")?,
            first_lba,
            last_lba,
            attributes: 0,
            name: "resync-data".into(),
        };
        write_gpt_layout(
            &f,
            backing_len,
            512,
            generate_gpt_uuid().context("generate GPT disk UUID")?,
            &[part],
        )
        .context("write GPT layout on added member")?;
        f.sync_all().context("sync added member GPT")?;
    }
    let args: Vec<&std::ffi::OsStr> = vec![
        os("disk"),
        os("add"),
        os(POOL),
        os("--data"),
        new_file.as_os_str(),
        os("--keep-existing-data"),
        os("--allow-parity-invalidation"),
        os("--scan-dir"),
        scan_dir.as_os_str(),
        os("--run-dir"),
        run_dir.as_os_str(),
        os("--yes"),
    ];
    let out = cli(binary, var_dir, &args)?;
    anyhow::ensure!(
        out.contains("added data disk"),
        "offline add output unexpected:\n{out}"
    );
    Ok(())
}

/// A `kill -9` during a multi-second initial/post-grow parity resync re-runs
/// recovery to completion on the next start (`clean=false`), closes the write
/// hole (a post-recovery scrub repairs nothing), and preserves a durable
/// marker written before the crash. Also exercises the `stop`-mid-recovery leg:
/// the daemon aborts cleanly and the next start redoes the resync.
///
/// A pre-first-start marker is impossible (no vdevs exist before a completed
/// start), so the marker is written during a healthy phase (start #1's initial
/// sync completes → write + flush → clean stop), then all regions are re-dirtied
/// by an offline `add` to manufacture the multi-second resync to interrupt.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_kill9_during
fn dm_kill9_during_initial_recovery() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create(&[REC_USABLE, REC_USABLE], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let scan_dir = rig.scan_dir().to_path_buf();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let marker: Vec<u8> = (0..REC_MARK_LEN).map(|i| (i as u8) ^ 0x6B).collect();

    let mut num_vdevs = rig.data_paths.len();

    // ---- Phase 1: start #1 completes the initial sync; write marker; stop --
    let host_config_dir = var_dir.join("pools");
    {
        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            fallback_socket: Some(socket.clone()),
            require_socket: false,
            timeout: Duration::from_secs(600),
            ..DaemonOpts::new(
                &binary,
                POOL,
                Some(&scan_dir),
                &run_dir,
                &host_config_dir,
                num_vdevs,
            )
        })
        .expect("start #1");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
        assert!(
            daemon.online_line.contains("clean=false"),
            "first start runs the initial parity sync (clean=false): {}",
            daemon.online_line
        );
        write_marker(Path::new(daemon.vdev(0)), REC_MARK_OFF, &marker)
            .expect("write durable marker through vdev0");
        daemon.stop().expect("clean stop #1");
    }

    // ---- Re-dirty every region so start #2 runs a multi-second resync ------
    let added = scan_dir.join("added_kill.img");
    offline_add_data(&binary, &run_dir, &var_dir, &scan_dir, &added)
        .expect("offline add for resync");
    num_vdevs += 1;

    // ---- Phase 2: kill -9 MID-recovery, then restart to completion ---------
    {
        let mut rec = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            fallback_socket: Some(socket.clone()),
            require_online: false,
            require_socket: false,
            timeout: Duration::from_secs(60),
            ..DaemonOpts::new(
                &binary,
                POOL,
                Some(&scan_dir),
                &run_dir,
                &host_config_dir,
                0,
            )
        })
        .expect("start #2");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
        wait_recovering(&socket, Duration::from_secs(120)).expect("observe resync in flight");
        log::info!("kill -9 mid parity resync");
        rec.kill9();
        drop(rec); // frees the control socket for the restart
    }

    let daemon3 = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            num_vdevs,
        )
    })
    .expect("restart #3");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #3");
    assert!(
        daemon3.online_line.contains("clean=false"),
        "recovery must re-run to completion after a mid-recovery kill (clean=false): {}",
        daemon3.online_line
    );
    let info = rpc_status(&socket).expect("status #3");
    let rec = info
        .status
        .last_job(OpKind::Resync)
        .and_then(|j| j.recovery_report())
        .expect("a completed recovery must be recorded");
    assert!(!rec.was_clean, "post-kill recovery is not clean");
    assert!(
        rec.progress.cursor > 0,
        "the re-run recovery must actually resync regions, got {}",
        rec.progress.cursor
    );

    // No write hole survived recovery, and the pre-crash marker is intact.
    scrub_assert_zero(&socket, "after mid-recovery kill").expect("scrub finds no repairs");
    assert_eq!(
        read_marker_flushed(Path::new(daemon3.vdev(0)), REC_MARK_OFF, REC_MARK_LEN)
            .expect("read marker #3"),
        marker,
        "the durable marker must survive the crash + re-run recovery"
    );
    daemon3.stop().expect("clean stop #3");

    // ---- Phase 3: the stop-mid-recovery leg (fresh full resync) ------------
    let added2 = scan_dir.join("added_stop.img");
    offline_add_data(&binary, &run_dir, &var_dir, &scan_dir, &added2)
        .expect("offline add for stop-leg resync");
    num_vdevs += 1;

    {
        let rec = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            fallback_socket: Some(socket.clone()),
            require_online: false,
            require_socket: false,
            timeout: Duration::from_secs(60),
            ..DaemonOpts::new(
                &binary,
                POOL,
                Some(&scan_dir),
                &run_dir,
                &host_config_dir,
                0,
            )
        })
        .expect("start #4");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #4");
        wait_recovering(&socket, Duration::from_secs(120)).expect("observe resync #4");
        log::info!("stop mid parity resync");
        stop_via_events(&socket, 60_000).expect("stop rpc");
        rec.wait_exit(Duration::from_secs(60))
            .expect("daemon aborts recovery and exits cleanly");
    }

    // The next start redoes the aborted resync to completion.
    let daemon5 = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            num_vdevs,
        )
    })
    .expect("restart #5");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #5");
    assert!(
        daemon5.online_line.contains("clean=false"),
        "recovery must redo the aborted resync (clean=false): {}",
        daemon5.online_line
    );
    scrub_assert_zero(&socket, "after mid-recovery stop").expect("scrub finds no repairs #5");
    assert_eq!(
        read_marker_flushed(Path::new(daemon5.vdev(0)), REC_MARK_OFF, REC_MARK_LEN)
            .expect("read marker #5"),
        marker,
        "the durable marker must survive the stop + redo recovery"
    );
    daemon5.stop().expect("clean stop #5");
}

// ===========================================================================
// Test 3: the 2 s ticker + 10 s dwell clears write-idle dirty regions.
// ===========================================================================

const DWELL_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (4 KiB-aligned, region 0)
const DWELL_MARK_LEN: usize = 256 * 1024; // 256 KiB

/// The dwell-based settlement path (`coordinator::{TICK_MS = 2 s, DWELL_MS =
/// 10 s}`) is unreachable by the wall-clock-free simulator. Here:
/// write + flush a marker → `dirty_regions >= 1`; wait past tick + dwell →
/// `dirty_regions == 0` (the region cleared once write-idle); then `kill -9` →
/// restart → recovery had (near-)nothing to do (`regions_recovered == 0`) — the
/// payoff of dwell-clearing: bounded crash recovery after idle. The marker
/// still verifies.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_clear_idle
fn dm_clear_idle_ticker() {
    env_logger::try_init().ok();

    // 64 MiB data member: the marker lands in region 0; raw markers only, so no
    // XFS-minimum-size constraint applies.
    let rig = ArrayRig::create_mb(&[64], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let scan_dir = rig.scan_dir().to_path_buf();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let marker: Vec<u8> = (0..DWELL_MARK_LEN).map(|i| (i as u8) ^ 0x2D).collect();

    // Start #1 completes the initial sync and installs the ticker.
    let host_config_dir = var_dir.join("pools");
    let daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            1,
        )
    })
    .expect("start #1");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
    let dev_ids = daemon.dev_ids();

    // A write dirties the covering region.
    write_marker(Path::new(daemon.vdev(0)), DWELL_MARK_OFF, &marker).expect("write durable marker");
    let dirtied = wait_status(
        &socket,
        "dirty region after write",
        Duration::from_secs(15),
        |i| i.status.dirty_regions >= 1,
    )
    .expect("marker write must dirty a region");
    log::info!(
        "post-write dirty_regions = {}",
        dirtied.status.dirty_regions
    );

    // Wait past tick (2 s) + dwell (10 s): the write-idle region must clear.
    let settled = wait_status(
        &socket,
        "dwell-clear of the idle region",
        Duration::from_secs(30),
        |i| i.status.dirty_regions == 0,
    )
    .expect("the write-idle region must clear within tick + dwell");
    log::info!(
        "post-dwell dirty_regions = {}",
        settled.status.dirty_regions
    );

    // Now crash: recovery should have (near-)nothing to do — the dirty bit was
    // durably cleared before the crash.
    log::info!("kill -9 after the array settled");
    let mut daemon = daemon;
    daemon.kill9();
    drop(daemon);
    wait_devices_gone(&dev_ids, Duration::from_secs(15));

    let daemon2 = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(socket.clone()),
        require_socket: false,
        timeout: Duration::from_secs(600),
        ..DaemonOpts::new(
            &binary,
            POOL,
            Some(&scan_dir),
            &run_dir,
            &host_config_dir,
            1,
        )
    })
    .expect("restart #2");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
    let info = rpc_status(&socket).expect("status #2");
    let rec = info
        .status
        .last_job(OpKind::Resync)
        .and_then(|j| j.recovery_report())
        .expect("a completed recovery must be recorded");
    assert_eq!(
        rec.progress.cursor, 0,
        "dwell-cleared idle regions ⇒ bounded crash recovery: expected 0 regions recovered, got {} \
         (online: {})",
        rec.progress.cursor, daemon2.online_line
    );

    // The flushed marker still verifies through the recovered vdev.
    assert_eq!(
        read_marker_flushed(Path::new(daemon2.vdev(0)), DWELL_MARK_OFF, DWELL_MARK_LEN)
            .expect("read marker #2"),
        marker,
        "the flushed marker must survive an idle-then-crash cycle"
    );
    daemon2.stop().expect("clean stop");
}

// ===========================================================================
// Test 4: kill -9 DURING online `SyncParity` with concurrent guest writes
//         dirtying regions strictly below the persisted checkpoint cursor.
// ===========================================================================

/// Synchronously drive `FileDev` futures (which never yield `Poll::Pending`).
fn block_on_sync<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    loop {
        if let std::task::Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

/// Crash-resume (`SIGKILL`) during online `SyncParity` (adding `Q` to a 2D+1P
/// pool) with concurrent guest writes dirtying regions strictly below the
/// persisted `checkpoints.state` cursor:
/// 1. Throttles `parity-1` (`Q`) via `dm-delay` with a low checkpoint threshold
///    (`4 MiB`) until `checkpoints.state` durably persists `cursor_bytes >= 4 MiB`
///    with `clean_pause == false`.
/// 2. Issues concurrent guest writes into regions `0, 1, 2` (all `< cursor_bytes`)
///    so witness `parity-0`'s intent log durably marks them dirty, then crashes
///    the daemon with `SIGKILL`.
/// 3. Verifies the persisted `SyncParity` checkpoint (`clean_pause == false`,
///    `cursor_bytes >= 4 MiB`) and dirty `parity-0` intent bits, and scribbles
///    garbage onto `Q`'s payload in regions `0` and `1` (modeling lost volatile
///    write-cache flushes below the checkpoint cursor).
/// 4. Reboots the daemon: `compute_resume_plan` returns
///    `RecomputeRegionsThenResume`, `SyncParityJob::run` recomputes those dirty
///    regions via `parity_sync_regions` before resuming to promotion, `verify`
///    reports 0 mismatched bytes, and failing `data-0` + `parity-0` reconstructs
///    every post-checkpoint marker strictly from promoted `Q`.
#[test]
#[ignore] // root + ublk_drv + dm-delay: just conformance-faults dm_kill9_during_sync_parity
fn dm_kill9_during_sync_parity_recomputes_dirty_regions_below_checkpoint() {
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::process::Command;

    use ferraid_core::array::DiskHealth;
    use ferraid_core::checkpoints::TaskKind;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::intent::IntentLog;
    use ferraid_core::meta::{Guid, MemberRole, MemberState};
    use ferraid_datapath::disk::checkpoints::{checkpoints_path, read_checkpoints};
    use ferraid_datapath::disk::host_config::{
        host_config_path_for_pool, pool_intent_path, read_verified_config_img,
    };
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use ferraid_datapath::disk::pool_lock::admin_sock_path;
    use ferraid_proto::rpc::PlanAction;
    use ferraid_test::harness::{
        DmDevice, LoopDev, admin_plan_exec, blockdev_getsz, create_short_run_dir,
        dm_target_available, flush_bufs, unique_name, verify_assert_zero,
    };

    env_logger::try_init().ok();
    assert!(
        dm_target_available("delay"),
        "dm-delay target unavailable in this kernel"
    );

    const SYNC_POOL: &str = "syncckpt";
    const DISK_BYTES: u64 = 64 << 20;
    const REGION_SIZE: u64 = 1 << 20;
    const MIN_CKPT_BYTES: u64 = 4 << 20;
    const MARK_LEN: usize = 4096;

    let binary = ferraid_binary().expect("locate/build ferraid");
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-sync-ckpt-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let run_dir_guard = create_short_run_dir().expect("short run_dir");
    let run_dir = run_dir_guard.path().to_path_buf();
    let var_dir = scratch.path().join("var");
    let host_config_dir = var_dir.join("pools");
    std::fs::create_dir_all(&host_config_dir).expect("create host_config_dir");

    let d0_img = scratch.path().join("d0.img");
    let d1_img = scratch.path().join("d1.img");
    let p0_img = scratch.path().join("p0.img");
    let q_img = scratch.path().join("q.img");
    for img in [&d0_img, &d1_img, &p0_img, &q_img] {
        create_sized_file(img, DISK_BYTES).expect("create backing image");
    }

    let l_d0 = LoopDev::attach_raw(&d0_img).expect("attach d0");
    let l_d1 = LoopDev::attach_raw(&d1_img).expect("attach d1");
    let l_p0 = LoopDev::attach_raw(&p0_img).expect("attach p0");
    let l_q = LoopDev::attach_raw(&q_img).expect("attach q");
    let q_sectors = blockdev_getsz(l_q.path()).expect("q sectors");
    let dm_q = DmDevice::linear(&unique_name("syncckpt_q"), l_q.path(), q_sectors)
        .expect("create linear dm_q");
    let lin_q = format!("0 {q_sectors} linear {} 0", l_q.path().display());
    let delay_q = format!(
        "0 {q_sectors} delay {} 0 0 {} 0 40",
        l_q.path().display(),
        l_q.path().display()
    );

    // Create 2D+1P pool with 1 MiB regions so regions 0..3 sit strictly below 4 MiB.
    cli(
        &binary,
        &var_dir,
        &[
            os("pool"),
            os("create"),
            os(SYNC_POOL),
            os("--yes"),
            os("--region-size"),
            os("1048576"),
            os("--data"),
            l_d0.path().as_os_str(),
            os("--data"),
            l_d1.path().as_os_str(),
            os("--parity"),
            l_p0.path().as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
        ],
    )
    .expect("pool create");

    let guid_hex = std::fs::read_dir(&host_config_dir)
        .expect("read host_config_dir")
        .flatten()
        .find_map(|e| e.file_name().into_string().ok())
        .expect("find pool guid dir");
    let pool_guid = Guid::parse(&guid_hex).expect("parse pool guid");
    let socket = admin_sock_path(&run_dir, pool_guid);
    let cp_path = checkpoints_path(&host_config_dir, &guid_hex);
    let cfg_path = host_config_path_for_pool(Some(&host_config_dir), pool_guid);

    let make_marker = |salt: u8| -> Vec<u8> { (0..MARK_LEN).map(|i| (i as u8) ^ salt).collect() };
    let base_r0 = make_marker(0x11);
    let base_r1 = make_marker(0x22);
    let base_r2 = make_marker(0x33);
    let base_r10 = make_marker(0x44);
    let base_d1_r1 = make_marker(0x55);

    let spawn_daemon = |extra_envs: &[(&str, &str)]| -> Result<DaemonChild> {
        let mut cmd = Command::new(&binary);
        cmd.args(["up", SYNC_POOL, "--foreground", "--run-dir"])
            .arg(&run_dir)
            .arg("--host-config-dir")
            .arg(&host_config_dir)
            .env("FERRAID_VAR_DIR", &var_dir);
        for (k, v) in extra_envs {
            cmd.env(k, v);
        }
        DaemonChild::spawn_cmd(
            cmd,
            run_dir.clone(),
            Some(socket.clone()),
            2,
            true,
            false,
            Duration::from_secs(120),
        )
    };

    // ---- Phase 1: initial clean boot, seed baseline markers, clean stop ----
    {
        let d1 = spawn_daemon(&[]).expect("start #1");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
        write_marker(Path::new(d1.vdev(0)), 0, &base_r0).expect("write base r0");
        write_marker(Path::new(d1.vdev(0)), REGION_SIZE, &base_r1).expect("write base r1");
        write_marker(Path::new(d1.vdev(0)), 2 * REGION_SIZE, &base_r2).expect("write base r2");
        write_marker(Path::new(d1.vdev(0)), 10 * REGION_SIZE, &base_r10).expect("write base r10");
        write_marker(Path::new(d1.vdev(1)), REGION_SIZE + 4096, &base_d1_r1)
            .expect("write base d1 r1");
        d1.stop().expect("clean stop #1");
    }

    // ---- Phase 2: offline `disk add --parity` (Q committed as Syncing) -----
    cli(
        &binary,
        &var_dir,
        &[
            os("disk"),
            os("add"),
            os(SYNC_POOL),
            os("--parity"),
            dm_q.path().as_os_str(),
            os("--run-dir"),
            run_dir.as_os_str(),
            os("--yes"),
        ],
    )
    .expect("offline disk add --parity");

    let cfg_doc = read_verified_config_img(&cfg_path).expect("verified host config.img");
    let parity_cover = cfg_doc.meta.parity_cover();
    let p0_member = cfg_doc
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .expect("parity-0 member");
    let q_member = cfg_doc
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-1")
        .expect("parity-1 member");
    assert_eq!(q_member.state, MemberState::Syncing);
    let p0_part_uuid = p0_member.part_uuid;
    let q_part_uuid = q_member.part_uuid;

    // Throttle Q writes so SyncParity reliably checkpoints at >= 4 MiB and stays
    // in flight while concurrent guest writes dirty regions 0..3 before SIGKILL.
    dm_q.reload(&delay_q).expect("enable dm-delay on Q");

    // ---- Phase 3: start #2, wait for checkpoint >= 4 MiB, dirty regions < cursor, SIGKILL ----
    let new_r0 = make_marker(0xA1);
    let new_r1 = make_marker(0xB2);
    let new_r2 = make_marker(0xC3);
    let new_d1_r1 = make_marker(0xD4);
    {
        let mut d2 = spawn_daemon(&[
            ("FERRAID_REBUILD_CHECKPOINT_BYTES", "4194304"),
            ("FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS", "1"),
        ])
        .expect("start #2");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
        assert!(
            d2.online_line.contains("clean=true"),
            "adding Syncing parity must boot clean: {}",
            d2.online_line
        );
        let dev_ids2 = d2.dev_ids();

        // Poll locklessly until `checkpoints.state` durably records SyncParity >= 4 MiB.
        let ckpt_deadline = Instant::now() + Duration::from_secs(60);
        let persisted_cursor = loop {
            if let Some(cp) = read_checkpoints(&cp_path).expect("read checkpoints during sync")
                && let Some(entry) = cp
                    .entries
                    .iter()
                    .find(|e| e.task_kind == TaskKind::SyncParity && e.old_part_uuid == q_part_uuid)
                && entry.cursor_bytes >= MIN_CKPT_BYTES
                && !entry.clean_pause
            {
                break entry.cursor_bytes;
            }
            assert!(
                Instant::now() < ckpt_deadline,
                "timed out waiting for persisted SyncParity checkpoint >= {MIN_CKPT_BYTES} B"
            );
            std::thread::sleep(Duration::from_millis(100));
        };
        assert!(
            persisted_cursor < parity_cover,
            "SyncParity finished ({persisted_cursor} >= {parity_cover}) before concurrent writes"
        );
        log::info!(
            "SyncParity persisted checkpoint cursor={persisted_cursor} (< {parity_cover}); \
             dirtying regions 0, 1, 2 strictly below cursor"
        );

        // Concurrent guest writes strictly below `persisted_cursor` (regions 0, 1, 2).
        write_marker(Path::new(d2.vdev(0)), 0, &new_r0).expect("overwrite r0 during sync");
        write_marker(Path::new(d2.vdev(0)), REGION_SIZE, &new_r1)
            .expect("overwrite r1 during sync");
        write_marker(Path::new(d2.vdev(0)), 2 * REGION_SIZE, &new_r2)
            .expect("overwrite r2 during sync");
        write_marker(Path::new(d2.vdev(1)), REGION_SIZE + 4096, &new_d1_r1)
            .expect("overwrite d1 r1 during sync");

        let st_pre_kill = wait_status(
            &socket,
            "dirty regions from concurrent writes during SyncParity",
            Duration::from_secs(15),
            |i| i.status.dirty_regions >= 3,
        )
        .expect("concurrent guest writes must dirty regions 0..3");
        assert!(
            st_pre_kill.status.op(OpKind::SyncParity).is_some(),
            "SyncParity must still be in flight when SIGKILL lands: {:?}",
            st_pre_kill.status.ops
        );

        log::info!("kill -9 daemon #2 mid SyncParity with dirty regions below checkpoint cursor");
        d2.kill9();
        drop(d2);
        wait_devices_gone(&dev_ids2, Duration::from_secs(15));
    }

    // ---- Phase 4: inspect crash state + simulate lost Q write-cache below cursor ----
    dm_q.reload(&lin_q).expect("restore linear dm_q");

    let crashed_cp = read_checkpoints(&cp_path)
        .expect("read checkpoints after SIGKILL")
        .expect("checkpoints.state must exist after SIGKILL");
    let sync_entry = crashed_cp
        .entries
        .iter()
        .find(|e| e.task_kind == TaskKind::SyncParity && e.old_part_uuid == q_part_uuid)
        .expect("SyncParity checkpoint entry must survive SIGKILL");
    assert!(
        !sync_entry.clean_pause
            && sync_entry.cursor_bytes >= MIN_CKPT_BYTES
            && sync_entry.cursor_bytes < parity_cover,
        "unexpected crashed SyncParity checkpoint: {sync_entry:?} (parity_cover={parity_cover})"
    );

    let p0_intent_path = pool_intent_path(
        &host_config_dir,
        &guid_hex,
        &p0_part_uuid.as_guid().to_hex(),
    );
    assert!(
        !p0_intent_path.exists(),
        "default OnDisk intent placement must not create host intent file {}",
        p0_intent_path.display()
    );
    {
        let p0_layout = find_member_gpt_layout(l_p0.path())
            .expect("read p0 GPT layout")
            .expect("p0 GPT layout missing");
        let p0_fdev = FileDev::open(l_p0.path(), false).expect("open l_p0 RO");
        let p0_idevs = p0_fdev
            .slice(
                p0_layout.intent_start.expect("p0 GPT P3 intent_start"),
                p0_layout.intent_len.expect("p0 GPT P3 intent_len"),
            )
            .expect("slice p0 GPT P3 intent");
        let p0_log = block_on_sync(IntentLog::open(p0_idevs)).expect("open p0 IntentLog");
        assert!(
            !p0_log.was_clean_shutdown(),
            "witness parity-0 intent log must be unclean after SIGKILL"
        );
        for r in 0..3u64 {
            assert!(
                p0_log.is_dirty(r),
                "region {r} (< cursor {}) must be dirty in parity-0 intent log (dirty={:?})",
                sync_entry.cursor_bytes,
                p0_log.dirty_regions()
            );
        }
    }

    // Corrupt Q's payload at regions 0 and 1 (both strictly below `sync_entry.cursor_bytes`)
    // modeling lost volatile write-cache writes during power loss: post-reboot
    // `parity_sync_regions` MUST recompute these stripes before Q promotion!
    let q_path = dm_q.path();
    let q_layout = find_member_gpt_layout(&q_path)
        .expect("read Q GPT layout")
        .expect("Q GPT layout missing");
    {
        let qf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&q_path)
            .expect("open dm_q to inject lost-cache garbage");
        let garbage = vec![0xEEu8; MARK_LEN];
        qf.write_all_at(&garbage, q_layout.payload_start)
            .expect("scribble Q region 0");
        qf.write_all_at(&garbage, q_layout.payload_start + REGION_SIZE)
            .expect("scribble Q region 1");
        qf.sync_all().expect("sync scribbled Q");
    }
    flush_bufs(&q_path).expect("flush dm_q bufs");

    // ---- Phase 5: restart #3 -> recompute dirty regions -> promote Q -> verify 0 mismatches ----
    let d3 = spawn_daemon(&[]).expect("start #3");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #3");
    assert!(
        d3.online_line.contains("clean=false"),
        "post-crash boot must observe dirty witness parity (clean=false): {}",
        d3.online_line
    );

    let promoted = wait_status(
        &socket,
        "SyncParity recompute + resume + promotion",
        Duration::from_secs(120),
        |i| {
            let parities_ok = i
                .status
                .members
                .iter()
                .filter(|m| m.role == MemberRole::Parity)
                .filter(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy)
                .count();
            parities_ok == 2 && i.status.op(OpKind::SyncParity).is_none()
        },
    )
    .expect("SyncParity must finish recompute + resume and promote parity-1");
    let sync_job = promoted
        .status
        .last_job(OpKind::SyncParity)
        .expect("completed SyncParity job recorded");
    assert!(
        sync_job.ok(),
        "resumed SyncParity job must succeed: {sync_job:?}"
    );

    // Checkpoints file must have cleared the promoted SyncParity entry.
    let post_cp = read_checkpoints(&cp_path).expect("read checkpoints after promotion");
    assert!(
        post_cp.as_ref().is_none_or(|cp| {
            !cp.entries
                .iter()
                .any(|e| e.task_kind == TaskKind::SyncParity)
        }),
        "SyncParity checkpoint must be removed after promotion: {post_cp:?}"
    );

    // 100% clean read-only verify across the entire array (0 mismatched bytes!).
    verify_assert_zero(
        &socket,
        "after SIGKILL during SyncParity with dirty regions below checkpoint",
    )
    .expect("verify must report 0 mismatched bytes after SyncParity crash-resume");

    // Verify every marker on data-0 and data-1.
    let vdev0 = PathBuf::from(d3.vdev(0));
    let vdev1 = PathBuf::from(d3.vdev(1));
    assert_eq!(read_marker_flushed(&vdev0, 0, MARK_LEN).unwrap(), new_r0);
    assert_eq!(
        read_marker_flushed(&vdev0, REGION_SIZE, MARK_LEN).unwrap(),
        new_r1
    );
    assert_eq!(
        read_marker_flushed(&vdev0, 2 * REGION_SIZE, MARK_LEN).unwrap(),
        new_r2
    );
    assert_eq!(
        read_marker_flushed(&vdev0, 10 * REGION_SIZE, MARK_LEN).unwrap(),
        base_r10
    );
    assert_eq!(
        read_marker_flushed(&vdev1, REGION_SIZE + 4096, MARK_LEN).unwrap(),
        new_d1_r1
    );

    // Prove promoted Q ALONE reconstructs every region (both recomputed regions
    // 0, 1, 2 below the crash checkpoint AND region 10 above it) by failing both
    // `data-0` and `parity-0` online.
    admin_plan_exec(
        &socket,
        PlanAction::DiskFail {
            disk: "data-0".into(),
        },
    )
    .expect("fail data-0");
    admin_plan_exec(
        &socket,
        PlanAction::DiskFail {
            disk: "parity-0".into(),
        },
    )
    .expect("fail parity-0");

    assert_eq!(read_marker_flushed(&vdev0, 0, MARK_LEN).unwrap(), new_r0);
    assert_eq!(
        read_marker_flushed(&vdev0, REGION_SIZE, MARK_LEN).unwrap(),
        new_r1
    );
    assert_eq!(
        read_marker_flushed(&vdev0, 2 * REGION_SIZE, MARK_LEN).unwrap(),
        new_r2
    );
    assert_eq!(
        read_marker_flushed(&vdev0, 10 * REGION_SIZE, MARK_LEN).unwrap(),
        base_r10
    );

    d3.stop().expect("clean stop #3");
}
