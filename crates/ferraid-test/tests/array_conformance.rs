//! Milestone M6 VM conformance tests for the ublk array shell.
//!
//! Every test here is `#[ignore]` and requires root + ublk_drv; run them in the
//! Lima VM with:
//!
//! ```text
//! just conformance array
//! ```
//!
//! which expands to `sudo -E cargo test -p ferraid-test -- --ignored array`.
//!
//! The tests drive the in-process array API ([`ArrayRig`] → `start_array`)
//! except [`array_unclean_restart_recovers`], which spawns the real `ferraidd`
//! daemon binary so it can be `kill -9`ed for an honest crash-recovery test.
//!
//! Cleanup discipline: in-process arrays tear their ublk devices down via
//! `ArrayHandle::{stop, drop}`; mounts are RAII `MountGuard`s that unmount on
//! drop; the crash test relies on the kernel deleting a vdev when its server
//! process dies (no `UBLK_F_USER_RECOVERY`), and additionally waits for the
//! device nodes to vanish. A leaked device would break later tests, so every
//! failure path drops through a guard.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::control::ipc;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{MemberRole, MemberState};
use ferraid_datapath::ublk::array_target::ArrayHandle;
use ferraid_proto::rpc::{ConfirmFlags, PlanAction, RpcRequest, RpcResponse};
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{ArrayRig, create_sized_file};
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};

/// Format XFS on `dev`, mount it, run the randomized workload, then unmount.
/// The `MountGuard` unmounts even if the workload panics.
fn exercise_vdev(dev: &Path, wl: &WorkloadConfig) -> Result<()> {
    fs::mkfs(dev, FsType::Xfs)?;
    let mount_dir = tempfile::tempdir().context("mount point")?;
    let guard = fs::mount(dev, mount_dir.path())?;
    let res = workload::run_workload(guard.path(), wl)?;
    log::info!(
        "vdev {}: {} files, {} bytes written, {} verified",
        dev.display(),
        res.files_written,
        res.bytes_written,
        res.files_verified
    );
    guard.unmount()?;
    Ok(())
}

/// 2 data disks (450 MiB + 400 MiB) + 1 parity: mkfs.xfs + mount + workload on
/// BOTH vdevs concurrently, then a clean stop. Exercises the cross-vdev
/// same-offset write contention that the coordinator serializes.
#[test]
#[ignore]
fn array_xfs_multidev() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let handle = rig.start().expect("start array");
    let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
    assert_eq!(vdevs.len(), 2, "expected 2 vdevs");

    // Run a workload on each vdev on its own thread; scope guarantees both
    // join (and thus unmount) before we touch `handle` again.
    std::thread::scope(|scope| {
        let workers: Vec<_> = vdevs
            .iter()
            .enumerate()
            .map(|(i, path)| {
                scope.spawn(move || {
                    let wl = WorkloadConfig {
                        seed: 42 + i as u64,
                        ..Default::default()
                    };
                    exercise_vdev(path, &wl)
                })
            })
            .collect();
        for w in workers {
            w.join()
                .expect("workload thread panicked")
                .expect("workload failed");
        }
    });

    handle.stop().expect("clean stop");
}

/// Same rig across two phases: write + verify with a clean stop, then restart
/// (which must report a clean recovery) and re-verify the identical workload
/// checksums, then clean stop again.
///
/// Note the first start is NOT clean: create marks every intent region dirty,
/// so boot #1 performs the initial parity sync. Only the post-clean-stop
/// restart is expected to boot clean.
#[test]
#[ignore]
fn array_restart_reverify() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let wls = [
        WorkloadConfig {
            seed: 7,
            ..Default::default()
        },
        WorkloadConfig {
            seed: 8,
            ..Default::default()
        },
    ];

    // Phase 1: the FIRST start of a fresh array runs the initial parity sync
    // (create marks all regions dirty), so it must NOT report clean; then
    // write + verify both vdevs; clean stop.
    {
        let handle = rig.start().expect("start #1");
        assert!(
            !handle.was_clean,
            "fresh array's first start must run the initial parity sync (was_clean=false)"
        );
        assert!(
            handle.recovered_regions > 0,
            "initial sync should recover (sync) >0 regions, got {}",
            handle.recovered_regions
        );
        let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        for (i, path) in vdevs.iter().enumerate() {
            fs::mkfs(path, FsType::Xfs).expect("mkfs");
            let md = tempfile::tempdir().unwrap();
            let guard = fs::mount(path, md.path()).expect("mount");
            workload::run_workload(guard.path(), &wls[i]).expect("workload");
            guard.unmount().expect("unmount");
        }
        handle.stop().expect("clean stop #1");
    }

    // Phase 2: restart must recover clean (nothing dirty), then re-verify.
    {
        let handle = rig.start().expect("start #2");
        assert!(
            handle.was_clean,
            "clean-stopped array must recover clean (was_clean=false)"
        );
        assert_eq!(
            handle.recovered_regions, 0,
            "clean restart should recover 0 regions, got {}",
            handle.recovered_regions
        );
        let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        for (i, path) in vdevs.iter().enumerate() {
            let md = tempfile::tempdir().unwrap();
            let guard = fs::mount(path, md.path()).expect("remount");
            let n = workload::verify_workload(guard.path(), &wls[i]).expect("re-verify");
            assert_eq!(
                n, wls[i].num_files,
                "all files must re-verify after restart"
            );
            guard.unmount().expect("unmount");
        }
        handle.stop().expect("clean stop #2");
    }
}

/// After a clean stop, mount ONE data-disk backing file directly (loop, ro) and
/// verify the workload checksums. This is the headline pass-through property:
/// an ejected data disk is a plain XFS filesystem with the exact bytes, no
/// ferraid metadata required.
#[test]
#[ignore]
fn array_eject_readable() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let wl = WorkloadConfig {
        seed: 99,
        ..Default::default()
    };

    // Write a filesystem + workload onto data disk 0, then stop cleanly.
    {
        let handle = rig.start().expect("start");
        let dev0 = handle.vdevs()[0].bdev_path.clone();
        fs::mkfs(&dev0, FsType::Xfs).expect("mkfs");
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&dev0, md.path()).expect("mount");
        workload::run_workload(guard.path(), &wl).expect("workload");
        guard.unmount().expect("unmount");
        handle.stop().expect("clean stop");
    }

    // Eject: mount GPT Partition 1 of the data-disk backing FILE directly,
    // read-only via loop (proving zero ferraid metadata inside Partition 1).
    let backing = rig.data_backing(0).to_path_buf();
    let (p1_off, p1_len) = {
        let f = File::open(&backing).expect("open ejected backing");
        let len = f.metadata().expect("stat backing").len();
        let gpt = ferraid_datapath::disk::gpt::read_gpt_at(&f, len, 512, 1)
            .expect("read GPT")
            .expect("GPT table on ejected data disk");
        let p1 = gpt.partition(1).expect("Partition 1 on ejected data disk");
        (p1.start_bytes(gpt.logical_bs), p1.len_bytes(gpt.logical_bs))
    };
    let md = tempfile::tempdir().unwrap();
    let guard = fs::mount_loop_ro_slice(&backing, md.path(), p1_off, p1_len)
        .expect("loop-mount data backing Partition 1 as plain XFS");
    let n = workload::verify_workload(guard.path(), &wl).expect("verify ejected files");
    assert_eq!(
        n, wl.num_files,
        "all workload files must be readable directly from the ejected disk"
    );
    guard.unmount().expect("unmount loop");
}

/// End-to-end real crash recovery: spawn the `ferraidd` daemon binary, write +
/// sync a durable marker straight to a vdev block device, assert a live
/// `Status` RPC (2 healthy vdevs — the M6 IPC surface), then `kill -9` the
/// daemon. Re-assemble the array in-process and require a non-clean boot with
/// `recovered_regions > 0`, and prove the synced marker survives.
#[test]
#[ignore]
fn array_unclean_restart_recovers() {
    env_logger::try_init().ok();

    // 128 MiB data disks: the marker lands in region 0, so exactly one 64 MiB
    // region needs recovering — quick, but genuinely non-clean. (The daemon's
    // FIRST start below additionally performs the initial parity sync of all
    // regions before it reports its vdevs; that is invisible to this test.)
    let rig = ArrayRig::create_mb(&[128, 128], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");

    const MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (granule-aligned)
    const MARK_LEN: usize = 1024 * 1024; // 1 MiB
    let marker: Vec<u8> = (0..MARK_LEN).map(|i| (i as u8) ^ 0x5A).collect();

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    // Phase 1: run the real daemon and crash it.
    let mut daemon = DaemonChild::spawn(
        &binary,
        &rig.device_paths(),
        rig.run_dir(),
        &var_dir,
        rig.control_socket(),
        2,
    )
    .expect("spawn daemon");
    let dev_ids: Vec<i32> = daemon
        .vdev_paths
        .iter()
        .filter_map(|p| dev_id_from_path(p))
        .collect();
    assert_eq!(
        dev_ids.len(),
        2,
        "expected 2 vdev ids, parsed {:?}",
        daemon.vdev_paths
    );

    // Write the marker straight to the first vdev block device and FLUSH it
    // (sync_all -> ublk FLUSH -> fdatasync of data + parity). After this the
    // bytes are durable and the covering region is marked dirty in the intent
    // log — but NOT cleared, because we never settle before crashing.
    {
        let dev0 = &daemon.vdev_paths[0];
        let mut f = OpenOptions::new()
            .write(true)
            .open(dev0)
            .with_context(|| format!("open vdev {dev0}"))
            .expect("open vdev for marker write");
        f.seek(SeekFrom::Start(MARK_OFF)).expect("seek");
        f.write_all(&marker).expect("write marker");
        f.sync_all().expect("sync_all (issues FLUSH)");
    }

    // M6 IPC surface: Ping + Status against the daemon's control socket while
    // it is live. Status must report 2 healthy vdevs.
    wait_for_ping(rig.control_socket(), Duration::from_secs(15)).expect("daemon answered ping");
    match ipc::request(rig.control_socket(), &RpcRequest::Status).expect("status rpc") {
        RpcResponse::Status(info) => {
            assert_eq!(
                info.status.state,
                ArrayState::Healthy,
                "array should be healthy"
            );
            assert_eq!(info.vdevs.len(), 2, "status should report 2 vdevs");
            assert!(
                info.status.stats.dev_writes >= 1,
                "status should reflect the marker write, got {} writes",
                info.status.stats.dev_writes
            );
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // Crash: SIGKILL the daemon (no clean settle). Then reap it and wait for the
    // kernel to auto-delete the orphaned vdevs (no USER_RECOVERY set).
    daemon.kill9().expect("kill daemon");
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // Phase 2: in-process re-assembly must run crash recovery.
    let handle = rig.start().expect("in-process restart after crash");
    assert!(!handle.was_clean, "post-crash boot must NOT report clean");
    assert!(
        handle.recovered_regions > 0,
        "expected >0 recovered regions after crash, got {}",
        handle.recovered_regions
    );

    // The synced marker must survive and read back through the recovered vdev.
    let dev0 = handle.vdevs()[0].bdev_path.clone();
    let mut got = vec![0u8; MARK_LEN];
    {
        let mut f = File::open(&dev0).expect("open recovered vdev");
        f.seek(SeekFrom::Start(MARK_OFF))
            .expect("seek recovered vdev");
        f.read_exact(&mut got)
            .expect("read marker from recovered vdev");
    }
    assert!(
        got == marker,
        "marker bytes were not intact after crash recovery"
    );

    handle.stop().expect("clean stop after recovery");
}

/// A replace of a HEALTHY member must be rejected BEFORE any durable side
/// effect: (a) the request errors cleanly, (b) the daemon stays live and the
/// array untouched, and (c) the spare file is never written (no stamped
/// anchor) and a restart's assembly sees no phantom replacement (no dangling
/// `ReplacementMeta` row).
#[test]
#[ignore]
fn array_replace_healthy_member_rejected() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let spare = rig.make_spare(1).expect("make spare");
    {
        let handle = rig.start().expect("start #1");
        let err = handle
            .replace("d1", &spare)
            .expect_err("replace of a healthy member must be rejected");
        assert!(
            format!("{err:#}").contains("not failed"),
            "unexpected rejection message: {err:#}"
        );
        // (b) The daemon is still live and the array untouched.
        let snap = handle.status().expect("status after rejected replace");
        assert!(
            snap.op(OpKind::Rebuild).is_none(),
            "no rebuild may be in flight after a rejection, got {:?}",
            snap.ops
        );
        assert!(
            snap.last_job(OpKind::Rebuild).is_none(),
            "a rejection is not a run: recent Rebuild must stay empty, got {:?}",
            snap.last_job(OpKind::Rebuild)
        );
        assert!(
            snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
            "all members must stay healthy, got {:?}",
            snap.members
        );
        handle.stop().expect("clean stop #1");
    }

    // (c) No durable side effect ever reached the spare: it is still the
    // all-zero file it was created as (no anchor, no intent log).
    assert_file_all_zero(&spare);

    // (c) No phantom replacement survives to the next assembly.
    let handle = rig.start().expect("restart after rejected replace");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    assert!(
        handle.meta.replacements.is_empty(),
        "a rejected replace must leave no ReplacementMeta rows, got {:?}",
        handle.meta.replacements
    );
    handle.stop().expect("clean stop #2");
}

/// A second replace issued while a rebuild runs must be rejected cleanly by
/// the at-most-one guard — without disturbing the in-flight rebuild or
/// touching the second spare — and the accepted replace must be visible as
/// rebuild progress from the instant its acceptance reply arrives. The
/// completed rebuild records a success outcome, and a restart onto the new
/// member set sees no dangling ReplacementMeta.
#[test]
#[ignore]
fn array_replace_while_rebuilding_rejected() {
    env_logger::try_init().ok();

    // d1 is 256 MiB so its rebuild (4096 granules of real IO) comfortably
    // outlives the immediate second replace attempt below.
    let rig = ArrayRig::create_mb(&[64, 256], 1).expect("create rig");
    let spare1 = rig.make_spare(1).expect("make spare1");
    // make_spare names its file by data index; a second spare for the same
    // member needs its own path (in the rig dir, so it is cleaned on drop).
    let spare2 = {
        let p = rig
            .data_backing(1)
            .parent()
            .expect("rig dir")
            .join("spare2_data1.img");
        let len = std::fs::metadata(rig.data_backing(1))
            .expect("stat d1 backing")
            .len();
        create_sized_file(&p, len).expect("create spare2");
        p
    };

    let handle = rig.start().expect("start");
    handle.fail("d1").expect("fail d1");
    handle
        .replace("d1", &spare1)
        .expect("first replace accepted");

    // The BackgroundJob protocol: "started" progress is published BEFORE the
    // acceptance reply, so a status poll right after acceptance must already
    // see the rebuild op (never health=Rebuilding with no rebuild).
    let snap = handle.status().expect("status right after acceptance");
    assert!(
        snap.op(OpKind::Rebuild).is_some(),
        "an accepted replace must be visible as in-flight rebuild progress"
    );

    // Second concurrent replace: rejected by the at-most-one guard.
    let err = handle
        .replace("d1", &spare2)
        .expect_err("second concurrent replace must be rejected");
    assert!(
        format!("{err:#}").contains("already running"),
        "unexpected rejection message: {err:#}"
    );

    // The daemon stays live and the FIRST rebuild completes unharmed.
    wait_rebuild_done(&handle, DiskRef::Data(1), Duration::from_secs(300))
        .expect("first rebuild completes");
    let snap = handle.status().expect("status after rebuild");
    let last = snap
        .last_job(OpKind::Rebuild)
        .expect("a completed rebuild must record an outcome");
    assert!(
        last.error.is_none(),
        "the completed rebuild's outcome must be a success, got {last:?}"
    );
    handle.stop().expect("clean stop");

    // The rejected second spare was never written.
    assert_file_all_zero(&spare2);

    // Restart onto the post-replace member set (d0, spare1, p0): a completed
    // replacement — even one preceded by a rejected attempt — leaves no
    // ReplacementMeta row behind.
    let devices = vec![
        rig.data_paths[0].clone(),
        spare1.clone(),
        rig.parity_paths[0].clone(),
    ];
    let handle = rig
        .start_with_devices(&devices)
        .expect("restart onto the rebuilt spare");
    assert!(
        handle.meta.replacements.is_empty(),
        "no ReplacementMeta rows may survive a completed replace, got {:?}",
        handle.meta.replacements
    );
    handle.stop().expect("clean stop #2");
}

/// `reattach` — the bad-cable verb: rebuild a FAILED member onto its OWN
/// recorded device, no explicit spare. Under the hood it is a self-replace,
/// so it must inherit the whole replace contract: acceptance visible as
/// rebuild progress, a recorded success outcome, all-healthy at the end, and
/// no dangling `ReplacementMeta` (or failed state) after a restart.
#[test]
#[ignore]
fn array_reattach_failed_member() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    {
        let handle = rig.start().expect("start");
        handle.fail("d1").expect("fail d1");
        handle.reattach("d1").expect("reattach accepted");

        // Same BackgroundJob contract as replace: the acceptance reply may
        // not arrive before the rebuild op is visible in status.
        let snap = handle.status().expect("status right after acceptance");
        assert!(
            snap.op(OpKind::Rebuild).is_some() || snap.last_job(OpKind::Rebuild).is_some(),
            "an accepted reattach must be visible as rebuild progress"
        );

        wait_rebuild_done(&handle, DiskRef::Data(1), Duration::from_secs(300))
            .expect("reattach rebuild completes");
        let snap = handle.status().expect("status after rebuild");
        let last = snap
            .last_job(OpKind::Rebuild)
            .expect("a completed reattach must record an outcome");
        assert!(
            last.error.is_none(),
            "the reattach rebuild's outcome must be a success, got {last:?}"
        );
        assert!(
            snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
            "all members must be healthy after reattach, got {:?}",
            snap.members
        );

        // The rebuilt member serves real reads: a scrub completes clean.
        let summary = handle.scrub().expect("scrub after reattach");
        assert!(
            summary.scrub_report().unwrap().progress.total > 0,
            "scrub covered no granules"
        );
        handle.stop().expect("clean stop");
    }

    // Restart on the SAME device list: the reattached member (fresh GUID,
    // same path) assembles Ok, with no ReplacementMeta row left behind.
    let handle = rig.start().expect("restart after reattach");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    assert!(
        handle.meta.replacements.is_empty(),
        "no ReplacementMeta rows may survive a completed reattach, got {:?}",
        handle.meta.replacements
    );
    assert!(
        handle
            .meta
            .members
            .iter()
            .all(|m| m.state == MemberState::Ok),
        "all members must assemble Ok after a completed reattach, got {:?}",
        handle.meta.members
    );
    handle.stop().expect("clean stop #2");
}

/// `reattach` of a healthy member is rejected cleanly (same pre-validation
/// as replace), with the daemon live and no rebuild started.
#[test]
#[ignore]
fn array_reattach_healthy_member_rejected() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let handle = rig.start().expect("start");
    let err = handle
        .reattach("d1")
        .expect_err("reattach of a healthy member must be rejected");
    assert!(
        format!("{err:#}").contains("not failed"),
        "unexpected rejection message: {err:#}"
    );
    let snap = handle.status().expect("status after rejected reattach");
    assert!(
        snap.op(OpKind::Rebuild).is_none(),
        "no rebuild may be in flight after a rejection, got {:?}",
        snap.ops
    );
    assert!(
        snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
        "all members must stay healthy, got {:?}",
        snap.members
    );
    handle.stop().expect("clean stop");
}

/// P2: `replace`ing a failed member with a disk that belongs to ANOTHER pool
/// must be refused BEFORE any durable write — naming the foreign anchor — so a
/// mis-typed device path can never silently destroy another pool's member. The
/// foreign disk is left byte-for-byte unchanged and its pool still assembles.
/// (The `array_reattach_*` tests are the companion guard for the self-replace
/// carve-out: THIS array's own anchor for the member being rebuilt IS allowed.)
#[test]
#[ignore]
fn array_replace_foreign_anchor_rejected() {
    env_logger::try_init().ok();

    // Pool A holds the failed member we try to replace; pool B owns the disk we
    // mistakenly point at. B's d0 backing file carries B's anchor + config.
    let rig_a = ArrayRig::create_mb(&[64, 64], 1).expect("create pool A");
    let rig_b = ArrayRig::create_mb(&[64, 64], 1).expect("create pool B");
    let foreign = rig_b.data_backing(0).to_path_buf();
    let before = file_sha256(&foreign);

    {
        let handle = rig_a.start().expect("start pool A");
        handle.fail("d1").expect("fail d1 in pool A");
        // Same size as A's d1, so health + geometry pre-validation both pass
        // and the request reaches the anchor guard rather than a size error.
        let err = handle
            .replace("d1", &foreign)
            .expect_err("replace with a foreign pool's member must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("contains an existing Ferraid member anchor"),
            "refusal must name the foreign anchor: {msg}"
        );
        assert!(
            msg.contains(&rig_b.array_guid.to_hex()[..12]),
            "refusal must name the foreign pool's array GUID prefix: {msg}"
        );
        assert!(
            msg.contains("refusing replacement target"),
            "refusal must refuse the replacement target: {msg}"
        );

        // The daemon stays live; no rebuild started, no phantom outcome.
        let snap = handle.status().expect("status after rejected replace");
        assert!(
            snap.op(OpKind::Rebuild).is_none(),
            "no rebuild may be in flight after a rejection, got {:?}",
            snap.ops
        );
        assert!(
            snap.last_job(OpKind::Rebuild).is_none(),
            "a rejection is not a run: recent Rebuild must stay empty, got {:?}",
            snap.last_job(OpKind::Rebuild)
        );
        handle.stop().expect("clean stop of pool A");
    }

    // Pool B's member is byte-for-byte untouched by the rejected replace...
    assert_eq!(
        file_sha256(&foreign),
        before,
        "the foreign pool's member must be unchanged after the rejected replace"
    );
    // ...and its pool still assembles (identity + mirrored config intact).
    let handle_b = rig_b
        .start()
        .expect("pool B still starts after the rejected replace");
    handle_b.stop().expect("clean stop of pool B");
}

// ===========================================================================
// Group 1 (#6): kill -9 mid-rebuild → ReplacementMeta crash-visibility.
//
// These drive the most choreographed crash-safety path the daemon has: a
// replacement whose `ReplacementMeta` row is committed to the mirrored config
// BEFORE the core swap, so a daemon that dies mid-rebuild leaves the half-done
// replacement discoverable at the next assembly. They spawn the
// REAL `ferraid` binary (so it can be `kill -9`ed) and then re-assemble
// in-process.
// ===========================================================================

/// What a kill-window poll observed before we could `kill -9` the daemon.
enum RebuildWindow {
    /// The rebuild was seen genuinely in flight (cursor advanced past 0) — the
    /// window we want: `kill -9` now lands mid-rebuild.
    InFlight,
    /// The rebuild finished before we caught it progressing. The crash-window
    /// premise is void; the caller logs and bails out gracefully (flake
    /// budget: tolerate rebuild-already-done rather than fail).
    AlreadyDone,
}

/// Poll the daemon's `Status` until the in-flight rebuild is seen with a
/// cursor past 0 (`InFlight`) or has already completed (`AlreadyDone`).
/// Gating the `kill -9` on OBSERVED progress dodges the flake of killing
/// before any rebuild IO ran.
fn wait_rebuild_in_flight(sock: &Path, timeout: Duration) -> Result<RebuildWindow> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Status).context("status during rebuild")? {
            RpcResponse::Status(info) => match info.status.op(OpKind::Rebuild) {
                Some(rb) if rb.progress().cursor > 0 => return Ok(RebuildWindow::InFlight),
                Some(_) => {} // accepted, no granule rebuilt yet — keep polling
                None => {
                    // No rebuild in flight: either it completed (success
                    // recorded) or it never started. Only the success case is
                    // "already done"; anything else is a real error.
                    if info
                        .status
                        .last_job(OpKind::Rebuild)
                        .is_some_and(|r| r.error.is_none())
                    {
                        return Ok(RebuildWindow::AlreadyDone);
                    }
                }
            },
            RpcResponse::Error { message, .. } => anyhow::bail!("status error: {message}"),
            other => anyhow::bail!("unexpected status reply: {other:?}"),
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "rebuild never observed in flight (nor completed) within the window"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Execute an online admin action (`PreviewPlan -> Execute`), accepting `Ok` or `Accepted`.
fn admin_plan_exec(sock: &Path, action: PlanAction) -> Result<()> {
    match ipc::plan_and_execute(sock, action.clone(), ConfirmFlags::default())
        .with_context(|| format!("{action:?} plan+exec"))?
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => Ok(()),
        RpcResponse::Error { message, .. } => anyhow::bail!("{action:?} rejected: {message}"),
        RpcResponse::Conflict(reason) => anyhow::bail!("{action:?} conflict: {reason:?}"),
        other => anyhow::bail!("unexpected reply to {action:?}: {other:?}"),
    }
}

/// A fresh zeroed spare the size of an existing backing file, dropped in the
/// same scratch dir (so the rig's `Drop` cleans it). Used for parity spares,
/// which `ArrayRig::make_spare` (data-only) does not cover.
fn spare_like(existing: &Path, name: &str) -> Result<PathBuf> {
    let len = std::fs::metadata(existing)
        .with_context(|| format!("stat {}", existing.display()))?
        .len();
    let p = existing
        .parent()
        .context("backing file has no parent dir")?
        .join(name);
    create_sized_file(&p, len)?;
    Ok(p)
}

/// Write `data` at `off` to a raw block device and FLUSH (sync_all → ublk
/// FLUSH → array flush of data + parity), so the bytes are durable.
fn write_durable_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for marker write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (issues FLUSH)")?;
    Ok(())
}

/// Read `len` bytes at `off` from a vdev block device, dropping the buffer
/// cache first so the read genuinely reaches the array (not stale page cache).
fn read_marker_flushed(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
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

const G1_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (granule-aligned, region 0)
const G1_MARK_LEN: usize = 256 * 1024; // 256 KiB (4 granules)

/// Group 1, parity leg. The choreographed crash-safety path, end to end:
///
/// 1. Real daemon: durable marker through vdev0, `fail p0` (recoverable
///    parity), `replace p0` onto a spare, poll until the parity rebuild is
///    observed in flight, `kill -9`.
/// 2. In-process re-assembly with the ORIGINAL device list: the crashed
///    replacement is visible (`meta.replacements` carries the row), p0 is
///    still Failed, and discovery's in-flight-replacement warning fires.
/// 3. Re-run `replace` with a FRESH spare → rebuild completes → scrub clean →
///    the marker survived → a restart shows `meta.replacements` empty.
///
/// d1 is 256 MiB so the parity cover (and thus the parity rebuild) is wide
/// enough that the poll reliably catches it mid-flight.
#[test]
#[ignore]
fn array_kill9_mid_parity_rebuild_recovers() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 256], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let spare1 = spare_like(&rig.parity_paths[0], "spare_p0_a.img").expect("parity spare #1");
    let marker: Vec<u8> = (0..G1_MARK_LEN).map(|i| (i as u8) ^ 0x3C).collect();

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    // ---- Phase 1: real daemon, crash it mid-rebuild ------------------------
    let dev_ids: Vec<i32> = {
        let daemon = DaemonChild::spawn(
            &binary,
            &rig.device_paths(),
            rig.run_dir(),
            &var_dir,
            rig.control_socket(),
            2,
        )
        .expect("spawn daemon");
        let sock = rig.control_socket();
        wait_for_ping(sock, Duration::from_secs(30)).expect("daemon answered ping");

        // Durable marker straight through vdev0 (data disk d0). It must survive
        // the crash + recovery + the whole re-replace below.
        write_durable_marker(Path::new(&daemon.vdev_paths[0]), G1_MARK_OFF, &marker)
            .expect("write marker through vdev0");

        // Fail p0 (parity — the recoverable flavor: the array keeps serving),
        // then replace it. The Replace RPC returns on ACCEPTANCE (the
        // ReplacementMeta row is already durably committed), the rebuild runs
        // in the background.
        admin_plan_exec(sock, PlanAction::DiskFail { disk: "p0".into() }).expect("fail p0");
        admin_plan_exec(
            sock,
            PlanAction::DiskReplace {
                disk: "p0".into(),
                new_dev: spare1.to_string_lossy().into_owned(),
            },
        )
        .expect("replace p0 accepted");

        match wait_rebuild_in_flight(sock, Duration::from_secs(60)).expect("observe rebuild") {
            RebuildWindow::InFlight => {}
            RebuildWindow::AlreadyDone => {
                log::warn!(
                    "parity rebuild completed before the kill window opened; \
                     skipping the crash-visibility assertions (flake budget)"
                );
                return;
            }
        }

        let dev_ids: Vec<i32> = daemon
            .vdev_paths
            .iter()
            .filter_map(|p| dev_id_from_path(p))
            .collect();
        // Explicit kill -9 via the child; Drop would also do it, but we need
        // the devices gone before the in-process restart below.
        let mut daemon = daemon;
        daemon.kill9().expect("kill daemon mid-rebuild");
        dev_ids
    };
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // ---- Phase 2: in-process re-assembly sees the in-flight replacement ----
    let handle = rig.start().expect("in-process restart after crash");
    assert!(
        !handle.meta.replacements.is_empty(),
        "crash-visibility contract: a replacement in flight at kill time must \
         survive in the config, got {:?}",
        handle.meta.replacements
    );
    assert!(
        handle
            .meta
            .replacements
            .iter()
            .any(|r| r.role == MemberRole::Parity),
        "the surviving replacement row must be the parity leg: {:?}",
        handle.meta.replacements
    );
    let p0 = handle
        .meta
        .members
        .iter()
        .find(|m| m.name == "p0")
        .expect("p0 in config");
    assert_eq!(
        p0.state,
        MemberState::Failed,
        "p0 must still be Failed after the crash (the completing commit never ran)"
    );
    let snap = handle.status().expect("status after restart");
    let p0_health = snap
        .members
        .iter()
        .find(|m| m.dref == DiskRef::Parity(0))
        .map(|m| m.health);
    assert_eq!(
        p0_health,
        Some(DiskHealth::Failed),
        "p0's RAM health must be Failed after the crash restart, got {p0_health:?}"
    );

    // ---- Phase 3: re-run replace with a FRESH spare, to completion ---------
    let spare2 = spare_like(&rig.parity_paths[0], "spare_p0_b.img").expect("parity spare #2");
    handle
        .replace("p0", &spare2)
        .expect("re-run replace accepted");
    let summary = handle.wait_rebuild().expect("re-run rebuild completes");
    assert!(
        summary.error.is_none(),
        "the re-run rebuild must succeed, got {summary:?}"
    );
    // All members healthy now; a scrub must complete (freshly-rebuilt parity
    // is consistent with the data).
    let scrub = handle.scrub().expect("scrub after re-replace");
    assert!(
        scrub.scrub_report().unwrap().progress.total > 0,
        "scrub covered no granules"
    );

    // The durable marker on d0 survived the crash, recovery, and re-replace.
    assert_eq!(
        read_marker_flushed(
            Path::new(&handle.vdevs()[0].bdev_path),
            G1_MARK_OFF,
            G1_MARK_LEN
        )
        .expect("read marker after re-replace"),
        marker,
        "the marker on d0 must survive the whole crash + re-replace choreography"
    );
    handle.stop().expect("clean stop after re-replace");

    // A restart onto the post-replace member set (d0, d1, spare2) shows the
    // replacement fully retired: no ReplacementMeta rows remain.
    let devices = vec![
        rig.data_paths[0].clone(),
        rig.data_paths[1].clone(),
        spare2.clone(),
    ];
    let handle = rig
        .start_with_devices(&devices)
        .expect("restart onto the rebuilt parity");
    assert!(
        handle.meta.replacements.is_empty(),
        "a completed replace must leave no ReplacementMeta rows, got {:?}",
        handle.meta.replacements
    );
    assert!(
        handle
            .meta
            .members
            .iter()
            .all(|m| m.state == MemberState::Ok),
        "all members must assemble Ok after the completed replace, got {:?}",
        handle.meta.members
    );
    handle.stop().expect("final clean stop");
}

/// Group 1, DATA-member leg — non-degraded restart refusal after mid-rebuild
/// crash (default boot requires all data disks present without `--allow-degraded`).
///
/// Same choreography with d1 (a DATA member) as the victim: `fail d1`,
/// `replace d1`, `kill -9` mid-rebuild. Then a restart with the ORIGINAL
/// devices FAILS: the completing commit never ran, so d1 is still a Failed
/// data member and discovery refuses to assemble ("replace the failed data
/// disk before starting"). The crashed `ReplacementMeta` row is still on disk
/// (an offline scan sees it), so the operator CAN re-run replace after a
/// start — but they cannot start with the original devices first. The other
/// escape (offline `remove` of the failed data member, which changes N and
/// forces a full parity resync — the data-loss trap) is already pinned
/// end-to-end by `pool_cli_conformance::remove_end_to_end`, so it is not
/// duplicated here.
#[test]
#[ignore]
fn array_kill9_mid_data_rebuild_traps_restart() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 256], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let spare = rig.make_spare(1).expect("data spare for d1");

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    // ---- Phase 1: real daemon, crash it mid data-rebuild -------------------
    let dev_ids: Vec<i32> = {
        let daemon = DaemonChild::spawn(
            &binary,
            &rig.device_paths(),
            rig.run_dir(),
            &var_dir,
            rig.control_socket(),
            2,
        )
        .expect("spawn daemon");
        let sock = rig.control_socket();
        wait_for_ping(sock, Duration::from_secs(30)).expect("daemon answered ping");

        admin_plan_exec(sock, PlanAction::DiskFail { disk: "d1".into() }).expect("fail d1");
        admin_plan_exec(
            sock,
            PlanAction::DiskReplace {
                disk: "d1".into(),
                new_dev: spare.to_string_lossy().into_owned(),
            },
        )
        .expect("replace d1 accepted");

        match wait_rebuild_in_flight(sock, Duration::from_secs(60)).expect("observe rebuild") {
            RebuildWindow::InFlight => {}
            RebuildWindow::AlreadyDone => {
                log::warn!(
                    "data rebuild completed before the kill window opened; \
                     skipping the crash-trap assertions (flake budget)"
                );
                return;
            }
        }

        let dev_ids: Vec<i32> = daemon
            .vdev_paths
            .iter()
            .filter_map(|p| dev_id_from_path(p))
            .collect();
        let mut daemon = daemon;
        daemon.kill9().expect("kill daemon mid-rebuild");
        dev_ids
    };
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // Crash-visibility contract: the interrupted replacement row is durably on
    // disk. The `rig.start()` below cannot return a handle (it bails on the
    // failed data member), so read the merged config offline. `open_pool` does
    // the same highest-seqno mirror merge discovery does — a plain per-disk
    // scan is unreliable here, since d1 was dropped from the config fan-out
    // before the fail/replace commits and still holds a stale doc.
    let lp = ferraid_control::admin::pool_admin::open_pool_in(
        "rig",
        &rig.device_paths(),
        Some(&rig.host_config_dir),
    )
    .expect("offline open of the crashed pool");
    assert!(
        lp.meta
            .replacements
            .iter()
            .any(|r| r.role == MemberRole::Data),
        "the interrupted DATA replacement must be recorded on disk: {:?}",
        lp.meta.replacements
    );
    // Release `LocatedPool._locks` exclusive member `flock`s before `rig.start()`
    // re-opens the same devices.
    drop(lp);

    // ---- Phase 2: restart with the ORIGINAL devices must FAIL --------------
    // (`ArrayHandle` is not `Debug`, so map the Ok away before `expect_err`.)
    let err = rig
        .start()
        .map(|_| ())
        .expect_err("assembly with a crashed-mid-rebuild failed data member must be refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("is marked failed") && msg.contains("--allow-degraded"),
        "the trap must name the failed-data-disk refusal, got: {msg}"
    );
}

// ===========================================================================
// Group 2 (#7): missing-member assembly.
// ===========================================================================

/// Group 2(a): a missing OK member is a hard error. Stop a healthy pool and
/// re-assemble with one device path omitted → the refusal names the missing
/// member; the original device set still starts fine afterwards.
#[test]
#[ignore]
fn array_missing_ok_member_rejected() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    // First start runs the initial parity sync; clean stop so the re-assembly
    // below is a clean one (the missing-member refusal is what we test, not
    // recovery).
    rig.start()
        .expect("start #1")
        .stop()
        .expect("clean stop #1");

    // Assemble with d1 (an OK data member) omitted → hard error.
    let without_d1 = vec![rig.data_paths[0].clone(), rig.parity_paths[0].clone()];
    let err = rig
        .start_with_devices(&without_d1)
        .map(|_| ())
        .expect_err("assembly without an ok member must be refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("missing") && msg.contains("d1"),
        "the refusal must name the missing member d1, got: {msg}"
    );

    // The full device set still assembles cleanly.
    let handle = rig.start().expect("restart with the full set");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    handle.stop().expect("clean stop #2");
}

const G2_MARK_OFF: u64 = 4 * 1024 * 1024; // 4 MiB (granule-aligned, region 0)
const G2_MARK_LEN: usize = 128 * 1024; // 128 KiB (2 granules)

/// Group 2(b): a missing FAILED parity member is served by an inert stand-in
/// (`discovery::make_standin` — otherwise zero runtime coverage; its sole
/// caller is discovery).
///
/// Two parity members (d0, d1, p0, p1). Fail p1, clean stop, then re-assemble
/// WITHOUT p1's path: discovery attaches a sparse stand-in for the missing
/// failed parity slot and the coordinator fails that member before recovery.
/// With the stand-in in place:
///   - status shows p1 failed with an empty dev path,
///   - a guest write still acks (a marker written through a vdev),
///   - reads verify (scrub is skipped — it requires an all-healthy array),
///   - `replace p1` onto a FRESH device rebuilds the absent member to healthy,
///   - the marker survived, and
///   - a restart on the full new device set is clean.
#[test]
#[ignore]
fn array_missing_failed_parity_standin() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 2).expect("create rig (2 data + 2 parity)");
    let marker: Vec<u8> = (0..G2_MARK_LEN).map(|i| (i as u8) ^ 0x71).collect();

    // ---- Phase 1: fail p1, clean stop --------------------------------------
    {
        let handle = rig.start().expect("start #1");
        handle.fail("p1").expect("fail p1");
        handle.stop().expect("clean stop #1");
    }

    // ---- Phase 2: assemble WITHOUT p1 → the stand-in path fires ------------
    let without_p1 = vec![
        rig.data_paths[0].clone(),
        rig.data_paths[1].clone(),
        rig.parity_paths[0].clone(),
    ];
    {
        let handle = rig
            .start_with_devices(&without_p1)
            .expect("assemble with a missing FAILED parity member (stand-in)");

        // Status shows p1 failed with no attached device (the stand-in has an
        // empty recorded path).
        let snap = handle.status().expect("status with stand-in");
        let p1 = snap
            .members
            .iter()
            .find(|m| m.name == "p1")
            .expect("p1 in config");
        assert_eq!(p1.state, MemberState::Failed, "p1 must be Failed");
        assert!(
            p1.dev_path.is_empty(),
            "a stand-in parity member must have no recorded device path, got {:?}",
            p1.dev_path
        );
        let p1_health = snap
            .members
            .iter()
            .find(|m| m.dref == DiskRef::Parity(1))
            .map(|m| m.health);
        assert_eq!(
            p1_health,
            Some(DiskHealth::Failed),
            "p1's RAM health must be Failed (failed before recovery), got {p1_health:?}"
        );

        // Guest writes still ack with one parity down (P-1 parity survives):
        // write a durable marker through vdev0 and read it back.
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        write_durable_marker(&vdev0, G2_MARK_OFF, &marker).expect("guest write acks with stand-in");
        assert_eq!(
            read_marker_flushed(&vdev0, G2_MARK_OFF, G2_MARK_LEN).expect("read back marker"),
            marker,
            "reads must verify the marker while a parity member is a stand-in"
        );

        // ---- Phase 3: replace the ABSENT p1 onto a fresh device ------------
        let spare = spare_like(&rig.parity_paths[1], "spare_p1.img").expect("parity spare for p1");
        handle
            .replace("p1", &spare)
            .expect("replace absent p1 accepted");
        let summary = handle
            .wait_rebuild()
            .expect("rebuild of absent p1 completes");
        assert!(
            summary.error.is_none(),
            "rebuild must succeed, got {summary:?}"
        );
        let snap = handle.status().expect("status after replace");
        assert!(
            snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
            "all members must be healthy after replacing the stand-in, got {:?}",
            snap.members
        );
        // A scrub is now legal (all-healthy) and must complete clean.
        let scrub = handle.scrub().expect("scrub after replace");
        assert!(
            scrub.scrub_report().unwrap().progress.total > 0,
            "scrub covered no granules"
        );
        assert_eq!(
            read_marker_flushed(&vdev0, G2_MARK_OFF, G2_MARK_LEN)
                .expect("read marker after replace"),
            marker,
            "the marker must survive the stand-in replace + rebuild"
        );
        handle.stop().expect("clean stop #2");
    }

    // ---- Phase 4: restart on the full NEW device set is clean --------------
    let full = vec![
        rig.data_paths[0].clone(),
        rig.data_paths[1].clone(),
        rig.parity_paths[0].clone(),
        rig.parity_paths[1].parent().unwrap().join("spare_p1.img"),
    ];
    let handle = rig
        .start_with_devices(&full)
        .expect("restart on the full new set");
    assert!(
        handle.was_clean,
        "a clean-stopped fully-healed array must recover clean"
    );
    assert!(
        handle.meta.replacements.is_empty(),
        "no ReplacementMeta rows may survive the completed replace, got {:?}",
        handle.meta.replacements
    );
    assert_eq!(
        read_marker_flushed(&handle.vdevs()[0].bdev_path, G2_MARK_OFF, G2_MARK_LEN)
            .expect("read marker after final restart"),
        marker,
        "the marker must survive the final clean restart"
    );
    handle.stop().expect("final clean stop");
}

/// SHA-256 of an entire backing file (streamed, so a sparse multi-hundred-MiB
/// file costs little). Used to prove a rejected replace wrote nothing.
fn file_sha256(path: &Path) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut f = File::open(path).expect("open backing file for hashing");
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).expect("read backing file for hashing");
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    hasher.finalize().into()
}

/// Read `path` in chunks and assert every byte is zero. Spares are created as
/// sparse all-zero files; any non-zero byte means the daemon durably touched
/// the device (e.g. stamped an anchor) despite rejecting the replace.
fn assert_file_all_zero(path: &Path) {
    let mut f = File::open(path).expect("open spare for zero check");
    let mut buf = vec![0u8; 1 << 20];
    let mut off: u64 = 0;
    loop {
        let n = f.read(&mut buf).expect("read spare");
        if n == 0 {
            break;
        }
        if let Some(i) = buf[..n].iter().position(|&b| b != 0) {
            panic!(
                "spare {} has a non-zero byte at offset {} — a rejected replace must write \
                 nothing to it",
                path.display(),
                off + i as u64
            );
        }
        off += n as u64;
    }
}

/// Poll status until member `disk`'s rebuild has fully retired, or time out.
///
/// "Fully retired" = health `Healthy` AND the in-flight `rebuild` progress
/// cleared. Keying on health alone races the outcome record: the core flips a
/// member `Healthy` the instant the rebuild finishes, but `finish_job` records
/// the completed rebuild (and only THEN clears the `rebuild` progress) a moment
/// later. Under heavy concurrent load that window is wide enough that a caller
/// reading `last_job(OpKind::Rebuild)` right after a health-only wait can find
/// it still absent. Since `finish_job` records the outcome BEFORE clearing
/// progress, waiting for `rebuild.is_none()` guarantees the outcome is populated.
fn wait_rebuild_done(handle: &ArrayHandle, disk: DiskRef, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        let snap = handle.status().context("status during rebuild")?;
        let health = snap
            .members
            .iter()
            .find(|m| m.dref == disk)
            .map(|m| m.health);
        if health == Some(DiskHealth::Healthy) && snap.op(OpKind::Rebuild).is_none() {
            return Ok(());
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "rebuild of {disk:?} did not finish in time (health={health:?}, rebuild={:?})",
            snap.op(OpKind::Rebuild)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

// ---------------------------------------------------------------------------
// Child-daemon helpers (used only by array_unclean_restart_recovers)
// ---------------------------------------------------------------------------

/// A running `ferraid up --foreground` child, plus the vdev block-device paths
/// parsed from its stdout. `Drop` kills and reaps the child and tears down any
/// quiesced ublk devices so a panicking test never leaks the daemon.
struct DaemonChild {
    child: Child,
    vdev_paths: Vec<String>,
    run_dir: PathBuf,
    socket_path: PathBuf,
}

impl DaemonChild {
    /// Spawn `binary up rig --foreground --run-dir <run_dir> --host-config-dir <var_dir>/pools --device <p>...`
    /// and wait (bounded) until it prints `num_vdevs` vdev lines on stdout.
    fn spawn(
        binary: &Path,
        devices: &[PathBuf],
        run_dir: &Path,
        var_dir: &Path,
        socket: &Path,
        num_vdevs: usize,
    ) -> Result<Self> {
        let host_config_dir = var_dir.join("pools");
        let mut cmd = Command::new(binary);
        cmd.arg("up")
            .arg("rig")
            .arg("--foreground")
            .arg("--run-dir")
            .arg(run_dir)
            .arg("--host-config-dir")
            .arg(&host_config_dir);
        for d in devices {
            cmd.arg("--device").arg(d);
        }
        let mut child = cmd
            .env("FERRAID_VAR_DIR", var_dir)
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn daemon {}", binary.display()))?;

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
                if let Some(p) = parse_vdev_path(&line) {
                    let _ = tx.send(p);
                }
            }
        });

        let mut vdev_paths = Vec::with_capacity(num_vdevs);
        let deadline = Instant::now() + Duration::from_secs(60);
        while vdev_paths.len() < num_vdevs {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .context("timed out waiting for daemon to report vdevs")?;
            match rx.recv_timeout(remaining) {
                Ok(p) => vdev_paths.push(p),
                Err(_) => anyhow::bail!(
                    "daemon did not report {num_vdevs} vdevs in time (got {})",
                    vdev_paths.len()
                ),
            }
        }
        Ok(Self {
            child,
            vdev_paths,
            run_dir: run_dir.to_path_buf(),
            socket_path: socket.to_path_buf(),
        })
    }

    /// SIGKILL the child, reap it, and tear down any quiesced ublk devices left
    /// by `UBLK_F_USER_RECOVERY` so in-process restart tests start cleanly.
    fn kill9(&mut self) -> Result<()> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
        Ok(())
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn cleanup_quiesced_in_run_dir(run_dir: &Path) {
    if let Ok(entries) = ferraid_datapath::disk::pool_lock::scan_runtime_pools(run_dir) {
        for (dir, _) in entries {
            let upath = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
            if let Ok(Some(table)) = ferraid_datapath::disk::pool_lock::read_ublk_table(&upath) {
                let _ = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(&table);
                let _ = ferraid_datapath::disk::pool_lock::remove_ublk_table(&upath);
            }
        }
    }
}

/// Extract the first `/dev/ublkbN` token from a daemon stdout line, if any.
fn parse_vdev_path(line: &str) -> Option<String> {
    let idx = line.find("/dev/ublkb")?;
    let rest = &line[idx..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// Parse the numeric device id out of a `/dev/ublkbN` path.
fn dev_id_from_path(path: &str) -> Option<i32> {
    path.strip_prefix("/dev/ublkb")?.parse().ok()
}

/// Locate the built `ferraid` binary. `cargo test -p ferraid-test` does not
/// build ferraidd's *bin* target (only its lib), so fall back to building it
/// into an isolated target dir.
fn ferraid_binary() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("FERRAID_BIN")
        && !p.is_empty()
    {
        let path = PathBuf::from(p);
        anyhow::ensure!(
            path.is_file(),
            "FERRAID_BIN points to missing binary: {}",
            path.display()
        );
        return Ok(path);
    }
    let exe = std::env::current_exe().context("current_exe")?;
    // target/<profile>/deps/<test-exe> or target/<profile>/build/<pkg>/<hash>/out/<test-exe>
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
            if anc.file_name().and_then(|n| n.to_str()) == Some("build") {
                if let Some(target_bin) = anc.parent().map(|d| d.join("ferraid"))
                    && target_bin.exists()
                {
                    return Ok(target_bin);
                }
                break;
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

/// Best-effort: wait for the given `/dev/ublkbN` nodes to disappear after the
/// owning daemon was killed (the kernel deletes them since no recovery flag is
/// set). Logs a warning if any linger — a leak, but not fatal to assertions.
fn wait_devices_gone(dev_ids: &[i32], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let lingering: Vec<i32> = dev_ids
            .iter()
            .copied()
            .filter(|id| Path::new(&format!("/dev/ublkb{id}")).exists())
            .collect();
        if lingering.is_empty() {
            return;
        }
        if Instant::now() >= deadline {
            log::warn!(
                "ublk devices still present after daemon kill: {lingering:?} \
                 (kernel auto-teardown did not complete in time)"
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
