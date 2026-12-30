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
//! except [`array_unclean_restart_recovers`], which spawns the real `ferraid`
//! daemon binary so it can be `kill -9`ed for an honest crash-recovery test.
//!
//! Cleanup discipline: in-process arrays tear their ublk devices down via
//! `ArrayHandle::{stop, drop}`; mounts are RAII `MountGuard`s that unmount on
//! drop; the crash test relies on the kernel deleting a vdev when its server
//! process dies (no `UBLK_F_USER_RECOVERY`), and additionally waits for the
//! device nodes to vanish. A leaked device would break later tests, so every
//! failure path drops through a guard.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::control::ipc;
use ferraid_control::test_support::AttachedSet;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::checkpoints::TaskKind;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::MemberState;
use ferraid_datapath::disk::checkpoints::{checkpoints_path, read_checkpoints};
use ferraid_datapath::disk::host_config::effective_intent_dir;
use ferraid_proto::rpc::{PlanAction, RpcRequest, RpcResponse};
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{ArrayRig, create_sized_file};
use ferraid_test::fs::{self, FsType};
use ferraid_test::harness::{
    DaemonChild, DaemonOpts, dev_id_from_path, read_marker_flushed, rpc_status, wait_devices_gone,
    wait_for_ping, wait_rebuild_done, write_marker,
};
use ferraid_test::workload::{self, WorkloadConfig};

use ferraid_test::harness::{self, admin_plan_exec, ferraid_binary, make_spare_like as spare_like};

/// Format XFS on `dev`, mount it, run the randomized workload, then unmount.
/// The `MountGuard` unmounts even if the workload panics.
fn exercise_vdev(dev: &Path, wl: &WorkloadConfig) -> Result<()> {
    workload::exercise_vdev(dev, wl)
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
        let p1 = gpt
            .find_unique_by_type(&ferraid_datapath::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID_BYTES)
            .expect("data payload partition on ejected data disk");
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

/// End-to-end real crash recovery: spawn the `ferraid` daemon binary, write +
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

    const MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (4 KiB-aligned)
    const MARK_LEN: usize = 1024 * 1024; // 1 MiB
    let marker: Vec<u8> = (0..MARK_LEN).map(|i| (i as u8) ^ 0x5A).collect();

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    // Phase 1: run the real daemon and crash it.
    let host_config_dir = var_dir.join("pools");
    let mut daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(rig.control_socket().to_path_buf()),
        require_online: false,
        require_socket: false,
        timeout: Duration::from_secs(60),
        ..DaemonOpts::new(
            &binary,
            "rig",
            Some(rig.scan_dir()),
            rig.run_dir(),
            &host_config_dir,
            2,
        )
    })
    .expect("spawn daemon");
    let dev_ids: Vec<i32> = daemon
        .vdev_paths
        .iter()
        .filter_map(dev_id_from_path)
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
    daemon.kill9();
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
/// `rebuild.state`).
#[test]
#[ignore]
fn array_replace_healthy_member_rejected() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let spare = rig.make_spare(1).expect("make spare");
    {
        let handle = rig.start().expect("start #1");
        let err = handle
            .replace("data-1", &spare)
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
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    let rstate_path = checkpoints_path(&intent_dir, &rig.array_guid.to_hex());
    assert!(
        read_checkpoints(&rstate_path)
            .expect("read checkpoints.state")
            .is_none(),
        "a rejected replace must leave no checkpoints.state"
    );
    let handle = rig.start().expect("restart after rejected replace");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    handle.stop().expect("clean stop #2");
}

/// A second replace issued while a rebuild runs must be rejected cleanly by
/// the at-most-one guard — without disturbing the in-flight rebuild or
/// touching the second spare — and the accepted replace must be visible as
/// rebuild progress from the instant its acceptance reply arrives. The
/// completed rebuild records a success outcome, and a restart onto the new
/// member set sees no dangling rebuild checkpoint.
#[test]
#[ignore]
fn array_replace_while_rebuilding_rejected() {
    env_logger::try_init().ok();

    // d1 is 256 MiB so its rebuild (256 MiB of real IO) comfortably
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
    handle.fail("data-1").expect("fail d1");
    handle
        .replace("data-1", &spare1)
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
        .replace("data-1", &spare2)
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
        last.ok(),
        "the completed rebuild's outcome must be a success, got {last:?}"
    );
    handle.stop().expect("clean stop");

    // The rejected second spare was never written.
    assert_file_all_zero(&spare2);

    // Restart onto the post-replace member set (d0, spare1, p0): a completed
    // replacement — even one preceded by a rejected attempt — leaves no
    // active checkpoint entries behind.
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    assert_no_checkpoints(
        &checkpoints_path(&intent_dir, &rig.array_guid.to_hex()),
        "completed replace",
    );
    let attached = AttachedSet::new(&[&rig.data_paths[0], &spare1, &rig.parity_paths[0]]);
    let handle = rig
        .start_with_scan(attached.scan())
        .expect("restart onto the rebuilt spare");
    assert!(
        handle
            .meta
            .members
            .iter()
            .all(|m| m.state == MemberState::Ok),
        "all members must assemble Ok after replace, got {:?}",
        handle.meta.members
    );
    handle.stop().expect("clean stop #2");
}

/// `reattach` — the bad-cable verb: rebuild a FAILED member onto its OWN
/// recorded device, no explicit spare. Under the hood it is a self-replace,
/// so it must inherit the whole replace contract: acceptance visible as
/// rebuild progress, a recorded success outcome, all-healthy at the end, and
/// no dangling `rebuild.state` (or failed state) after a restart.
#[test]
#[ignore]
fn array_reattach_failed_member() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    {
        let handle = rig.start().expect("start");
        handle.fail("data-1").expect("fail d1");
        handle.reattach("data-1").expect("reattach accepted");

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
            last.ok(),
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
            "scrub covered no bytes"
        );
        handle.stop().expect("clean stop");
    }

    // Restart on the SAME device list: the reattached member (fresh GUID,
    // same path) assembles Ok, with no active checkpoint entries left behind.
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    assert_no_checkpoints(
        &checkpoints_path(&intent_dir, &rig.array_guid.to_hex()),
        "completed reattach",
    );
    let handle = rig.start().expect("restart after reattach");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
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
        .reattach("data-1")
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
        handle.fail("data-1").expect("fail d1 in pool A");
        // Same size as A's data-1, so health + geometry pre-validation both pass
        // and the request reaches the foreign-metadata guard rather than a size error.
        let err = handle
            .replace("data-1", &foreign)
            .expect_err("replace with a foreign pool's member must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("contains existing Ferraid member metadata"),
            "refusal must name the foreign metadata: {msg}"
        );
        assert!(
            msg.contains(&rig_b.array_guid.to_string()),
            "refusal must name the foreign pool's array GUID: {msg}"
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
// Group 1 (#6): kill -9 mid-rebuild → off-array rebuild.state crash-visibility.
//
// These drive the crash-safety path for rebuild checkpoints: starting a
// rebuild writes `<intent_dir>/<pool_id>/rebuild.state` (`clean_pause = false`),
// so a daemon that dies mid-rebuild leaves the interrupted rebuild
// checkpoint discoverable next to the failed member. They spawn the
// REAL `ferraid` binary (so it can be `kill -9`ed) and then re-assemble
// in-process.
// ===========================================================================

/// Poll the daemon's `Status` until the in-flight `op_kind` is seen with a
/// cursor past 0. Fails closed if the job completes before observation.
fn wait_rebuild_in_flight(sock: &Path, op_kind: OpKind, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        let info = rpc_status(sock).context("status during rebuild")?;
        match info.status.op(op_kind) {
            Some(rb) if rb.progress().cursor > 0 => return Ok(()),
            Some(_) => {} // accepted, no bytes rebuilt yet — keep polling
            None => {
                if let Some(last) = info.status.last_job(op_kind) {
                    if last.ok() {
                        anyhow::bail!(
                            "{op_kind:?} completed before mid-flight kill window was observed"
                        );
                    }
                    anyhow::bail!(
                        "{op_kind:?} ended before mid-flight kill window was observed: {last:?}"
                    );
                }
            }
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "{op_kind:?} never observed in flight (nor completed) within the window"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

const G1_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (4 KiB-aligned, region 0)
const G1_MARK_LEN: usize = 256 * 1024; // 256 KiB

/// Group 1, parity leg. The choreographed crash-safety path, end to end:
///
/// 1. Real daemon: durable marker through vdev0, `fail p0` (recoverable
///    parity), `replace p0` onto a spare, poll until the parity rebuild is
///    observed in flight, `kill -9`.
/// 2. Off-array `rebuild.state` records the interrupted parity rebuild
///    (`clean_pause == false`); in-process re-assembly with the ORIGINAL device
///    list sees `p0` still Failed.
/// 3. Re-run `replace` with a FRESH spare → rebuild completes → scrub clean →
///    the marker survived → `rebuild.state` is removed and restart is Ok.
///
/// d1 is 1024 MiB (sparse-backed) so the parity cover (and thus the parity
/// rebuild) is wide enough that the poll reliably catches it mid-flight.
#[test]
#[ignore]
fn array_kill9_mid_parity_rebuild_recovers() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    // Keep the loop-backed dm-delay spare file outside `rig.scan_dir()` so the
    // backing file never collides with `/dev/mapper/rb_par_delay` in union scan.
    let dm_backing_dir = tempfile::Builder::new()
        .prefix("ferraid-dm-sp-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("create dm spare dir");
    let spare1 = dm_backing_dir.path().join("spare_p0_a.img");
    create_sized_file(
        &spare1,
        std::fs::metadata(&rig.parity_paths[0]).unwrap().len(),
    )
    .expect("parity spare #1");
    let l_sp1 = harness::LoopDev::attach_raw(&spare1).expect("attach delayed spare loop");
    let sp1_sectors = harness::blockdev_getsz(l_sp1.path()).expect("getsz spare1");
    let dm_sp1 = harness::DmDevice::delay(
        &harness::unique_name("rb_par_delay"),
        l_sp1.path(),
        sp1_sectors,
        0,
        5,
    )
    .expect("create dm-delay spare1");
    let marker: Vec<u8> = (0..G1_MARK_LEN).map(|i| (i as u8) ^ 0x3C).collect();

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let host_config_dir = var_dir.join("pools");

    // ---- Phase 1: real daemon, crash it mid-rebuild ------------------------
    let dev_ids: Vec<i32> = {
        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            fallback_socket: Some(rig.control_socket().to_path_buf()),
            require_online: false,
            require_socket: false,
            timeout: Duration::from_secs(60),
            ..DaemonOpts::new(
                &binary,
                "rig",
                Some(rig.scan_dir()),
                rig.run_dir(),
                &host_config_dir,
                2,
            )
        })
        .expect("spawn daemon");
        let sock = rig.control_socket();
        wait_for_ping(sock, Duration::from_secs(30)).expect("daemon answered ping");

        // Durable marker straight through vdev0 (data disk d0). It must survive
        // the crash + recovery + the whole re-replace below.
        write_marker(Path::new(&daemon.vdev_paths[0]), G1_MARK_OFF, &marker)
            .expect("write marker through vdev0");

        // Fail p0 (parity — the recoverable flavor: the array keeps serving),
        // then replace it. The Replace RPC returns on ACCEPTANCE (`rebuild.state`
        // is already persisted off-array), while the rebuild runs in the background.
        admin_plan_exec(
            sock,
            PlanAction::DiskFail {
                disk: "parity-0".into(),
            },
        )
        .expect("fail p0");
        admin_plan_exec(
            sock,
            PlanAction::DiskReplace {
                disk: "parity-0".into(),
                new_dev: dm_sp1.path().to_string_lossy().into_owned(),
            },
        )
        .expect("replace p0 accepted");

        wait_rebuild_in_flight(sock, OpKind::SyncParity, Duration::from_secs(60))
            .expect("observe parity rebuild in flight");

        let dev_ids: Vec<i32> = daemon
            .vdev_paths
            .iter()
            .filter_map(dev_id_from_path)
            .collect();
        // Explicit kill -9 via the child; Drop would also do it, but we need
        // the devices gone before the in-process restart below.
        let mut daemon = daemon;
        daemon.kill9();
        dev_ids
    };
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // ---- Phase 2: off-array checkpoints.state + in-process re-assembly ----
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    let rstate_path = checkpoints_path(&intent_dir, &rig.array_guid.to_hex());
    let crashed_doc = read_checkpoints(&rstate_path)
        .expect("read checkpoints.state after kill -9")
        .expect(
            "crash-visibility contract: checkpoints.state must exist after kill -9 mid-rebuild",
        );
    assert_eq!(crashed_doc.entries.len(), 1);
    let crashed_rs = &crashed_doc.entries[0];
    assert_eq!(
        crashed_rs.task_kind,
        TaskKind::ReplaceParity,
        "the surviving checkpoints.state must record the parity leg: {crashed_rs:?}"
    );
    assert!(
        !crashed_rs.clean_pause,
        "unclean kill -9 must leave clean_pause=false: {crashed_rs:?}"
    );
    let handle = rig.start().expect("in-process restart after crash");
    let p0 = handle
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .expect("parity-0 in config");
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
        .replace("parity-0", &spare2)
        .expect("re-run replace accepted");
    let summary = handle.wait_rebuild().expect("re-run rebuild completes");
    assert!(
        summary.ok(),
        "the re-run rebuild must succeed, got {summary:?}"
    );
    // All members healthy now; a scrub must complete (freshly-rebuilt parity
    // is consistent with the data).
    let scrub = handle.scrub().expect("scrub after re-replace");
    let rep = scrub.scrub_report().unwrap();
    assert!(rep.progress.total > 0, "scrub covered no bytes");
    assert_eq!(
        rep.repaired_parity, 0,
        "re-replaced parity must scrub clean"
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
    // replacement fully retired: no active checkpoint entries remain.
    assert_no_checkpoints(&rstate_path, "completed replace");
    let attached = AttachedSet::new(&[&rig.data_paths[0], &rig.data_paths[1], &spare2]);
    let handle = rig
        .start_with_scan(attached.scan())
        .expect("restart onto the rebuilt parity");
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

/// Group 1, DATA-member leg — non-degraded restart succeeds cleanly after a
/// mid-rebuild crash when `data-1` is already durably committed `MemberState::Failed`
/// (matching the parity leg so `ferraid@.service` / `UBLK_F_USER_RECOVERY` does
/// not crash-loop), while omitting a healthy `MemberState::Ok` data disk without
/// `--allow-missing-disks` is still refused.
#[test]
#[ignore]
fn array_kill9_mid_data_rebuild_traps_restart() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    // Keep the loop-backed dm-delay spare file outside `rig.scan_dir()` so it
    // does not collide with `dm_sp` or auto-resume in Phase 2.
    let dm_backing_dir = tempfile::Builder::new()
        .prefix("ferraid-dm-sp-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("create dm spare dir");
    let spare = dm_backing_dir.path().join("spare_data1.img");
    create_sized_file(&spare, std::fs::metadata(&rig.data_paths[1]).unwrap().len())
        .expect("data spare for d1");
    let l_sp = harness::LoopDev::attach_raw(&spare).expect("attach delayed data spare loop");
    let sp_sectors = harness::blockdev_getsz(l_sp.path()).expect("getsz data spare");
    let dm_sp = harness::DmDevice::delay(
        &harness::unique_name("rb_data_delay"),
        l_sp.path(),
        sp_sectors,
        0,
        5,
    )
    .expect("create dm-delay data spare");

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let host_config_dir = var_dir.join("pools");

    // ---- Phase 1: real daemon, crash it mid data-rebuild -------------------
    let dev_ids: Vec<i32> = {
        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            fallback_socket: Some(rig.control_socket().to_path_buf()),
            require_online: false,
            require_socket: false,
            timeout: Duration::from_secs(60),
            ..DaemonOpts::new(
                &binary,
                "rig",
                Some(rig.scan_dir()),
                rig.run_dir(),
                &host_config_dir,
                2,
            )
        })
        .expect("spawn daemon");
        let sock = rig.control_socket();
        wait_for_ping(sock, Duration::from_secs(30)).expect("daemon answered ping");

        admin_plan_exec(
            sock,
            PlanAction::DiskFail {
                disk: "data-1".into(),
            },
        )
        .expect("fail d1");
        admin_plan_exec(
            sock,
            PlanAction::DiskReplace {
                disk: "data-1".into(),
                new_dev: dm_sp.path().to_string_lossy().into_owned(),
            },
        )
        .expect("replace d1 accepted");

        wait_rebuild_in_flight(sock, OpKind::Rebuild, Duration::from_secs(60))
            .expect("observe data rebuild in flight");

        let dev_ids: Vec<i32> = daemon
            .vdev_paths
            .iter()
            .filter_map(dev_id_from_path)
            .collect();
        let mut daemon = daemon;
        daemon.kill9();
        dev_ids
    };
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // Crash-visibility contract: the interrupted rebuild.state checkpoint is
    // durably on disk, and the mirrored config shows d1 Failed.
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    let rstate_path = checkpoints_path(&intent_dir, &rig.array_guid.to_hex());
    let crashed_doc = read_checkpoints(&rstate_path)
        .expect("read checkpoints.state after kill -9")
        .expect("the interrupted DATA rebuild must be recorded in checkpoints.state");
    assert_eq!(crashed_doc.entries.len(), 1);
    let crashed_rs = &crashed_doc.entries[0];
    assert_eq!(crashed_rs.task_kind, TaskKind::RebuildData);
    assert!(!crashed_rs.clean_pause);
    let lp = ferraid_control::admin::pool_admin::open_pool_in(
        "rig",
        &rig.scan_config(),
        Some(&rig.host_config_dir),
    )
    .expect("offline open of the crashed pool");
    assert!(
        lp.meta
            .members
            .iter()
            .any(|m| m.label() == "data-1" && m.state == MemberState::Failed),
        "data-1 must remain Failed in config: {:?}",
        lp.meta.members
    );
    // Release `OfflinePool::locks` exclusive member `flock`s before `rig.start()`
    // re-opens the same devices.
    drop(lp);

    // ---- Phase 2: restart with the ORIGINAL devices (without --allow-missing-disks)
    //      MUST succeed because `data-1` is already committed Failed, keeping
    //      `data-1` held Failed and preserving `rebuild.state` on disk. --------
    let handle = rig.start().expect(
        "restart with already-committed Failed data member must succeed without --allow-missing-disks",
    );
    let d1 = handle
        .meta
        .members
        .iter()
        .find(|m| m.label() == "data-1")
        .expect("data-1 in config");
    assert_eq!(d1.state, MemberState::Failed);
    let snap = handle.status().expect("status after restart");
    let d1_health = snap
        .members
        .iter()
        .find(|m| m.dref == DiskRef::Data(1))
        .map(|m| m.health);
    assert_eq!(
        d1_health,
        Some(DiskHealth::Failed),
        "data-1 must be held Failed after crash restart, got {d1_health:?}"
    );
    assert!(
        rstate_path.exists(),
        "rebuild.state must remain intact when spare is absent on restart"
    );
    handle.stop().expect("clean stop after degraded restart");

    // ---- Phase 3: omitting healthy `MemberState::Ok` data-0 without
    //      `--allow-missing-disks` MUST still fail closed. --------------------
    let missing_ok = AttachedSet::new(&[&rig.data_paths[1], &rig.parity_paths[0]]);
    let err = rig
        .start_with_scan(missing_ok.scan())
        .map(|_| ())
        .expect_err("missing Ok data-0 without --allow-missing-disks must be refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("missing") && msg.contains("data-0") && msg.contains("--allow-missing-disks"),
        "expected missing-Ok data refusal, got: {msg}"
    );
}

/// Deterministic mid-rebuild `Pause` -> `Resume` -> `Cancel` -> fresh rebuild
/// using a 64 MiB array and a `dm-delay`-paced spare.
#[test]
#[ignore]
fn array_mid_rebuild_pause_resume_and_cancel() {
    use ferraid_proto::rpc::JobAction;
    use ferraid_proto::status::JobTerminalState;

    env_logger::try_init().ok();
    let rig = ArrayRig::create_mb(&[64, 64], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid binary");
    let dm_backing_dir = tempfile::Builder::new()
        .prefix("ferraid-dm-sp-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("create dm spare dir");
    let spare1 = dm_backing_dir.path().join("prc_sp1.img");
    create_sized_file(
        &spare1,
        std::fs::metadata(&rig.parity_paths[0]).unwrap().len(),
    )
    .expect("spare1");
    let spare2 = spare_like(&rig.parity_paths[0], "prc_sp2.img").expect("spare2");

    let l_sp = harness::LoopDev::attach_raw(&spare1).expect("attach spare1 loop");
    let sectors = harness::blockdev_getsz(l_sp.path()).expect("getsz spare1");
    let dm_sp = harness::DmDevice::delay(
        &harness::unique_name("rb_prc_delay"),
        l_sp.path(),
        sectors,
        0,
        6,
    )
    .expect("create dm-delay spare1");

    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let host_config_dir = var_dir.join("pools");
    let daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        fallback_socket: Some(rig.control_socket().to_path_buf()),
        require_online: false,
        require_socket: false,
        timeout: Duration::from_secs(60),
        ..DaemonOpts::new(
            &binary,
            "rig",
            Some(rig.scan_dir()),
            rig.run_dir(),
            &host_config_dir,
            2,
        )
    })
    .expect("spawn daemon");
    let sock = rig.control_socket();
    wait_for_ping(sock, Duration::from_secs(30)).expect("ping");

    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    let rstate_path = checkpoints_path(&intent_dir, &rig.array_guid.to_hex());

    admin_plan_exec(
        sock,
        PlanAction::DiskFail {
            disk: "parity-0".into(),
        },
    )
    .expect("fail parity-0");
    admin_plan_exec(
        sock,
        PlanAction::DiskReplace {
            disk: "parity-0".into(),
            new_dev: dm_sp.path().to_string_lossy().into_owned(),
        },
    )
    .expect("replace parity-0 onto delayed spare");

    wait_rebuild_in_flight(sock, OpKind::SyncParity, Duration::from_secs(60))
        .expect("rebuild in flight");

    // 1. Pause -> verify paused=true, cursor freezes, checkpoints.state clean_pause=true.
    match ipc::request(
        sock,
        &RpcRequest::JobControl {
            op: OpKind::SyncParity,
            action: JobAction::Pause,
        },
    )
    .expect("pause rpc")
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        other => panic!("unexpected pause reply: {other:?}"),
    }
    let pause_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let st = rpc_status(sock).expect("status while pausing");
        if let Some(op) = st.status.op(OpKind::SyncParity)
            && op.paused
        {
            break;
        }
        assert!(Instant::now() < pause_deadline, "parity sync did not pause");
        std::thread::sleep(Duration::from_millis(25));
    }
    // Allow any single in-flight batch active when Pause landed to settle before
    // asserting the paused cursor stays frozen.
    std::thread::sleep(Duration::from_millis(200));
    let paused_cursor = rpc_status(sock)
        .expect("status paused baseline")
        .status
        .op(OpKind::SyncParity)
        .map(|op| op.progress().cursor)
        .expect("parity sync still active while paused");
    std::thread::sleep(Duration::from_millis(300));
    let st_frozen = rpc_status(sock).expect("status frozen");
    if let Some(op) = st_frozen.status.op(OpKind::SyncParity) {
        assert_eq!(op.progress().cursor, paused_cursor, "paused cursor moved");
    }
    let rs_doc = read_checkpoints(&rstate_path)
        .expect("read checkpoints.state")
        .expect("checkpoints.state exists while paused");
    assert_eq!(rs_doc.entries.len(), 1);
    let rs = &rs_doc.entries[0];
    assert!(
        rs.clean_pause,
        "paused checkpoints.state must set clean_pause=true"
    );

    // 2. Resume -> verify cursor advances.
    match ipc::request(
        sock,
        &RpcRequest::JobControl {
            op: OpKind::SyncParity,
            action: JobAction::Resume,
        },
    )
    .expect("resume rpc")
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        other => panic!("unexpected resume reply: {other:?}"),
    }
    let adv_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let st = rpc_status(sock).expect("status after resume");
        match st.status.op(OpKind::SyncParity) {
            Some(op) if !op.paused && op.progress().cursor > paused_cursor => break,
            None => break,
            _ => {}
        }
        assert!(
            Instant::now() < adv_deadline,
            "resumed parity sync did not advance"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    // 3. Cancel -> JobTerminalState::Cancelled, checkpoints.state removed, member Failed.
    match ipc::request(
        sock,
        &RpcRequest::JobControl {
            op: OpKind::SyncParity,
            action: JobAction::Cancel,
        },
    )
    .expect("cancel rpc")
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        other => panic!("unexpected cancel reply: {other:?}"),
    }
    let cancelled = harness::wait_rpc_op_done(sock, OpKind::SyncParity, Duration::from_secs(30))
        .expect("cancelled job");
    assert_eq!(cancelled.terminal, JobTerminalState::Cancelled);
    assert_no_checkpoints(&rstate_path, "cancelled replace");
    let st_after_cancel = rpc_status(sock).expect("status after cancel");
    let p0_health = st_after_cancel
        .status
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .map(|m| m.health);
    assert_eq!(p0_health, Some(DiskHealth::Failed));

    // 4. Complete replacement rebuild onto fresh un-delayed spare2 + scrub clean.
    admin_plan_exec(
        sock,
        PlanAction::DiskReplace {
            disk: "parity-0".into(),
            new_dev: spare2.to_string_lossy().into_owned(),
        },
    )
    .expect("replace onto spare2");
    let done = harness::wait_rpc_op_done(sock, OpKind::SyncParity, Duration::from_secs(120))
        .expect("spare2 parity sync");
    assert_eq!(done.terminal, JobTerminalState::Succeeded);
    harness::scrub_assert_zero(sock, "after spare2 rebuild").expect("scrub after spare2 rebuild");
    daemon.stop().expect("clean stop");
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

    // Assemble with d1 (an OK data member) omitted -> hard error.
    let without_d1 = AttachedSet::new(&[&rig.data_paths[0], &rig.parity_paths[0]]);
    let err = rig
        .start_with_scan(without_d1.scan())
        .map(|_| ())
        .expect_err("assembly without an ok member must be refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("missing") && msg.contains("data-1"),
        "the refusal must name the missing member data-1, got: {msg}"
    );

    // The full device set still assembles cleanly.
    let handle = rig.start().expect("restart with the full set");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    handle.stop().expect("clean stop #2");
}

const G2_MARK_OFF: u64 = 4 * 1024 * 1024; // 4 MiB (4 KiB-aligned, region 0)
const G2_MARK_LEN: usize = 128 * 1024; // 128 KiB

/// Group 2(b): a missing FAILED parity member is represented as `dev: None`
/// (no sparse stand-in file).
///
/// Two parity members (d0, d1, p0, p1). Fail p1, clean stop, then re-assemble
/// WITHOUT p1's path: assembly keeps the missing failed parity slot absent
/// (`dev: None`) and the coordinator fails that member before recovery.
/// With the absent slot in place:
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
        handle.fail("parity-1").expect("fail parity-1");
        handle.stop().expect("clean stop #1");
    }

    // ---- Phase 2: assemble WITHOUT p1 -> the stand-in path fires -----------
    let without_p1 =
        AttachedSet::new(&[&rig.data_paths[0], &rig.data_paths[1], &rig.parity_paths[0]]);
    {
        let handle = rig
            .start_with_scan(without_p1.scan())
            .expect("assemble with a missing FAILED parity member (stand-in)");

        // Status shows p1 failed with no attached device (the stand-in has an
        // empty recorded path).
        let snap = handle.status().expect("status with stand-in");
        let p1 = snap
            .members
            .iter()
            .find(|m| m.label() == "parity-1")
            .expect("parity-1 in config");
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
        write_marker(&vdev0, G2_MARK_OFF, &marker).expect("guest write acks with stand-in");
        assert_eq!(
            read_marker_flushed(&vdev0, G2_MARK_OFF, G2_MARK_LEN).expect("read back marker"),
            marker,
            "reads must verify the marker while a parity member is a stand-in"
        );

        // ---- Phase 3: replace the ABSENT p1 onto a fresh device ------------
        let spare = spare_like(&rig.parity_paths[1], "spare_p1.img").expect("parity spare for p1");
        handle
            .replace("parity-1", &spare)
            .expect("replace absent parity-1 accepted");
        let summary = handle
            .wait_rebuild()
            .expect("rebuild of absent p1 completes");
        assert!(summary.ok(), "rebuild must succeed, got {summary:?}");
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
            "scrub covered no bytes"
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
    let spare_p1 = rig.parity_paths[1].parent().unwrap().join("spare_p1.img");
    let full = AttachedSet::new(&[
        &rig.data_paths[0],
        &rig.data_paths[1],
        &rig.parity_paths[0],
        &spare_p1,
    ]);
    let handle = rig
        .start_with_scan(full.scan())
        .expect("restart on the full new set");
    assert!(
        handle.was_clean,
        "a clean-stopped fully-healed array must recover clean"
    );
    let intent_dir = effective_intent_dir(None, Some(&rig.host_config_dir));
    assert_no_checkpoints(
        &checkpoints_path(&intent_dir, &rig.array_guid.to_hex()),
        "completed replace",
    );
    assert_eq!(
        read_marker_flushed(&handle.vdevs()[0].bdev_path, G2_MARK_OFF, G2_MARK_LEN)
            .expect("read marker after final restart"),
        marker,
        "the marker must survive the final clean restart"
    );
    handle.stop().expect("final clean stop");
}

/// Assert that `path` has no active checkpoint entries (`checkpoints.state`
/// persists for the pool lifetime with `entries: []`).
fn assert_no_checkpoints(path: &Path, context: &str) {
    let cp = read_checkpoints(path).expect("read checkpoints.state");
    assert!(
        cp.as_ref().is_none_or(|c| c.entries.is_empty()),
        "no active checkpoint entries may survive {context}: {cp:?}"
    );
}

/// SHA-256 of an entire backing file (streamed, so a sparse multi-hundred-MiB
/// file costs little). Used to prove a rejected replace wrote nothing.
fn file_sha256(path: &Path) -> [u8; 32] {
    harness::file_sha256(path).expect("hash backing file")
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
