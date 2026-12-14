//! Milestone M10 **nightly-tier** device-mapper fault-injection conformance
//! tests. These deliberately drive the array over misbehaving block devices
//! (dm-flakey EIO storms, dm-dust bad sectors) and are **timing-dependent by
//! nature**, so they live outside the CI-safe conformance set.
//!
//! Every test is `#[ignore]` and requires root + ublk_drv + device-mapper; run
//! them in the Lima VM with:
//!
//! ```text
//! just conformance-faults
//! ```
//!
//! which expands to `sudo -E cargo test -p ferraid-test -- --ignored dm_`.
//!
//! The shared correctness contract these tests assert is that a FAILED member
//! (EIO) is reconstructed exactly from survivors: under transient EIO or bad
//! sectors the array may fail a member and run degraded, but after
//! rebuild/scrub it must be self-consistent (a scrub completes) and every
//! verifiable byte on healthy/rebuilt members reads back exactly. SILENT
//! backing-store corruption of a data disk is different by design: with no
//! content hashes, data disks are always trusted, so scrub ADOPTS corrupt data
//! and rewrites parity to match (see `dm_fallback_random_corruption_scrub`).
//!
//! Cleanup discipline: every `losetup`/`dmsetup` resource is owned by an RAII
//! guard whose `Drop` tears it down (with retries) on *every* path, including
//! panics. Guards are declared so that the running array (`ArrayHandle`) drops
//! first (releasing its fds on `/dev/mapper/...`), then the dm target, then the
//! loop device, then the scratch dir — a leaked dm/loop target would break
//! later runs.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::admin::pool_create;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::DEFAULT_GRANULE_SIZE;
use ferraid_core::meta::MemberState;
use ferraid_datapath::ublk::array_target::{self, ArrayHandle};
use ferraid_test::array_rig::{
    ArrayRig, GPT_PAYLOAD_OFFSET, RIG_REGION_SIZE, data_backing_len, parity_backing_len,
};
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// One 64 KiB granule — the unit of the marker writes and corruption below.
const GRAN: u64 = DEFAULT_GRANULE_SIZE;
/// USABLE (vdev-visible) size of a data disk that must hold a real XFS
/// filesystem (xfsprogs refuses < ~300 MB). Backing files add the 64 MiB
/// tail metadata reserve on top ([`data_backing_len`]).
const FS_DISK: u64 = 400 << 20;
/// USABLE size of a small data disk exercised only at the device level (raw
/// markers / storm).
const RAW_DISK: u64 = 64 << 20;

// ---------------------------------------------------------------------------
// Test 1: dm-flakey transient-EIO storm
// ---------------------------------------------------------------------------

/// Put ONE data disk on a dm-flakey target (3 s up / 2 s down) over a loop
/// device, run a real XFS workload on the healthy vdev while hammering the
/// flakey vdev with raw writes for ~10 s, tolerating the EIO from the down
/// windows. dm-flakey returns EIO during down windows, which the health machine
/// treats as fatal (io_uring surfaces it as a non-transient error) — so the
/// flakey member getting marked `Failed` is EXPECTED and fine. The assertion is
/// about **correctness, not availability**: after the storm the healthy fs must
/// still verify, and once the disk is replaced + rebuilt (or if it survived) a
/// full scrub must complete over the whole array.
#[test]
#[ignore]
fn dm_flakey_transient_eio() {
    env_logger::try_init().ok();
    assert!(
        dm_target_available("flakey"),
        "dm-flakey target unavailable in this kernel; cannot run the EIO-storm test"
    );

    // Scratch dir drops LAST (declared first): removes backing files only after
    // the loop device is detached.
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-flakey-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let dir = scratch.path().to_path_buf();

    let d0 = dir.join("data0.img"); // healthy, XFS-backed
    let d1_backing = dir.join("data1_flakey.img"); // behind the flakey target
    let p0 = dir.join("parity0.img");
    make_sized_file(&d0, data_backing_len(FS_DISK)).expect("create data0");
    make_sized_file(&d1_backing, data_backing_len(RAW_DISK)).expect("create data1 backing");
    // Covers the max usable data len + the tail metadata reserve (intent log).
    make_sized_file(&p0, parity_backing_len(FS_DISK, RIG_REGION_SIZE)).expect("create parity0");

    // loop device (dropped 2nd-last) + dm target (dropped 3rd-last, before
    // the loop it sits on). Declared BEFORE `handle`, so `handle` (the array)
    // drops FIRST and releases its /dev/mapper fd before dmsetup remove runs.
    //
    // The device starts as a benign LINEAR pass-through: the FIRST array start
    // performs the initial parity sync (create marks every region dirty), and
    // an EIO from a flakey down-window during that sync would abort startup
    // rather than exercise the storm path. The table is swapped to flakey only
    // after the sync completed and the array stopped cleanly.
    let loopdev = LoopDev::attach(&d1_backing).expect("losetup flakey backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-flakey");
    let linear_table = format!("0 {sectors} linear {} 0", loopdev.path().display());
    let flakey = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create linear");
    let flakey_path = flakey.path();

    // Format: data disk 1 (member d1) points straight at the mapper device;
    // the identity anchors + mirrored config land through the linear table.
    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let start_opts = ferraid_datapath::coordinator::StartOptions {
        host_config_dir: Some(pools_dir.clone()),
        ..Default::default()
    };
    let devices = vec![d0.clone(), flakey_path.clone(), p0.clone()];
    pool_create::format_pool_with_options(
        "dmfault",
        &[d0.clone(), flakey_path.clone()],
        std::slice::from_ref(&p0),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool (stamp identity + format metadata)");

    // First start: run the initial parity sync over the linear table, stop.
    {
        let handle = array_target::start_array_with_options(&devices, start_opts.clone())
            .expect("start array (initial sync)");
        assert!(!handle.was_clean, "first start performs the initial sync");
        handle.stop().expect("clean stop after initial sync");
    }

    // Swap in the flakey table (3 s up / 2 s down) while nothing holds the dev.
    // Table: "0 <sectors> flakey <dev> <offset> <up_secs> <down_secs>".
    let flakey_table = format!("0 {sectors} flakey {} 0 3 2", loopdev.path().display());
    flakey
        .reload(&flakey_table)
        .expect("swap linear table for flakey");

    // Discovery reads d1's anchor + config slots through the flakey target;
    // an unlucky down-window EIO fails the whole start, so retry a little.
    let handle = start_with_retry(&devices, &start_opts, 3).expect("start array");
    let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
    assert_eq!(vdevs.len(), 2, "expected 2 vdevs");
    let dev1 = DiskRef::Data(1);

    // Run a real XFS workload on the healthy vdev0 (its own thread) WHILE the
    // main thread storms the flakey vdev1 with raw writes for ~10 s.
    let vdev0 = vdevs[0].clone();
    let outcome = std::thread::scope(|scope| {
        let wl_worker = scope.spawn(move || exercise_vdev(&vdev0, &small_workload(0x5A)));
        let outcome = storm_raw_writes(&vdevs[1], &handle, dev1, Duration::from_secs(10));
        wl_worker
            .join()
            .expect("workload thread panicked")
            .expect("healthy vdev0 workload must verify throughout the storm");
        outcome
    })
    .expect("storm");
    log::info!(
        "flakey storm: {} ok, {} eio, flakey member failed={}",
        outcome.ok,
        outcome.eio,
        outcome.failed
    );

    // Whatever happened, the flakey member is either Failed (expected) or still
    // Healthy (all writes happened to fall in up-windows). Branch accordingly.
    let failed = member_health(&handle, dev1) == Some(DiskHealth::Failed);
    if failed {
        log::info!("flakey member Failed as expected — replacing + rebuilding");
        let spare = dir.join("spare_data1.img");
        make_sized_file(&spare, data_backing_len(RAW_DISK)).expect("create spare");
        handle
            .replace("d1", &spare)
            .expect("replace failed flakey member");
        wait_rebuild_done(&handle, dev1, Duration::from_secs(180)).expect("rebuild completes");
    } else {
        log::info!("flakey member survived the storm (all writes in up-windows)");
    }

    // The headline correctness assertion: a full scrub completes after the
    // storm (repairing parity for any stripe an EIO'd write left inconsistent
    // is allowed — that is the scrub's job).
    let summary = handle
        .scrub()
        .expect("scrub must complete after the flakey storm");
    assert!(
        summary.scrub_report().unwrap().progress.total > 0,
        "scrub covered no granules"
    );
    log::info!("post-storm scrub: {summary:?}");

    handle.stop().expect("clean stop");
    // `flakey`, `loopdev`, `scratch` drop here in reverse declaration order.
}

// ---------------------------------------------------------------------------
// Test 2: dm-dust silent bad sectors (SKIPs when the module is absent)
// ---------------------------------------------------------------------------

/// Exercise the degraded read path over dm-dust bad blocks: dm-dust returns EIO
/// on marked-bad blocks, so a read of a corrupted region on the dust-backed
/// vdev must fail that member and reconstruct from parity — returning the
/// original bytes (or a clean error), NEVER wrong bytes.
///
/// dm-dust is not present in every kernel (the Lima 6.8 arm64 generic kernel
/// does not ship it, even with `linux-modules-extra` installed). When the
/// module is unavailable this test prints a clear SKIP and returns Ok; the
/// nightly silent-corruption (adoption) contract is carried by
/// [`dm_fallback_random_corruption_scrub`].
#[test]
#[ignore]
fn dm_dust_silent_bad_sectors() {
    env_logger::try_init().ok();

    if !dm_target_available("dust") {
        eprintln!(
            "SKIP dm_dust_silent_bad_sectors: dm-dust target unavailable in this kernel \
             (modprobe dm-dust failed / target not registered). The nightly \
             backing-corruption contract is covered by dm_fallback_random_corruption_scrub."
        );
        return;
    }

    // --- dm-dust is available: run the real bad-sector degraded-read test. ---
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-dust-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let dir = scratch.path().to_path_buf();

    let d0 = dir.join("data0.img");
    let d1_backing = dir.join("data1_dust.img");
    let p0 = dir.join("parity0.img");
    make_sized_file(&d0, data_backing_len(RAW_DISK)).expect("create data0");
    make_sized_file(&d1_backing, data_backing_len(RAW_DISK)).expect("create data1 backing");
    // Covers the max usable data len + the tail metadata reserve (intent log).
    make_sized_file(&p0, parity_backing_len(RAW_DISK, RIG_REGION_SIZE)).expect("create parity0");

    let loopdev = LoopDev::attach(&d1_backing).expect("losetup dust backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-dust");
    // Table: "0 <sectors> dust <dev> <write_fail_block> <blksz>"; blksz 512.
    let table = format!("0 {sectors} dust {} 0 512", loopdev.path().display());
    let dust = DmDevice::create(&dm_name, &table).expect("dmsetup create dust");
    let dust_path = dust.path();

    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let start_opts = ferraid_datapath::coordinator::StartOptions {
        host_config_dir: Some(pools_dir.clone()),
        ..Default::default()
    };
    let devices = vec![d0.clone(), dust_path.clone(), p0.clone()];
    pool_create::format_pool_with_options(
        "dmfault",
        &[d0.clone(), dust_path.clone()],
        std::slice::from_ref(&p0),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool");

    let mark = marker(0x33);
    let off = 8 * 1024 * 1024; // granule-aligned, region 0

    // Phase 1: write a durable marker to the dust-backed vdev; clean stop so
    // the marker's parity contribution is durable (reconstruction relies on
    // parity alone — there are no content hashes).
    {
        let handle =
            array_target::start_array_with_options(&devices, start_opts.clone()).expect("start #1");
        let vdev1 = handle.vdevs()[1].bdev_path.clone();
        write_marker(&vdev1, off, &mark).expect("write marker to dust vdev");
        handle.stop().expect("clean stop #1");
    }

    // Mark the marker's sectors bad on the dust target and enable failures, so
    // the next read of that region returns EIO from the underlying device.
    // Under MetadataMode::Gpt, Partition 1 begins at 1 MiB (sector 2048).
    let block = (GPT_PAYLOAD_OFFSET + off) / 512; // 512-byte dust blocks
    for i in 0..(mark.len() as u64 / 512) {
        dust.message(&format!("addbadblock {}", block + i))
            .expect("dmsetup message addbadblock");
    }
    dust.message("enable").expect("dmsetup message enable");

    // Phase 2: restart and read the marker region back through the array. The
    // dust EIO fails the member; the coordinator reconstructs from parity. The
    // returned bytes must equal the original marker (never wrong bytes).
    let handle = array_target::start_array_with_options(&devices, start_opts).expect("start #2");
    let vdev1 = handle.vdevs()[1].bdev_path.clone();
    let dev1 = DiskRef::Data(1);
    flush_bufs(&vdev1).expect("flushbufs dust vdev");

    match read_dev(&vdev1, off, mark.len()) {
        Ok(got) => assert_eq!(
            got, mark,
            "dust-backed vdev must reconstruct the original marker, never wrong bytes"
        ),
        Err(e) => log::info!("dust read returned a clean error (acceptable): {e:#}"),
    }

    // Reading the bad sectors fails d1 cleanly, and the coordinator refuses
    // scrub on a degraded array. Verify d1 failed, replace/rebuild it onto a
    // clean spare, wait until healthy, then run a full scrub (matching
    // `dm_flakey_transient_eio`).
    assert_eq!(
        member_health(&handle, dev1),
        Some(DiskHealth::Failed),
        "reading dm-dust bad sectors must fail d1"
    );
    let spare = dir.join("spare_data1.img");
    make_sized_file(&spare, data_backing_len(RAW_DISK)).expect("create spare");
    handle
        .replace("d1", &spare)
        .expect("replace failed dust member");
    wait_rebuild_done(&handle, dev1, Duration::from_secs(180)).expect("rebuild completes");

    flush_bufs(&vdev1).expect("flushbufs rebuilt vdev");
    assert_eq!(
        read_dev(&vdev1, off, mark.len()).expect("read marker after rebuild"),
        mark,
        "rebuilt d1 must preserve the original marker"
    );

    // Array is healthy again: a full scrub must complete cleanly.
    let summary = handle
        .scrub()
        .expect("scrub must complete after replacing dust member");
    assert!(
        summary.scrub_report().unwrap().progress.total > 0,
        "scrub covered no granules"
    );
    log::info!("post-dust scrub: {summary:?}");

    handle.stop().expect("clean stop #2");
}

// ---------------------------------------------------------------------------
// Test 3: fallback random-corruption scrub (dm-dust substitute)
// ---------------------------------------------------------------------------

/// Nightly substitute for the dm-dust test on kernels without that target:
/// corrupt a data backing file directly at 3 random granule offsets while the
/// array is stopped, restart, scrub, and assert codeword consistency was
/// restored by REWRITING PARITY (`repaired_parity >= 1`) while the corrupted
/// bytes themselves REMAIN and are served as-is. The untouched XFS workload on
/// the other vdev still verifies.
///
/// Policy change: no content hashes — data disks are always trusted; silent
/// data corruption is adopted, not repaired. (Unlike dm-dust's EIO, which
/// fails the member and reconstructs from parity, silent corruption is
/// invisible to reads and becomes truth at the next scrub.)
#[test]
#[ignore]
fn dm_fallback_random_corruption_scrub() {
    env_logger::try_init().ok();

    // vdev0 (400 MiB) carries an XFS workload; vdev1 (64 MiB) takes raw markers
    // and is the disk we corrupt behind ferraid's back.
    let rig = ArrayRig::create(&[FS_DISK, RAW_DISK], 1).expect("create rig");
    let wl = small_workload(0xF0);

    // Choose 3 distinct granule-aligned offsets within vdev1.
    let n_gran = RAW_DISK / GRAN;
    let mut rng = SmallRng::seed_from_u64(0xFA11_BACC);
    let mut offs: Vec<u64> = Vec::new();
    while offs.len() < 3 {
        let g = rng.random_range(0..n_gran);
        let off = g * GRAN;
        if !offs.contains(&off) {
            offs.push(off);
        }
    }
    let marks: Vec<Vec<u8>> = (0..offs.len()).map(|i| marker(0x40 + i as u8)).collect();

    // Phase 1: XFS workload on vdev0, durable markers on vdev1, clean stop.
    {
        let handle = rig.start().expect("start #1");
        let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        exercise_vdev(&vdevs[0], &wl).expect("vdev0 workload");
        for (off, m) in offs.iter().zip(&marks) {
            write_marker(&vdevs[1], *off, m).expect("write marker to vdev1");
        }
        handle.stop().expect("clean stop #1");
    }

    // Corrupt vdev1's backing file at each marker offset (silent: parity still
    // describes the original bytes, so those stripes are now inconsistent).
    for off in &offs {
        corrupt_backing(rig.data_backing(1), GPT_PAYLOAD_OFFSET + *off, MARK_LEN)
            .expect("corrupt backing");
    }
    let expected_garbage = garbage(MARK_LEN);

    // Phase 2: restart (clean recovery), scrub, and assert the corruption was
    // ADOPTED: parity rewritten to match the corrupt data, data untouched.
    let handle = rig.start().expect("start #2");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();

    let summary = handle.scrub().expect("scrub");
    assert!(
        summary.scrub_report().unwrap().repaired_parity >= 1,
        "scrub must rewrite parity for >=1 inconsistent stripe, got {summary:?}"
    );

    // The corrupted regions do NOT read back as the original markers: reads
    // are never verified, so the adopted (garbage) bytes are served as-is.
    flush_bufs(&vdevs[1]).expect("flushbufs vdev1");
    for (off, m) in offs.iter().zip(&marks) {
        let got = read_dev(&vdevs[1], *off, MARK_LEN).expect("read vdev1 after scrub");
        assert_ne!(
            &got, m,
            "vdev1 at {off:#x} must NOT read back the original marker (data was adopted)"
        );
        assert_eq!(
            got, expected_garbage,
            "vdev1 at {off:#x} must serve the adopted (corrupted) bytes"
        );
    }

    // A second scrub finds the array consistent (parity now matches the data).
    let summary2 = handle.scrub().expect("second scrub");
    assert_eq!(
        summary2.scrub_report().unwrap().repaired_parity,
        0,
        "second scrub must find the array consistent, got {summary2:?}"
    );

    // The untouched XFS workload on the UNCORRUPTED vdev0 still verifies. (The
    // corrupted vdev1 carries no filesystem; its markers are checked raw above
    // — by design, no FS-level verification of adopted corruption can pass.)
    {
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&vdevs[0], md.path()).expect("remount vdev0");
        let n = workload::verify_workload(guard.path(), &wl).expect("verify vdev0");
        assert_eq!(n, wl.num_files, "all vdev0 files must verify after scrub");
        guard.unmount().expect("unmount vdev0");
    }

    handle.stop().expect("clean stop #2");

    // Device-level proof: the corruption REMAINS in the backing file (adopted,
    // not repaired in place).
    for off in &offs {
        assert_eq!(
            read_file_region(rig.data_backing(1), GPT_PAYLOAD_OFFSET + *off, MARK_LEN)
                .expect("read backing"),
            expected_garbage,
            "vdev1 backing at {off:#x} must still hold the corrupted (adopted) bytes"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: runtime failure is persisted across restart; reattach heals in place
// ---------------------------------------------------------------------------

/// A member that fails AT RUNTIME (real IO errors — not the admin `fail`
/// verb, which commits the config directly) must be remembered across a
/// daemon restart: the coordinator's tick reconciler commits `state: failed`
/// to the mirrored config, so the next assembly re-admits the disk as FAILED
/// — its stale content is never trusted — and `reattach` then rebuilds it
/// onto its own (healed) device. The runtime failure is induced
/// deterministically by swapping the member's dm table to the `error` target
/// (all IO fails; part of dm core, no module required).
///
/// The victim is the PARITY member: that is the case the reconciler exists
/// for (stale parity re-admitted as trusted = silent corruption), and it is
/// the only role that can complete the non-degraded restart leg — default boot
/// without `--allow-degraded` refuses to start with a failed DATA member,
/// which this test also relies on staying true elsewhere.
#[test]
#[ignore]
fn dm_error_runtime_failure_persisted_then_reattached() {
    env_logger::try_init().ok();

    // Scratch dir drops LAST (declared first).
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-dmerror-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let dir = scratch.path().to_path_buf();

    let d0 = dir.join("data0.img");
    let d1 = dir.join("data1.img");
    let p0_backing = dir.join("parity0_error.img");
    make_sized_file(&d0, data_backing_len(RAW_DISK)).expect("create data0");
    make_sized_file(&d1, data_backing_len(RAW_DISK)).expect("create data1");
    make_sized_file(&p0_backing, parity_backing_len(RAW_DISK, RIG_REGION_SIZE))
        .expect("create parity0 backing");

    // loop + dm declared before `handle`s so the array drops first.
    let loopdev = LoopDev::attach(&p0_backing).expect("losetup p0 backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-dmerror");
    let linear_table = format!("0 {sectors} linear {} 0", loopdev.path().display());
    let dmdev = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create linear");
    let dm_path = dmdev.path();

    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let start_opts = ferraid_datapath::coordinator::StartOptions {
        host_config_dir: Some(pools_dir.clone()),
        ..Default::default()
    };
    let devices = vec![d0.clone(), d1.clone(), dm_path.clone()];
    pool_create::format_pool_with_options(
        "dmerror",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&dm_path),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool");

    // First start: initial parity sync over the benign linear table, stop.
    {
        let handle = array_target::start_array_with_options(&devices, start_opts.clone())
            .expect("start (initial sync)");
        handle.stop().expect("clean stop after initial sync");
    }

    // Second start; then fail p0 AT RUNTIME: swap its table to `error` and
    // write through a data vdev. The write path touches the parity member
    // (intent-log mark and/or parity delta), whose EIO self-marks it Failed
    // — while the GUEST write still succeeds (redundancy degrades, life
    // goes on).
    let handle =
        array_target::start_array_with_options(&devices, start_opts.clone()).expect("start #2");
    let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
    let par0 = DiskRef::Parity(0);
    dmdev
        .reload(&format!("0 {sectors} error"))
        .expect("swap linear table for error target");
    write_marker(&vdevs[0], 0, &marker(0xEE))
        .expect("guest write must SUCCEED while parity degrades");
    let deadline = Instant::now() + Duration::from_secs(10);
    while member_health(&handle, par0) != Some(DiskHealth::Failed) {
        assert!(
            Instant::now() < deadline,
            "runtime parity EIO must mark p0 Failed"
        );
        write_marker(&vdevs[0], GRAN, &marker(0xEF)).expect("degraded guest write");
        std::thread::sleep(Duration::from_millis(100));
    }

    // The tick reconciler (2 s cadence) must persist the failure: poll the
    // COMMITTED config state (MemberStatus.state), not the RAM health.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let snap = handle.status().expect("status");
        let st = snap
            .members
            .iter()
            .find(|m| m.name == "p0")
            .expect("p0 in status")
            .state;
        if st == MemberState::Failed {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the tick reconciler did not persist the runtime failure within 30s \
             (committed config still says {st:?})"
        );
        std::thread::sleep(Duration::from_millis(250));
    }
    handle.stop().expect("stop with a failed parity member");

    // "Reseat the cable" (heal the table) and restart: the member must
    // assemble FAILED — the persisted state — never trusted as Ok. This is
    // the assertion the reconciler exists for: without it, p0's stale parity
    // (it missed the marker writes above) would be silently trusted.
    dmdev
        .reload(&linear_table)
        .expect("heal: swap error table back to linear");
    let handle =
        array_target::start_array_with_options(&devices, start_opts).expect("restart after heal");
    assert_eq!(
        handle
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .expect("p0 in meta")
            .state,
        MemberState::Failed,
        "a runtime failure must survive restart as config state: failed"
    );
    assert_eq!(
        member_health(&handle, par0),
        Some(DiskHealth::Failed),
        "boot must apply the persisted failed state to the core"
    );

    // reattach: full rebuild onto the same (healed) device, ending healthy —
    // and the marker written while degraded is still served correctly.
    handle.reattach("p0").expect("reattach accepted");
    wait_rebuild_done(&handle, par0, Duration::from_secs(180)).expect("rebuild completes");
    let snap = handle.status().expect("status after rebuild");
    assert!(
        snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
        "all members must be healthy after reattach, got {:?}",
        snap.members
    );
    assert_eq!(
        read_dev(&vdevs[0], 0, MARK_LEN).expect("read marker back"),
        marker(0xEE),
        "the degraded-era write must survive the whole cycle"
    );
    let summary = handle.scrub().expect("scrub after reattach");
    let report = summary.scrub_report().unwrap();
    assert!(report.progress.total > 0, "scrub covered no granules");
    assert_eq!(
        report.repaired_parity, 0,
        "rebuilt parity must already be consistent, got {summary:?}"
    );
    handle.stop().expect("clean stop");
    // dmdev, loopdev, scratch drop here in reverse declaration order.
}

// ---------------------------------------------------------------------------
// Marker helpers (shared with the degraded/scrub CI tests' conventions)
// ---------------------------------------------------------------------------

/// Marker length: one whole 64 KiB granule.
const MARK_LEN: usize = GRAN as usize;

/// A deterministic marker byte pattern (never all-zero).
fn marker(salt: u8) -> Vec<u8> {
    (0..MARK_LEN).map(|i| (i as u8) ^ salt ^ 0xA5).collect()
}

/// A modest XFS workload — fast, well within a 400 MiB fs.
fn small_workload(seed: u64) -> WorkloadConfig {
    WorkloadConfig {
        seed,
        num_files: 20,
        min_file_size: 1,
        max_file_size: 128 * 1024,
    }
}

/// Format XFS on `dev`, mount it, run the workload, then unmount.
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

/// Write `data` at `off` to a raw block device and FLUSH it (sync_all issues a
/// ublk FLUSH → array flush of data + parity, so the bytes are durable and the
/// covering region is marked dirty).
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

/// Read `len` bytes at `off` from a raw block device (or regular file).
fn read_dev(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read")?;
    Ok(buf)
}

/// Read `len` bytes at `off` from a regular file (backing-file inspection).
fn read_file_region(path: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    read_dev(path, off, len)
}

/// The deterministic garbage pattern [`corrupt_backing`] writes (exposed so
/// tests can assert the corrupted bytes are served/kept verbatim).
fn garbage(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0x7E)
        .collect()
}

/// Overwrite `len` bytes at `off` of a backing file with the garbage pattern.
fn corrupt_backing(path: &Path, off: u64, len: usize) -> Result<()> {
    let garbage = garbage(len);
    let mut f = OpenOptions::new()
        .write(true)
        .open(path)
        .with_context(|| format!("open {} for corruption", path.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(&garbage).context("write garbage")?;
    f.sync_all().context("sync corruption")?;
    Ok(())
}

/// Invalidate a block device's buffer cache so the next read genuinely reaches
/// the array (rather than returning bytes cached before we changed the disk).
fn flush_bufs(dev: &Path) -> Result<()> {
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
    Ok(())
}

// ---------------------------------------------------------------------------
// Array start / status helpers
// ---------------------------------------------------------------------------

/// Start the array from explicit member device paths, retrying a few times:
/// discovery reads anchors/config through the (possibly flakey) member
/// devices, so a transient down-window EIO can fail an individual attempt.
fn start_with_retry(
    devices: &[PathBuf],
    opts: &ferraid_datapath::coordinator::StartOptions,
    attempts: u32,
) -> Result<ArrayHandle> {
    let mut last = None;
    for i in 0..attempts {
        match array_target::start_array_with_options(devices, opts.clone()) {
            Ok(h) => return Ok(h),
            Err(e) => {
                log::warn!("start attempt {} failed: {e:#}", i + 1);
                last = Some(e);
                std::thread::sleep(Duration::from_secs(2));
            }
        }
    }
    Err(last.unwrap())
}

/// The current health of member `disk`, if the status query succeeds.
fn member_health(handle: &ArrayHandle, disk: DiskRef) -> Option<DiskHealth> {
    handle
        .status()
        .ok()?
        .members
        .iter()
        .find(|m| m.dref == disk)
        .map(|m| m.health)
}

/// Poll status until member `disk` is Healthy again and rebuild has retired, or fail.
fn wait_rebuild_done(handle: &ArrayHandle, disk: DiskRef, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(snap) = handle.status() {
            let health = snap
                .members
                .iter()
                .find(|m| m.dref == disk)
                .map(|m| m.health);
            if health == Some(DiskHealth::Healthy) && snap.op(OpKind::Rebuild).is_none() {
                return Ok(());
            }
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "rebuild of {disk:?} did not finish within {timeout:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Outcome of a raw-write storm against one vdev.
struct StormOutcome {
    ok: u64,
    eio: u64,
    /// Whether the member was observed `Failed` before the storm ended.
    failed: bool,
}

/// Hammer `dev` (a vdev block device) with granule-sized raw writes for `dur`,
/// tolerating EIO from the flakey down-windows (and from the member once it is
/// failed). A block-device fd can latch a writeback error, so we reopen it after
/// each failure. Returns once the member is observed Failed or `dur` elapses.
fn storm_raw_writes(
    dev: &Path,
    handle: &ArrayHandle,
    disk: DiskRef,
    dur: Duration,
) -> Result<StormOutcome> {
    let deadline = Instant::now() + dur;
    let chunk = vec![0xC7u8; GRAN as usize];
    let n_gran = RAW_DISK / GRAN;
    let open = || OpenOptions::new().write(true).open(dev);
    let mut f = open().with_context(|| format!("open {} for storm", dev.display()))?;
    let mut ok = 0u64;
    let mut eio = 0u64;
    let mut g: u64 = 0;
    let mut failed = false;

    while Instant::now() < deadline {
        let off = (g % n_gran) * GRAN;
        g += 1;
        let res = f
            .seek(SeekFrom::Start(off))
            .and_then(|_| f.write_all(&chunk))
            .and_then(|_| f.sync_data());
        match res {
            Ok(()) => ok += 1,
            Err(_) => {
                eio += 1;
                // Best-effort reopen; the vdev node stays present even when the
                // backing disk is failed (the array keeps serving reconstruction).
                if let Ok(nf) = open() {
                    f = nf;
                }
            }
        }
        if g.is_multiple_of(16) && member_health(handle, disk) == Some(DiskHealth::Failed) {
            failed = true;
            break;
        }
    }
    if !failed {
        failed = member_health(handle, disk) == Some(DiskHealth::Failed);
    }
    Ok(StormOutcome { ok, eio, failed })
}

// ---------------------------------------------------------------------------
// device-mapper / loop plumbing (all run as root under the conformance recipe)
// ---------------------------------------------------------------------------

/// Create a zeroed regular file sized to exactly `len` bytes.
fn make_sized_file(path: &Path, len: u64) -> Result<()> {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size {} to {len} bytes", path.display()))?;
    Ok(())
}

/// A process-unique device-mapper name.
fn unique_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}-{}-{nanos}", std::process::id())
}

/// Run a command, requiring success; returns its trimmed stdout.
fn run_stdout(cmd: &mut Command) -> Result<String> {
    let out = cmd.output().with_context(|| format!("spawn {cmd:?}"))?;
    anyhow::ensure!(
        out.status.success(),
        "{cmd:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Whether device-mapper target `name` is usable: try to load its module, then
/// check the kernel's registered target list.
fn dm_target_available(name: &str) -> bool {
    let _ = Command::new("modprobe").arg(format!("dm-{name}")).status();
    match Command::new("dmsetup").arg("targets").output() {
        Ok(out) => String::from_utf8_lossy(&out.stdout)
            .lines()
            .any(|l| l.split_whitespace().next() == Some(name)),
        Err(_) => false,
    }
}

/// The 512-byte sector count of a block device (`blockdev --getsz`).
fn blockdev_getsz(dev: &Path) -> Result<u64> {
    let s = run_stdout(Command::new("blockdev").arg("--getsz").arg(dev))?;
    s.parse::<u64>()
        .with_context(|| format!("parse sector count {s:?}"))
}

/// RAII loop device: `losetup --find --show` on construct, `losetup -d` on drop
/// (retried, since a dm target holding it briefly delays release).
struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    fn attach(backing: &Path) -> Result<Self> {
        let path = run_stdout(
            Command::new("losetup")
                .arg("--find")
                .arg("--show")
                .arg(backing),
        )
        .context("losetup --find --show")?;
        anyhow::ensure!(!path.is_empty(), "losetup returned no device");
        Ok(Self {
            path: PathBuf::from(path),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for LoopDev {
    fn drop(&mut self) {
        for _ in 0..15 {
            let ok = Command::new("losetup")
                .arg("-d")
                .arg(&self.path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to detach loop device {}", self.path.display());
    }
}

/// RAII device-mapper device: `dmsetup create` on construct, `dmsetup remove
/// --retry` on drop (retried, since udev may hold it momentarily).
struct DmDevice {
    name: String,
}

impl DmDevice {
    fn create(name: &str, table: &str) -> Result<Self> {
        let out = Command::new("dmsetup")
            .arg("create")
            .arg(name)
            .arg("--table")
            .arg(table)
            .output()
            .context("spawn dmsetup create")?;
        anyhow::ensure!(
            out.status.success(),
            "dmsetup create {name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let dev = Self {
            name: name.to_string(),
        };
        // Wait for the /dev/mapper node to appear.
        let node = dev.path();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !node.exists() {
            anyhow::ensure!(
                Instant::now() < deadline,
                "dm node {} did not appear",
                node.display()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(dev)
    }

    fn path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/mapper/{}", self.name))
    }

    /// Replace the device's table (suspend → reload → resume). Callers swap
    /// tables only while no array holds the device open.
    fn reload(&self, table: &str) -> Result<()> {
        for args in [
            vec!["suspend", self.name.as_str()],
            vec!["reload", self.name.as_str(), "--table", table],
            vec!["resume", self.name.as_str()],
        ] {
            let out = Command::new("dmsetup")
                .args(&args)
                .output()
                .with_context(|| format!("spawn dmsetup {args:?}"))?;
            anyhow::ensure!(
                out.status.success(),
                "dmsetup {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(())
    }

    /// Send a `dmsetup message` to the target (sector 0).
    fn message(&self, msg: &str) -> Result<()> {
        let out = Command::new("dmsetup")
            .arg("message")
            .arg(&self.name)
            .arg("0")
            .args(msg.split_whitespace())
            .output()
            .context("spawn dmsetup message")?;
        anyhow::ensure!(
            out.status.success(),
            "dmsetup message {msg:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    }
}

impl Drop for DmDevice {
    fn drop(&mut self) {
        for _ in 0..20 {
            let ok = Command::new("dmsetup")
                .arg("remove")
                .arg("--retry")
                .arg(&self.name)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to remove dm device {}", self.name);
    }
}
