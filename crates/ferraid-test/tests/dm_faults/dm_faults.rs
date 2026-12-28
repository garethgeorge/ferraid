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
//! which expands to `sudo -E cargo test -p ferraid-test --test dm_faults -- --ignored` (`tests/dm_faults`).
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

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::admin::pool_create;
use ferraid_core::array::DiskHealth;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::MemberState;
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_datapath::ublk::array_target::{self, ArrayHandle};
use ferraid_test::array_rig::{
    ArrayRig, GPT_PAYLOAD_OFFSET, RIG_REGION_SIZE, create_sized_file, data_backing_len,
    parity_backing_len,
};
use ferraid_test::fs;
use ferraid_test::harness::{
    DmDevice, LoopDev, blockdev_getsz, dm_target_available, flush_bufs, read_dev, unique_name,
    wait_rebuild_done, write_marker,
};
use ferraid_test::workload::{self, WorkloadConfig};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// 64 KiB marker/corruption chunk size.
const CHUNK: u64 = 64 * 1024;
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
/// flakey vdev with raw writes for ~10 s. dm-flakey returns EIO during down
/// windows, which the health machine treats as fatal (io_uring surfaces it as
/// a non-transient error) — so the flakey member getting marked `Failed` is
/// EXPECTED. Under degraded R/W, healthy parity seamlessly absorbs the
/// failing write and subsequent writes into parity with zero guest EIOs. After
/// the storm the healthy fs must still verify, the flakey member must be
/// marked `Failed`, post-failure degraded writes must survive replace/rebuild
/// onto a clean spare verbatim, and a full scrub must complete cleanly with
/// zero repairs.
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
    let disks_dir = dir.join("disks");
    let backing_dir = dir.join("backing");
    std::fs::create_dir_all(&disks_dir).expect("create disks dir");
    std::fs::create_dir_all(&backing_dir).expect("create backing dir");

    let d0 = disks_dir.join("data0.img"); // healthy, XFS-backed
    let d1_backing = backing_dir.join("data1_flakey.img"); // behind the flakey target
    let p0 = disks_dir.join("parity0.img");
    create_sized_file(&d0, data_backing_len(FS_DISK)).expect("create data0");
    create_sized_file(&d1_backing, data_backing_len(RAW_DISK)).expect("create data1 backing");
    // Covers the max usable data len + the tail metadata reserve (intent log).
    create_sized_file(&p0, parity_backing_len(FS_DISK, RIG_REGION_SIZE)).expect("create parity0");

    // loop device (dropped 2nd-last) + dm target (dropped 3rd-last, before
    // the loop it sits on). Declared BEFORE `handle`, so `handle` (the array)
    // drops FIRST and releases its /dev/mapper fd before dmsetup remove runs.
    //
    // The device starts as a benign LINEAR pass-through: the FIRST array start
    // performs the initial parity sync (create marks every region dirty), and
    // an EIO from a flakey down-window during that sync would abort startup
    // rather than exercise the storm path. The table is swapped to flakey only
    // after the sync completed and the array stopped cleanly.
    let loopdev = LoopDev::attach(&d1_backing, false).expect("losetup flakey backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-flakey");
    let linear_table = format!("0 {sectors} linear {} 0", loopdev.path().display());
    let flakey = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create linear");
    let flakey_path = flakey.path();

    // Format: data disk 1 (member d1) points straight at the mapper device;
    // the identity anchors + mirrored config land through the linear table.
    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("dmfault");
    start_opts.host_config_dir = Some(pools_dir.clone());
    start_opts.scan = ScanConfig::new(vec![disks_dir.clone()]);
    pool_create::format_pool_with_options(
        "dmfault",
        &[d0.clone(), flakey_path.clone()],
        std::slice::from_ref(&p0),
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool (stamp identity + format metadata)");

    // First start: run the initial parity sync over the linear table, stop.
    {
        let handle = array_target::start_array_with_options(start_opts.clone())
            .expect("start array (initial sync)");
        assert!(!handle.was_clean, "first start performs the initial sync");
        handle.stop().expect("clean stop after initial sync");
    }

    // Start over the benign linear table so discovery never races a flakey
    // down-window, then swap in the flakey table (3 s up / 2 s down) live
    // before starting the EIO storm.
    let handle = array_target::start_array_with_options(start_opts).expect("start array");
    let flakey_table = format!("0 {sectors} flakey {} 0 3 2", loopdev.path().display());
    flakey
        .reload(&flakey_table)
        .expect("swap linear table for flakey live");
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

    // The 10 s storm spans multiple 2 s down-windows: dm-flakey's EIO must
    // fail data-1 deterministically while healthy parity-0 seamlessly absorbs
    // the failing write and subsequent degraded writes with zero guest EIOs.
    assert!(
        outcome.ok > 0,
        "dm-flakey storm completed zero writes (eio={}, failed={})",
        outcome.eio,
        outcome.failed
    );
    assert_eq!(
        outcome.eio, 0,
        "healthy parity-0 must seamlessly absorb dm-flakey EIOs with zero guest EIOs (ok={}, failed={})",
        outcome.ok, outcome.failed
    );
    assert!(
        outcome.failed,
        "dm-flakey EIO storm must fail data-1 (ok={}, eio={})",
        outcome.ok, outcome.eio
    );
    assert_eq!(
        member_health(&handle, dev1),
        Some(DiskHealth::Failed),
        "data-1 must be Failed after dm-flakey storm (ok={}, eio={})",
        outcome.ok,
        outcome.eio
    );

    // Confirm degraded R/W writes on the failed vdev survive replace + rebuild.
    let post_fail_mark = marker(0x99);
    write_marker(&vdevs[1], 0, &post_fail_mark)
        .expect("degraded write to failed data-1 vdev must succeed via parity-0");
    flush_bufs(&vdevs[1]).expect("flushbufs degraded vdev1");
    assert_eq!(
        read_dev(&vdevs[1], 0, post_fail_mark.len()).expect("degraded read on failed data-1"),
        post_fail_mark,
        "degraded read must reconstruct post-failure write from parity-0"
    );

    log::info!("flakey member Failed as expected — replacing + rebuilding");
    let spare = dir.join("spare_data1.img");
    create_sized_file(&spare, data_backing_len(RAW_DISK)).expect("create spare");
    handle
        .replace("data-1", &spare)
        .expect("replace failed flakey member");
    wait_rebuild_done(&handle, dev1, Duration::from_secs(180)).expect("rebuild completes");

    flush_bufs(&vdevs[1]).expect("flushbufs rebuilt vdev1");
    assert_eq!(
        read_dev(&vdevs[1], 0, post_fail_mark.len()).expect("read marker after rebuild"),
        post_fail_mark,
        "rebuilt data-1 must preserve degraded writes absorbed after dm-flakey failure"
    );

    // The headline correctness assertion: after rebuilding data-1 from
    // survivors, a full scrub must complete cleanly with zero repairs needed.
    let summary = handle
        .scrub()
        .expect("scrub must complete after the flakey storm");
    let report = summary.scrub_report().expect("scrub report");
    assert!(report.progress.total > 0, "scrub covered no bytes");
    assert!(!report.aborted, "post-storm scrub was aborted: {summary:?}");
    assert_eq!(
        report.repaired_parity, 0,
        "rebuilt array must be codeword-consistent, got {summary:?}"
    );
    log::info!("post-storm scrub: {summary:?}");

    handle.stop().expect("clean stop");
    // `flakey`, `loopdev`, `scratch` drop here in reverse declaration order.
}

// ---------------------------------------------------------------------------
// Test 2: dm-dust silent bad sectors (fail-closed if module is absent)
// ---------------------------------------------------------------------------

/// Exercise parity-backed sector self-healing and read-only gating over
/// dm-dust bad blocks:
/// - In normal R/W mode, dm-dust returns EIO on marked-bad blocks; the
///   coordinator reconstructs from parity, rewrites the reconstructed bytes to
///   d1 (clearing dm-dust's bad blocks in place, simulating sector
///   reallocation), flushes, and verify-reads — returning the original bytes
///   and keeping d1 `Healthy`. A subsequent cold read hits d1 directly with
///   zero additional errors, and a full scrub completes cleanly.
/// - In `--read-only` mode, sector self-healing is strictly gated off: reading
///   re-injected bad blocks still reconstructs and returns the original bytes
///   verbatim, marks d1 `Failed`, and issues zero device writes.
///
/// Fails closed if the `dm-dust` kernel target is unavailable.
#[test]
#[ignore]
fn dm_dust_silent_bad_sectors() {
    env_logger::try_init().ok();

    assert!(
        dm_target_available("dust"),
        "dm-dust target unavailable in this kernel (modprobe dm-dust failed / target not registered)"
    );

    // --- dm-dust is available: run the real bad-sector degraded-read test. ---
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-dust-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir under scratch_base");
    let dir = scratch.path().to_path_buf();
    let disks_dir = dir.join("disks");
    let backing_dir = dir.join("backing");
    std::fs::create_dir_all(&disks_dir).expect("create disks dir");
    std::fs::create_dir_all(&backing_dir).expect("create backing dir");

    let d0 = disks_dir.join("data0.img");
    let d1_backing = backing_dir.join("data1_dust.img");
    let p0 = disks_dir.join("parity0.img");
    create_sized_file(&d0, data_backing_len(RAW_DISK)).expect("create data0");
    create_sized_file(&d1_backing, data_backing_len(RAW_DISK)).expect("create data1 backing");
    // Covers the max usable data len + the tail metadata reserve (intent log).
    create_sized_file(&p0, parity_backing_len(RAW_DISK, RIG_REGION_SIZE)).expect("create parity0");

    let loopdev = LoopDev::attach(&d1_backing, false).expect("losetup dust backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-dust");
    // Table: "0 <sectors> dust <dev> <write_fail_block> <blksz>"; blksz 512.
    let table = format!("0 {sectors} dust {} 0 512", loopdev.path().display());
    let dust = DmDevice::create(&dm_name, &table).expect("dmsetup create dust");
    let dust_path = dust.path();

    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("dmfault");
    start_opts.host_config_dir = Some(pools_dir.clone());
    start_opts.scan = ScanConfig::new(vec![disks_dir]);
    pool_create::format_pool_with_options(
        "dmfault",
        &[d0.clone(), dust_path.clone()],
        std::slice::from_ref(&p0),
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool");

    let mark = marker(0x33);
    let off = 8 * 1024 * 1024; // 4 KiB-aligned, region 0

    // Phase 1: write a durable marker to the dust-backed vdev; clean stop so
    // the marker's parity contribution is durable (reconstruction relies on
    // parity alone — there are no content hashes).
    {
        let handle = array_target::start_array_with_options(start_opts.clone()).expect("start #1");
        let vdev1 = handle.vdevs()[1].bdev_path.clone();
        write_marker(&vdev1, off, &mark).expect("write marker to dust vdev");
        handle.stop().expect("clean stop #1");
    }

    let block = (GPT_PAYLOAD_OFFSET + off) / 512; // 512-byte dust blocks
    let block_count = mark.len() as u64 / 512;
    let inject_bad_blocks = |disable_first: bool| {
        if disable_first {
            dust.message("disable").expect("dmsetup message disable");
        }
        for i in 0..block_count {
            dust.message(&format!("addbadblock {}", block + i))
                .expect("dmsetup message addbadblock");
        }
        dust.message("enable").expect("dmsetup message enable");
    };

    // Mark the marker's sectors bad on the dust target and enable failures, so
    // the next read of that region returns EIO from the underlying device.
    // Under ConfigPlacement::OnDisk, Partition 1 begins at 1 MiB (sector 2048).
    inject_bad_blocks(false);

    // Phase 2: restart R/W and read the marker region back through the array.
    // The dm-dust EIO triggers parity-backed sector self-healing: reconstruct
    // from parity, rewrite to dm-dust (which clears the bad blocks on write),
    // flush, and verify-read — keeping d1 Healthy and returning exact bytes.
    {
        let handle = array_target::start_array_with_options(start_opts.clone()).expect("start #2");
        let vdev1 = handle.vdevs()[1].bdev_path.clone();
        let dev1 = DiskRef::Data(1);
        flush_bufs(&vdev1).expect("flushbufs dust vdev");

        let got = read_dev(&vdev1, off, mark.len())
            .expect("dust-backed vdev self-healed read must reconstruct the original marker");
        assert_eq!(
            got, mark,
            "dust-backed vdev must reconstruct the original marker, never wrong bytes"
        );

        handle
            .coord()
            .settle()
            .expect("settle publishes self-heal metrics");
        assert_eq!(
            member_health(&handle, dev1),
            Some(DiskHealth::Healthy),
            "dm-dust bad sectors cleared on rewrite must self-heal d1 in place"
        );
        let healed_metrics = member_metrics(&handle, dev1).expect("d1 metrics after self-heal");
        assert_eq!(
            healed_metrics.failed, 0,
            "self-healed d1 must have zero failures: {healed_metrics:?}"
        );
        assert!(
            healed_metrics.read_errors >= 1,
            "expected dm-dust EIO to record read_errors >= 1: {healed_metrics:?}"
        );
        assert!(
            healed_metrics.degraded_reads >= 1
                && healed_metrics.reconstructed_bytes >= mark.len() as u64,
            "expected parity reconstruction during self-heal: {healed_metrics:?}"
        );
        assert!(
            healed_metrics.dev_writes >= 1,
            "expected self-heal rewrite on d1: {healed_metrics:?}"
        );

        // Cold re-read after page-cache flush must hit d1 directly with zero
        // additional read errors or degraded reconstructions.
        flush_bufs(&vdev1).expect("flushbufs self-healed dust vdev");
        assert_eq!(
            read_dev(&vdev1, off, mark.len()).expect("read marker after self-heal"),
            mark,
            "self-healed d1 must serve the original marker directly"
        );
        handle
            .coord()
            .settle()
            .expect("settle publishes post-reread metrics");
        let after_reread = member_metrics(&handle, dev1).expect("d1 metrics after reread");
        assert_eq!(
            after_reread.read_errors, healed_metrics.read_errors,
            "self-healed sectors must not trigger further read errors"
        );
        assert_eq!(
            after_reread.degraded_reads, healed_metrics.degraded_reads,
            "self-healed sectors must not trigger further degraded reads"
        );
        assert_eq!(
            member_health(&handle, dev1),
            Some(DiskHealth::Healthy),
            "d1 must remain Healthy after cold re-read"
        );

        // Array remained healthy throughout: a full scrub must complete cleanly.
        let summary = handle
            .scrub()
            .expect("scrub must complete on self-healed array");
        let report = summary.scrub_report().expect("scrub report");
        assert!(report.progress.total > 0, "scrub covered no bytes");
        assert!(!report.aborted, "post-dust scrub was aborted: {summary:?}");
        assert_eq!(
            report.repaired_parity, 0,
            "self-healed array must be codeword-consistent, got {summary:?}"
        );
        log::info!("post-dust scrub: {summary:?}");

        handle.stop().expect("clean stop #2");
    }

    // Phase 3: re-inject bad blocks and boot `--read-only`. Sector
    // self-healing must be strictly gated off: the read still returns the
    // exact reconstructed marker, fails d1, and performs zero device writes.
    inject_bad_blocks(true);

    {
        let mut ro_opts = start_opts;
        ro_opts.read_only = true;
        let handle = array_target::start_array_with_options(ro_opts).expect("start #3 (--ro)");
        let vdev1 = handle.vdevs()[1].bdev_path.clone();
        let dev1 = DiskRef::Data(1);
        flush_bufs(&vdev1).expect("flushbufs dust vdev (--ro)");

        let got = read_dev(&vdev1, off, mark.len())
            .expect("read-only dust-backed read must reconstruct the original marker");
        assert_eq!(
            got, mark,
            "read-only dust-backed read must return exact reconstructed marker"
        );

        handle
            .coord()
            .settle()
            .expect("settle publishes read-only fault metrics");
        assert_eq!(
            member_health(&handle, dev1),
            Some(DiskHealth::Failed),
            "read-only fatal read must fail d1 instead of attempting self-heal rewrite"
        );
        let ro_metrics = member_metrics(&handle, dev1).expect("d1 metrics (--ro)");
        assert_eq!(
            ro_metrics.dev_writes, 0,
            "read-only fatal read must issue zero device writes: {ro_metrics:?}"
        );
        assert!(
            ro_metrics.read_errors >= 1 && ro_metrics.degraded_reads >= 1,
            "read-only fatal read must record read error + reconstruction: {ro_metrics:?}"
        );

        handle.stop().expect("clean stop #3");
    }
}

// ---------------------------------------------------------------------------
// Test 3: fallback random-corruption scrub (dm-dust substitute)
// ---------------------------------------------------------------------------

/// Nightly substitute for the dm-dust test on kernels without that target:
/// corrupt a data backing file directly at 3 random 64 KiB offsets while the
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

    // Choose 3 distinct 64 KiB-aligned offsets within vdev1.
    let n_chunks = RAW_DISK / CHUNK;
    let mut rng = SmallRng::seed_from_u64(0xFA11_BACC);
    let mut offs: Vec<u64> = Vec::new();
    while offs.len() < 3 {
        let g = rng.random_range(0..n_chunks);
        let off = g * CHUNK;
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
            read_dev(rig.data_backing(1), GPT_PAYLOAD_OFFSET + *off, MARK_LEN)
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
/// for (stale parity re-admitted as trusted = silent corruption), and it keeps
/// the restart leg directly testing parity-failure persistence and in-place
/// reattach while guest reads remain served natively from the healthy data
/// disks (only newly absent `Ok` members require `--allow-missing-disks`;
/// already-committed `Failed` members re-admit as `Failed` without it).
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
    let disks_dir = dir.join("disks");
    let backing_dir = dir.join("backing");
    std::fs::create_dir_all(&disks_dir).expect("create disks dir");
    std::fs::create_dir_all(&backing_dir).expect("create backing dir");

    let d0 = disks_dir.join("data0.img");
    let d1 = disks_dir.join("data1.img");
    let p0_backing = backing_dir.join("parity0_error.img");
    create_sized_file(&d0, data_backing_len(RAW_DISK)).expect("create data0");
    create_sized_file(&d1, data_backing_len(RAW_DISK)).expect("create data1");
    create_sized_file(&p0_backing, parity_backing_len(RAW_DISK, RIG_REGION_SIZE))
        .expect("create parity0 backing");

    // loop + dm declared before `handle`s so the array drops first.
    let loopdev = LoopDev::attach(&p0_backing, false).expect("losetup p0 backing");
    let sectors = blockdev_getsz(loopdev.path()).expect("getsz loop device");
    let dm_name = unique_name("ferraid-dmerror");
    let linear_table = format!("0 {sectors} linear {} 0", loopdev.path().display());
    let dmdev = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create linear");
    let dm_path = dmdev.path();

    let pools_dir = dir.join("pools");
    std::fs::create_dir_all(&pools_dir).expect("create pools dir");
    let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("dmerror");
    start_opts.host_config_dir = Some(pools_dir.clone());
    start_opts.scan = ScanConfig::new(vec![disks_dir]);
    pool_create::format_pool_with_options(
        "dmerror",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&dm_path),
        RIG_REGION_SIZE,
        &pool_create::CreateOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        },
    )
    .expect("format_pool");

    // First start: initial parity sync over the benign linear table, stop.
    {
        let handle = array_target::start_array_with_options(start_opts.clone())
            .expect("start (initial sync)");
        handle.stop().expect("clean stop after initial sync");
    }

    // Second start; then fail p0 AT RUNTIME: swap its table to `error` and
    // write through a data vdev. The write path touches the parity member
    // (intent-log mark and/or parity delta), whose EIO self-marks it Failed
    // — while the GUEST write still succeeds (redundancy degrades, life
    // goes on).
    let handle = array_target::start_array_with_options(start_opts.clone()).expect("start #2");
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
        write_marker(&vdevs[0], CHUNK, &marker(0xEF)).expect("degraded guest write");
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
            .find(|m| m.label() == "parity-0")
            .expect("parity-0 in status")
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
    let handle = array_target::start_array_with_options(start_opts).expect("restart after heal");
    assert_eq!(
        handle
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .expect("parity-0 in meta")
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
    handle.reattach("parity-0").expect("reattach accepted");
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
    assert!(report.progress.total > 0, "scrub covered no bytes");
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

/// Marker length: 64 KiB.
const MARK_LEN: usize = CHUNK as usize;

/// A deterministic marker byte pattern (never all-zero).
fn marker(salt: u8) -> Vec<u8> {
    workload::marker(MARK_LEN, salt)
}

/// A modest XFS workload — fast, well within a 400 MiB fs.
fn small_workload(seed: u64) -> WorkloadConfig {
    workload::small_workload(seed, 20, 1)
}

/// Format XFS on `dev`, mount it, run the workload, then unmount.
fn exercise_vdev(dev: &Path, wl: &WorkloadConfig) -> Result<()> {
    workload::exercise_vdev(dev, wl)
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

// ---------------------------------------------------------------------------
// Array status helpers
// ---------------------------------------------------------------------------

/// The current health of member `disk`, if the status query succeeds.
fn member_health(handle: &ArrayHandle, disk: DiskRef) -> Option<DiskHealth> {
    ferraid_test::harness::handle_member_health(handle, disk)
}

/// The current per-disk metrics of member `disk`, if the status query succeeds.
fn member_metrics(handle: &ArrayHandle, disk: DiskRef) -> Option<ferraid_core::disk::DiskMetrics> {
    handle
        .status()
        .ok()?
        .members
        .into_iter()
        .find(|m| m.dref == disk)
        .map(|m| m.metrics)
}

/// Outcome of a raw-write storm against one vdev.
struct StormOutcome {
    ok: u64,
    eio: u64,
    /// Whether the member was observed `Failed` before the storm ended.
    failed: bool,
}

/// Hammer `dev` (a vdev block device) with 64 KiB raw writes for `dur`,
/// recording any guest EIOs and stopping once `disk` transitions to `Failed`
/// (or `dur` elapses). Under degraded R/W, healthy parity seamlessly absorbs
/// single-disk dm-flakey EIOs so `eio` stays 0 while `failed` flips true.
fn storm_raw_writes(
    dev: &Path,
    handle: &ArrayHandle,
    disk: DiskRef,
    dur: Duration,
) -> Result<StormOutcome> {
    let deadline = Instant::now() + dur;
    let chunk = vec![0xC7u8; CHUNK as usize];
    let n_chunks = RAW_DISK / CHUNK;
    let open = || OpenOptions::new().write(true).open(dev);
    let mut f = open().with_context(|| format!("open {} for storm", dev.display()))?;
    let mut ok = 0u64;
    let mut eio = 0u64;
    let mut g: u64 = 0;
    let mut failed = false;

    while Instant::now() < deadline {
        let off = (g % n_chunks) * CHUNK;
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

/// Sudden power-loss cutoff test using `dm-flakey` `drop_writes` across mounted
/// XFS (400 MiB) and ext4 (64 MiB) vdevs: baseline fsynced files must survive
/// intact, `xfs_repair -n` and `e2fsck -fn` must exit 0 after journal replay,
/// and `scrub --verify-only` must report 0 mismatches.
#[test]
#[ignore]
fn dm_flakey_drop_writes_xfs_and_ext4_crash_consistency() -> Result<()> {
    use anyhow::ensure;
    use ferraid_test::fs::{
        FsType, e2fsck_check, force_unmount, mkfs, mount, mount_ro_norecovery, xfs_repair_check,
    };
    use ferraid_test::harness::{
        DaemonChild, DaemonOpts, cli_with_var_dir, create_short_run_dir, dev_id_from_path,
        dm_flakey_drop_writes_table, ferraid_binary, file_sha256, os, wait_devices_gone,
        wait_for_ping,
    };
    use std::fs::File;

    ensure!(
        dm_target_available("flakey"),
        "dm-flakey target unavailable in this kernel"
    );

    let scratch = tempfile::Builder::new().tempdir_in(ferraid_test::scratch_base())?;
    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    let run_dir = create_short_run_dir()?;
    std::fs::create_dir_all(&host_dir)?;
    let binary = ferraid_binary()?;

    let d0_img = scratch.path().join("d0.img");
    let d1_img = scratch.path().join("d1.img");
    let p0_img = scratch.path().join("p0.img");
    create_sized_file(&d0_img, 410 << 20)?;
    create_sized_file(&d1_img, 74 << 20)?;
    create_sized_file(&p0_img, 410 << 20)?;

    // Drop order: loops -> DMs -> daemon -> mounts.
    let l_d0 = LoopDev::attach_raw(&d0_img)?;
    let l_d1 = LoopDev::attach_raw(&d1_img)?;
    let l_p0 = LoopDev::attach_raw(&p0_img)?;
    let s_d0 = blockdev_getsz(l_d0.path())?;
    let s_d1 = blockdev_getsz(l_d1.path())?;
    let s_p0 = blockdev_getsz(l_p0.path())?;

    let dm_d0 = DmDevice::linear(&unique_name("dw_d0"), l_d0.path(), s_d0)?;
    let dm_d1 = DmDevice::linear(&unique_name("dw_d1"), l_d1.path(), s_d1)?;
    let dm_p0 = DmDevice::linear(&unique_name("dw_p0"), l_p0.path(), s_p0)?;

    let lin_d0 = format!("0 {s_d0} linear {} 0", l_d0.path().display());
    let lin_d1 = format!("0 {s_d1} linear {} 0", l_d1.path().display());
    let lin_p0 = format!("0 {s_p0} linear {} 0", l_p0.path().display());

    let devices = [dm_d0.path(), dm_d1.path(), dm_p0.path()];
    cli_with_var_dir(
        &binary,
        &var_dir,
        &[
            os("pool"),
            os("create"),
            os("droppool"),
            os("--yes"),
            os("--data"),
            devices[0].as_os_str(),
            os("--data"),
            devices[1].as_os_str(),
            os("--parity"),
            devices[2].as_os_str(),
            os("--run-dir"),
            run_dir.path().as_os_str(),
        ],
    )?;

    let mp_xfs = tempfile::tempdir()?;
    let mp_ext4 = tempfile::tempdir()?;

    let spawn_daemon = || -> Result<DaemonChild> {
        DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            ..DaemonOpts::new(&binary, "droppool", None, run_dir.path(), &host_dir, 2)
        })
    };

    let (sha_xfs, sha_ext4, dev_ids) = {
        let mut daemon = spawn_daemon()?;
        let v0 = PathBuf::from(&daemon.vdev_paths[0]);
        let v1 = PathBuf::from(&daemon.vdev_paths[1]);
        mkfs(&v0, FsType::Xfs)?;
        mkfs(&v1, FsType::Ext4)?;

        let m_xfs = mount(&v0, mp_xfs.path())?;
        let m_ext4 = mount(&v1, mp_ext4.path())?;
        let base_xfs = mp_xfs.path().join("base_xfs.bin");
        let base_ext4 = mp_ext4.path().join("base_ext4.bin");
        let payload_xfs = vec![0xA5u8; 512 * 1024];
        let payload_ext4 = vec![0x5Au8; 512 * 1024];
        {
            let mut fx = File::create(&base_xfs)?;
            fx.write_all(&payload_xfs)?;
            fx.sync_all()?;
            let mut fe = File::create(&base_ext4)?;
            fe.write_all(&payload_ext4)?;
            fe.sync_all()?;
        }
        let sx = file_sha256(&base_xfs)?;
        let se = file_sha256(&base_ext4)?;

        // Flip all 3 backing DMs to silent drop_writes.
        dm_d0.reload(&dm_flakey_drop_writes_table(l_d0.path(), s_d0))?;
        dm_d1.reload(&dm_flakey_drop_writes_table(l_d1.path(), s_d1))?;
        dm_p0.reload(&dm_flakey_drop_writes_table(l_p0.path(), s_p0))?;

        // Issue post-cutoff writes (reported OK while silently discarded).
        if let Ok(mut fx) = File::create(mp_xfs.path().join("dropped_xfs.bin")) {
            let _ = fx.write_all(&vec![0xDEu8; 256 * 1024]);
            let _ = fx.sync_all();
        }
        if let Ok(mut fe) = File::create(mp_ext4.path().join("dropped_ext4.bin")) {
            let _ = fe.write_all(&vec![0xADu8; 256 * 1024]);
            let _ = fe.sync_all();
        }

        let ids: Vec<i32> = daemon
            .vdev_paths
            .iter()
            .filter_map(dev_id_from_path)
            .collect();
        std::mem::forget(m_xfs);
        std::mem::forget(m_ext4);
        daemon.kill9();
        force_unmount(mp_xfs.path());
        force_unmount(mp_ext4.path());
        (sx, se, ids)
    };
    wait_devices_gone(&dev_ids, Duration::from_secs(15));

    // Heal all 3 DMs back to linear before restart.
    dm_d0.reload(&lin_d0)?;
    dm_d1.reload(&lin_d1)?;
    dm_p0.reload(&lin_p0)?;

    let daemon = spawn_daemon()?;
    let sock = daemon.socket_path.clone().unwrap();
    wait_for_ping(&sock, Duration::from_secs(30))?;
    let v0 = PathBuf::from(&daemon.vdev_paths[0]);
    let v1 = PathBuf::from(&daemon.vdev_paths[1]);

    // Mount & cleanly unmount once to replay XFS/ext4 journals before fsck -n.
    {
        let mx = mount(&v0, mp_xfs.path())?;
        let me = mount(&v1, mp_ext4.path())?;
        mx.unmount()?;
        me.unmount()?;
    }

    xfs_repair_check(&v0)?;
    e2fsck_check(&v1)?;

    // Verify pre-drop fsynced files intact (RO).
    {
        let mx = mount_ro_norecovery(&v0, mp_xfs.path())?;
        let me = ferraid_test::harness::run_cmd_stdout(
            std::process::Command::new("mount")
                .args(["-o", "ro"])
                .arg(&v1)
                .arg(mp_ext4.path()),
        );
        ensure!(me.is_ok(), "mount ext4 ro failed: {me:?}");
        assert_eq!(file_sha256(&mp_xfs.path().join("base_xfs.bin"))?, sha_xfs);
        assert_eq!(
            file_sha256(&mp_ext4.path().join("base_ext4.bin"))?,
            sha_ext4
        );
        force_unmount(mp_ext4.path());
        mx.unmount()?;
    }

    // Read-only verify must report 0 mismatched bytes.
    ferraid_test::harness::verify_assert_zero(&sock, "post-drop_writes verify")?;

    daemon.stop()?;
    Ok(())
}
