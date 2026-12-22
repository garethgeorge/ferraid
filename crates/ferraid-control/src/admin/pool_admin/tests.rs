use super::grow::allocate_data_slots;
use super::remove::remove_disk_inner_with_wiper;
use super::*;
use crate::admin::pool_create::DataInitMode;
use crate::admin::pool_create::{CreateOptions, format_pool_with_options};
use crate::test_support::{make_disk, make_gpt_disk, stamp_xfs_magic, tempdir, write_test_gpt_p1};
use ferraid_core::config_store::ReplicaId;
use ferraid_core::config_store::read_best;
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{
    ConfigPlacement, MemberMeta, MemberRole, MemberState, PartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::DataSlot;
use ferraid_datapath::disk::device::{ReadWrite, open_exclusive_backing};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::host_config::{
    CONFIG_IMG_FILENAME, host_config_path, read_verified_config_img,
};
use ferraid_datapath::disk::member_format::{find_member_gpt_layout, open_parity_intent};
use ferraid_datapath::disk::rebuild_state::rebuild_state_path;
use ferraid_datapath::disk::select::classify_pool_locality;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

fn open_p2_slice(path: &Path, rw: bool) -> FileDev {
    let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
    let dev = FileDev::open(path, rw).unwrap();
    dev.slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
        .unwrap()
}

const DISK_LEN: u64 = 20 << 20;
const GRANULE: u64 = 4096;
const REGION: u64 = 64 << 10;

#[test]
fn remove_parity_marks_remaining_parity_all_dirty() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    for p in [&d0, &d1, &p0, &p1] {
        make_disk(p, DISK_LEN);
    }
    let created = format_pool_with_options(
        "tank",
        &[d0.clone(), d1.clone()],
        &[p0.clone(), p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // Mark parity-0 clean first.
    let p0_guid = created
        .disks
        .iter()
        .find(|d| d.label == "parity-0")
        .unwrap()
        .guid;
    let p0_ipath = pool_intent_path(&pools_dir, &created.array_guid.to_hex(), &p0_guid.to_hex());
    {
        let idev = FileDev::open(&p0_ipath, true).unwrap();
        let intent = smol::block_on(open_parity_intent(
            idev,
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        let all: Vec<u64> = intent.dirty_regions();
        smol::block_on(intent.clear_dirty(&all)).unwrap();
        smol::block_on(intent.set_clean_shutdown()).unwrap();
        assert!(intent.was_clean_shutdown());
    }

    let rep = remove_disk_with_wipe(
        "tank",
        &[d0.clone(), d1.clone(), p0.clone(), p1.clone()],
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![pools_dir],
            intent_log_dir: None,
            run_dir: Some(dir.path().join("run")),
        },
    )
    .unwrap();
    assert_eq!(rep.removed.label(), "parity-1");
    assert!(rep.parity_resync);
    assert_eq!(rep.config_placement, ConfigPlacement::All);

    // Verify parity-1 Partition 2 ConfigPage slots were wiped cleanly.
    let p2_rep = smol::block_on(inspect_config_device(&open_p2_slice(&p1, false))).unwrap();
    assert!(p2_rep.active_slot.is_none());
    assert_eq!(
        p2_rep.slots,
        [SlotInspectStatus::Blank, SlotInspectStatus::Blank]
    );

    // Verify remaining parity-0 intent log is ALL-DIRTY.
    let idev = FileDev::open(&p0_ipath, false).unwrap();
    let intent = smol::block_on(open_parity_intent(
        idev,
        *created.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .expect("valid intent");
    assert!(!intent.was_clean_shutdown());
    assert_eq!(intent.dirty_regions().len() as u64, created.regions_to_sync);
}

#[test]
fn remove_with_second_absent_failed_data_member_does_not_panic() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let d2 = dir.path().join("d2.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    for p in [&d0, &d1, &d2, &p0, &p1] {
        make_disk(p, DISK_LEN);
    }
    format_pool_with_options(
        "tank",
        &[d0.clone(), d1.clone(), d2.clone()],
        &[p0.clone(), p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    {
        let mut lp = open_pool_in(
            "tank",
            &[d0.clone(), d1.clone(), d2.clone(), p0.clone(), p1.clone()],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "mark d1+d2 failed", |m| {
            for mm in &mut m.members {
                let lbl = mm.label();
                if lbl == "data-1" || lbl == "data-2" {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .unwrap();
    }

    let rep = remove_disk_with_options(
        "tank",
        &[d0.clone(), p0.clone(), p1.clone()],
        "data-1",
        &RemoveOptions {
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(dir.path().join("run")),
        },
    )
    .unwrap();
    assert_eq!(rep.removed.label(), "data-1");
    assert!(rep.parity_resync);

    let lp = open_pool_in("tank", &[d0, p0, p1], std::slice::from_ref(&pools_dir)).unwrap();
    let labels: Vec<String> = lp.meta.members.iter().map(MemberMeta::label).collect();
    assert_eq!(labels, vec!["data-0", "data-2", "parity-0", "parity-1"]);
}

#[test]
fn open_pool_skips_roll_forward_on_failed_disk() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1, &p0] {
        make_disk(p, DISK_LEN);
    }
    let created = format_pool_with_options(
        "tank",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    {
        let mut lp = open_pool_in(
            "tank",
            &[d0.clone(), d1.clone(), p0.clone()],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        let d1_guid = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "data-1")
            .unwrap()
            .part_uuid;
        let (seq, _) = sync_and_commit_offline_update(
            &mut lp,
            Some(d1_guid),
            Vec::new(),
            "mark d1 failed",
            |m| {
                for mm in &mut m.members {
                    if mm.part_uuid == d1_guid {
                        mm.state = MemberState::Failed;
                    }
                }
            },
        )
        .unwrap();
        assert_eq!(seq, 2);
    }

    let lp = open_pool_in(
        "tank",
        &[d0, d1.clone(), p0],
        std::slice::from_ref(&pools_dir),
    )
    .unwrap();
    assert_eq!(lp.seqno, 2);
    drop(lp);

    let p2_slice = open_p2_slice(&d1, false);
    let doc = smol::block_on(read_best(
        &p2_slice,
        Some(&PoolGuid::try_from(created.array_guid).unwrap()),
    ))
    .unwrap()
    .expect("d1 Partition 2 config still readable");
    assert_eq!(
        doc.seqno, 1,
        "Failed member data-1 must NOT be rolled forward during open_pool"
    );
}

#[test]
fn add_data_disks_rejects_duplicate_paths() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d1 = dir.path().join("d1.img");
    for p in [&d0, &p0, &d1] {
        make_disk(p, DISK_LEN);
    }
    format_pool_with_options(
        "tank",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let opts = AddOptions {
        host_config_dirs: vec![pools_dir],
        run_dir: Some(dir.path().join("run")),
        ..Default::default()
    };
    let err =
        add_data_disks_with_options("tank", &[d0.clone(), p0.clone()], &[d1.clone(), d1], &opts)
            .err()
            .expect("duplicate new_data must fail");
    assert!(
        format!("{err:#}").contains("duplicate device"),
        "got: {err:#}"
    );

    let err =
        add_data_disks_with_options("tank", &[d0.clone(), p0], std::slice::from_ref(&d0), &opts)
            .err()
            .expect("existing member as new_data must fail");
    assert!(
        format!("{err:#}").contains("duplicate device"),
        "got: {err:#}"
    );
}

#[test]
fn import_pool_recovers_from_data_only_and_handles_assume_clean() {
    let dir = tempdir();
    let orig_host = dir.path().join("orig_host");
    let new_host_default = dir.path().join("new_host_default");
    let new_host_clean = dir.path().join("new_host_clean");
    let data_only_host = dir.path().join("data_only_host");
    let mirror_dir = dir.path().join("mirror_target");
    std::fs::create_dir_all(&mirror_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);

    let created = format_pool_with_options(
        "nomad",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![orig_host],
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(
        classify_pool_locality(created.array_guid, std::slice::from_ref(&new_host_clean)),
        PoolLocality::Foreign
    );
    assert!(
        open_pool_in(
            "nomad",
            &[d0.clone(), p0.clone()],
            std::slice::from_ref(&new_host_clean)
        )
        .is_err()
    );

    let run_dir = dir.path().join("run");
    // 1. Import with `--trust-existing-parity` onto equal host dirs `[new_host_clean, mirror_dir]`.
    let rep_clean = import_pool(
        "nomad",
        &[d0.clone(), p0.clone()],
        None,
        true,
        &[new_host_clean, mirror_dir.clone()],
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_clean.array_name, "nomad");
    assert_eq!(rep_clean.array_guid, created.array_guid);
    assert!(rep_clean.was_foreign);
    assert!(rep_clean.assumed_clean);
    assert_eq!(rep_clean.epochs_bumped, 0);
    assert_eq!(rep_clean.seqno, 2);
    assert_eq!(rep_clean.config_paths.len(), 2);
    let env_clean = read_verified_config_img(&rep_clean.config_paths[0]).unwrap();
    assert_eq!(env_clean.meta.members[1].parity_epoch(), 0);
    assert!(
        read_verified_config_img(
            &mirror_dir
                .join(created.array_guid.to_hex())
                .join(CONFIG_IMG_FILENAME)
        )
        .is_some()
    );

    // 2. Default import onto `new_host_default`: bumps parity_epoch 0 -> 1.
    let rep_def = import_pool(
        "nomad",
        &[d0.clone(), p0],
        None,
        false,
        std::slice::from_ref(&new_host_default),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_def.epochs_bumped, 1);
    assert_eq!(rep_def.seqno, 3);
    let env_def = read_verified_config_img(&rep_def.config_paths[0]).unwrap();
    assert_eq!(env_def.meta.members[1].parity_epoch(), 1);

    // 3. Import from DATA DISK ALONE (parity lost + no host config)!
    let rep_data = import_pool(
        "nomad",
        std::slice::from_ref(&d0),
        None,
        false,
        std::slice::from_ref(&data_only_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_data.array_guid, created.array_guid);
    assert_eq!(rep_data.epochs_bumped, 1);
    assert_eq!(rep_data.seqno, 4);
}

#[test]
fn rebind_disks_updates_part_uuid_and_rejects_undersized_target() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d0_moved = dir.path().join("d0_moved.img");
    let d0_tiny = dir.path().join("d0_tiny.img");
    let disk_len = 8u64 << 20;
    make_gpt_disk(&d0, disk_len, "d0");
    make_disk(&p0, disk_len);
    let (_, moved_p1_uuid, _) = make_gpt_disk(&d0_moved, disk_len, "d0_moved");
    make_gpt_disk(&d0_tiny, 3u64 << 20, "d0_tiny");

    stamp_xfs_magic(&d0_moved, 1 << 20, &[0x22u8; 16]);

    format_pool_with_options(
        "hostrebind",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    let err = rebind_disks(
        "hostrebind",
        &[("data-0".into(), d0_tiny)],
        std::slice::from_ref(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

    let rep = rebind_disks(
        "hostrebind",
        &[("data-0".into(), d0_moved.clone())],
        std::slice::from_ref(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep.seqno, 2);
    assert_eq!(rep.rebound.len(), 1);
    assert_eq!(rep.rebound[0].0, "data-0");
    assert_eq!(rep.rebound[0].1.to_string(), moved_p1_uuid);

    let lp = open_pool_in(
        "hostrebind",
        &[d0_moved, p0],
        std::slice::from_ref(&pools_dir),
    )
    .unwrap();
    assert_eq!(lp.meta.members[0].part_uuid.to_string(), moved_p1_uuid);
}

#[test]
fn gpt_add_joins_p2_to_config_mirror_and_host_remove_cleans_intent() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");

    // 1. All-placement `--keep-existing-data` add of data-1: appends P2 and joins ConfigMirror!
    let d0 = dir.path().join("gpt_d0.img");
    let d1 = dir.path().join("gpt_d1.img");
    let p0 = dir.path().join("gpt_p0.img");
    for p in [&d0, &d1, &p0] {
        make_disk(p, DISK_LEN);
    }
    {
        let p1_first_lba = (1u64 << 20) / 512;
        let p1_last_lba = ((3u64 << 20) / 512) - 1;
        write_test_gpt_p1(&d1, DISK_LEN, p1_first_lba, p1_last_lba, 0, "adopted-d1");
        stamp_xfs_magic(&d1, p1_first_lba * 512, &[0x55; 16]);
    }
    let created = format_pool_with_options(
        "gptgrow",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    let add_rep = add_data_disks_with_options(
        "gptgrow",
        &[d0, p0],
        std::slice::from_ref(&d1),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        },
    )
    .unwrap();
    assert_eq!(add_rep.seqno, 2);
    assert_eq!(add_rep.parity_marked, 1);
    assert_eq!(add_rep.added[0].0, "data-1");

    // Verify d1 now carries Partition 2 with seqno 2 config!
    let d1_p2 = open_p2_slice(&d1, false);
    let rep = smol::block_on(inspect_config_device(&d1_p2)).unwrap();
    assert!(matches!(
        rep.active_slot.map(|i| &rep.slots[i]),
        Some(SlotInspectStatus::Valid(d)) if d.seqno == 2 && d.meta.members.len() == 3 && d.meta.array_guid.as_guid() == created.array_guid
    ));

    // 2. Host-placement P=2 -> remove parity-1 cleans up obsolete host intent file.
    let od0 = dir.path().join("host_d0.img");
    let op0 = dir.path().join("host_p0.img");
    let op1 = dir.path().join("host_p1.img");
    for p in [&od0, &op0, &op1] {
        make_disk(p, 8u64 << 20);
    }
    let host_created = format_pool_with_options(
        "hostrm",
        std::slice::from_ref(&od0),
        &[op0.clone(), op1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let ep0_guid = host_created
        .disks
        .iter()
        .find(|d| d.label == "parity-0")
        .unwrap()
        .guid;
    let ep1_guid = host_created
        .disks
        .iter()
        .find(|d| d.label == "parity-1")
        .unwrap()
        .guid;
    let ep0_ipath = pool_intent_path(
        &pools_dir,
        &host_created.array_guid.to_hex(),
        &ep0_guid.to_hex(),
    );
    let ep1_ipath = pool_intent_path(
        &pools_dir,
        &host_created.array_guid.to_hex(),
        &ep1_guid.to_hex(),
    );
    assert!(ep0_ipath.is_file());
    assert!(ep1_ipath.is_file());

    let rm_rep = remove_disk_with_options(
        "hostrm",
        &[od0, op0, op1],
        "parity-1",
        &RemoveOptions {
            host_config_dirs: vec![pools_dir],
            intent_log_dir: None,
            run_dir: Some(run_dir),
        },
    )
    .unwrap();
    assert_eq!(rm_rep.removed.label(), "parity-1");
    assert_eq!(rm_rep.config_placement, ConfigPlacement::Host);
    assert!(ep0_ipath.is_file());
    assert!(!ep1_ipath.exists());
}

#[test]
fn gpt_import_boot_resync_semantics() {
    let dir = tempdir();
    let orig_host = dir.path().join("orig_host");
    let clean_host = dir.path().join("clean_host");
    let fenced_host = dir.path().join("fenced_host");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);

    let created = format_pool_with_options(
        "traveler",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![orig_host],
            ..Default::default()
        },
    )
    .unwrap();

    // Boot once on orig_host and settle cleanly so parity-0's IntentLog is CLEAN at epoch 0.
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dirs = vec![dir.path().join("orig_host")];
        let boot = ferraid_datapath::coordinator::spawn_with_options(
            vec![d0.clone(), p0.clone()],
            start_opts,
        )
        .unwrap();
        let o = boot.waiter.wait().unwrap();
        assert!(!o.was_clean);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    let run_dir = dir.path().join("run");
    // Import with `--trust-existing-parity` onto `clean_host`: next boot is CLEAN.
    let rep_clean = import_pool(
        "traveler",
        &[d0.clone(), p0.clone()],
        None,
        true,
        std::slice::from_ref(&clean_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_clean.epochs_bumped, 0);
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dirs = vec![clean_host];
        let boot = ferraid_datapath::coordinator::spawn_with_options(
            vec![d0.clone(), p0.clone()],
            start_opts,
        )
        .unwrap();
        let o = boot.waiter.wait().unwrap();
        assert!(o.was_clean);
        assert_eq!(o.recovered_regions, 0);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    // Default import onto `fenced_host`: bumps parity_epoch 0 -> 1 -> FULL resync.
    let rep_fenced = import_pool(
        "traveler",
        &[d0.clone(), p0.clone()],
        None,
        false,
        std::slice::from_ref(&fenced_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_fenced.epochs_bumped, 1);
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dirs = vec![fenced_host];
        let boot =
            ferraid_datapath::coordinator::spawn_with_options(vec![d0, p0], start_opts).unwrap();
        let o = boot.waiter.wait().unwrap();
        assert!(!o.was_clean && o.recovered_regions == created.regions_to_sync);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }
}

#[test]
fn host_placement_add_data_disks_adopt_fresh_and_raw_refusal() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d1_gpt = dir.path().join("d1_gpt.img");
    let d2_fresh = dir.path().join("d2_fresh.img");
    let d3_raw = dir.path().join("d3_raw.img");
    let disk_len: u64 = 4 << 20;
    for p in [&d0, &p0, &d1_gpt, &d2_fresh, &d3_raw] {
        make_disk(p, disk_len);
    }

    // Format d1_gpt with an existing 1 MiB GPT Partition 1 + XFS magic.
    let (p1_uuid_str, p1_len) = {
        let p1_first_lba = (512 << 10) / 512;
        let p1_last_lba = ((1536 << 10) / 512) - 1;
        let (_dg_str, p1_uuid_str, _) = write_test_gpt_p1(
            &d1_gpt,
            disk_len,
            p1_first_lba,
            p1_last_lba,
            0,
            "host-adopt-d1",
        );
        stamp_xfs_magic(&d1_gpt, p1_first_lba * 512, &[0x44; 16]);
        (p1_uuid_str, (p1_last_lba - p1_first_lba + 1) * 512)
    };
    let d1_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();

    let created = format_pool_with_options(
        "hostgrow",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    // 1. Add d1_gpt with DataInitMode::Adopt (zero writes to existing GPT disk).
    let rep1 = add_data_disks_with_options(
        "hostgrow",
        &[d0.clone(), p0.clone()],
        std::slice::from_ref(&d1_gpt),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        },
    )
    .unwrap();
    assert_eq!(rep1.seqno, 2);
    assert!(rep1.parity_marked > 0);
    assert_eq!(rep1.added[0].0, "data-1");
    let d1_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();
    assert_eq!(
        d1_sha_after, d1_sha_before,
        "Host Adopt add must modify 0 bytes on newly added GPT disk"
    );

    let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
    let env1 = read_verified_config_img(&cfg_path).unwrap();
    assert_eq!(env1.seqno, 2);
    let d1_meta = env1
        .meta
        .members
        .iter()
        .find(|m| m.label() == "data-1")
        .unwrap();
    assert!(!d1_meta.has_config());
    assert_eq!(d1_meta.usable_bytes, p1_len);
    assert_eq!(d1_meta.part_uuid.to_string(), p1_uuid_str);

    // 2. Add blank d2_fresh with DataInitMode::Fresh -> formats GPT P1 ONLY (no P2).
    let rep2 = add_data_disks_with_options(
        "hostgrow",
        &[d0.clone(), d1_gpt.clone(), p0.clone()],
        std::slice::from_ref(&d2_fresh),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        },
    )
    .unwrap();
    assert_eq!(rep2.seqno, 3);
    assert_eq!(rep2.added[0].0, "data-2");
    let d2_layout = find_member_gpt_layout(&d2_fresh).unwrap().unwrap();
    assert_eq!(d2_layout.partition_count, 1);

    // 3. Adding an unpartitioned raw disk with Adopt is refused cleanly.
    let err_raw = add_data_disks_with_options(
        "hostgrow",
        &[d0.clone(), d1_gpt.clone(), d2_fresh.clone(), p0.clone()],
        std::slice::from_ref(&d3_raw),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir),
        },
    )
    .err()
    .expect("raw adopt add must be refused");
    assert!(
        format!("{err_raw:#}").contains("valid UEFI GPT"),
        "unexpected raw add error: {err_raw:#}"
    );

    let p0_guid = created
        .disks
        .iter()
        .find(|d| d.label == "parity-0")
        .unwrap()
        .guid;
    let ipath = pool_intent_path(&pools_dir, &created.array_guid.to_hex(), &p0_guid.to_hex());
    let idev = FileDev::open(&ipath, false).unwrap();
    let intent = smol::block_on(open_parity_intent(
        idev,
        *created.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .expect("valid host intent log");
    assert!(!intent.was_clean_shutdown());
    assert_eq!(intent.dirty_regions().len() as u64, rep2.regions_to_sync);

    let lp = open_pool_in(
        "hostgrow",
        &[d0, d1_gpt, d2_fresh, p0],
        std::slice::from_ref(&pools_dir),
    )
    .unwrap();
    assert_eq!(lp.seqno, 3);
    assert_eq!(lp.disks.len(), 4);
}

#[test]
fn host_add_data_disks_refuses_undersized_parity() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d_big = dir.path().join("d_big.img");
    make_gpt_disk(&d0, 4 << 20, "d0");
    make_disk(&p0, 4 << 20);
    make_gpt_disk(&d_big, 8 << 20, "d_big");
    let d_big_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();

    let created = format_pool_with_options(
        "hostsmallp",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let err = add_data_disks_with_options(
        "hostsmallp",
        &[d0, p0],
        std::slice::from_ref(&d_big),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(dir.path().join("run")),
        },
    )
    .err()
    .expect("undersized Ok parity must be refused");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("parity member parity-0 is too small for the grown array"),
        "unexpected error: {msg}"
    );

    let d_big_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();
    assert_eq!(d_big_sha_after, d_big_sha_before);

    let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
    let env = read_verified_config_img(&cfg_path).unwrap();
    assert_eq!(env.seqno, 1);
    assert_eq!(env.meta.members.len(), 2);
}

#[test]
fn allocate_data_slots_picks_lowest_unused_in_range() {
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN};
    use ferraid_core::parity::ParityKind;
    let mk = |role: MemberRole, slot: u8, seed: u8| {
        let pu = PayloadPartUuid::try_from(Guid([seed; 16])).unwrap();
        match role {
            MemberRole::Data => MemberMeta::new_data(
                pu,
                DataSlot::new(slot).unwrap(),
                MemberState::Ok,
                1 << 20,
                None,
            ),
            MemberRole::Parity => MemberMeta::new_parity(
                pu,
                ParityKind::try_from(slot).unwrap(),
                MemberState::Ok,
                1 << 20,
                0,
                None,
                None,
            ),
        }
    };
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(Guid([0xAA; 16])).unwrap(),
        array_name: PoolName::new("slots").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members: vec![
            mk(MemberRole::Data, 0, 1),
            mk(MemberRole::Data, 2, 2),
            mk(MemberRole::Parity, 1, 3), // parity slot 1 must NOT block data slot 1
        ],
        lineage: Vec::new(),
    };
    assert_eq!(allocate_data_slots(&meta, 2).unwrap(), vec![1, 3]);
}

#[test]
fn p0_7_remove_wipe_handles_absent_precommit_and_non_config_stale_header() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    for p in [&d0, &p0, &p1] {
        make_disk(p, DISK_LEN);
    }

    let created = format_pool_with_options(
        "hostwipe",
        std::slice::from_ref(&d0),
        &[p0.clone(), p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Absent member with `--wipe-metadata` fails pre-commit without bumping seqno.
    let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
    let seq_before = read_verified_config_img(&cfg_path).unwrap().seqno;
    let err_absent = remove_disk_with_wipe(
        "hostwipe",
        &[d0.clone(), p0.clone()], // p1 omitted
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        },
    )
    .err()
    .expect("absent --wipe-metadata must fail pre-commit");
    assert!(
        format!("{err_absent:#}").contains("not attached"),
        "got: {err_absent:#}"
    );
    assert_eq!(
        read_verified_config_img(&cfg_path).unwrap().seqno,
        seq_before
    );

    // 2. In-lock wipe is enforced structurally: `remove_disk_inner` borrows
    //    `&ExclusiveBacking<ReadWrite>` from `lp._locks` while `locked._pool_lock`
    //    is still alive. Here we append a realistic dedicated `FERRAID_INTENT_TYPE_GUID`
    //    partition (preserving the primary GPT!) carrying a sealed header for the pool,
    //    remove `!has_config` parity-1 with `wipe = true`, and assert it is wiped cleanly.
    let (intent_off, intent_len) = {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p1)
            .unwrap();
        let tbl = ferraid_datapath::disk::gpt::read_gpt_at(&f, DISK_LEN, 512, 1)
            .unwrap()
            .expect("parity-1 GPT");
        let mut parts = tbl.partitions.clone();
        let last_end = parts.iter().map(|p| p.last_lba).max().unwrap();
        let i_first = (last_end + 1).div_ceil(2048) * 2048;
        let usable_last = tbl.last_usable_lba;
        let intent_sectors = ((usable_last - i_first + 1) / 8) * 8;
        let i_last = i_first + intent_sectors.min((1 << 20) / 512) - 1;
        let ipu = [0x44u8; 16];
        parts.push(ferraid_datapath::disk::gpt::GptPartition {
            part_num: 2,
            type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: ipu,
            first_lba: i_first,
            last_lba: i_last,
            attributes: 0,
            name: "stale-intent".into(),
        });
        ferraid_datapath::disk::gpt::write_gpt_layout(&f, DISK_LEN, 512, tbl.disk_guid, &parts)
            .unwrap();
        (i_first * 512, (i_last - i_first + 1) * 512)
    };
    {
        let p1_slice = FileDev::open(&p1, true)
            .unwrap()
            .slice(intent_off, intent_len)
            .unwrap();
        let ip = intent_params_with_epoch(
            *created.array_guid.as_bytes(),
            [0x44; 16],
            REGION,
            8 << 20,
            0,
        );
        smol::block_on(IntentLog::create(p1_slice, ip)).unwrap();
    }
    let rep = remove_disk_with_wipe(
        "hostwipe",
        &[d0, p0, p1.clone()],
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![pools_dir],
            intent_log_dir: None,
            run_dir: Some(run_dir),
        },
    )
    .unwrap();
    assert!(!rep.removed.has_config());
    assert!(
        rep.wiped,
        "stale intent partition on !has_config member must be wiped"
    );
    assert!(rep.wipe_errors.is_empty(), "errors: {:?}", rep.wipe_errors);
    assert_eq!(rep.wiped_paths.len(), 1);
    let p1_slice = FileDev::open(&p1, false)
        .unwrap()
        .slice(intent_off, intent_len)
        .unwrap();
    assert!(
        smol::block_on(open_parity_intent(
            p1_slice,
            *created.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_none(),
        "stale dedicated intent header must be zeroed"
    );
}

#[test]
fn f1_remove_wipe_isolates_shared_disk_sibling_intent_and_p2() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    let shared = dir.path().join("shared_intent.img");
    for p in [&d0, &p0, &p1] {
        make_disk(p, DISK_LEN);
    }
    make_disk(&shared, 8 << 20);

    let created = format_pool_with_options(
        "sharedwipe",
        std::slice::from_ref(&d0),
        &[p0.clone(), p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let p0_guid = created.disks[1].guid;
    let p1_guid = created.disks[2].guid;
    let p0_intent_pu = PartUuid::try_from(Guid([0x51; 16])).unwrap();
    let p1_intent_pu = PartUuid::try_from(Guid([0x52; 16])).unwrap();
    let foreign_meta_pu = PartUuid::try_from(Guid([0x53; 16])).unwrap();

    // Build a shared GPT disk carrying parity-0's intent, parity-1's intent, AND
    // a foreign pool's P2 replica — removing parity-1 must wipe ONLY parity-1's intent.
    let i0_off = 1u64 << 20;
    let i1_off = 2u64 << 20;
    let fm_off = 3u64 << 20;
    let part_len = 1u64 << 20;
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shared)
            .unwrap();
        let parts = vec![
            ferraid_datapath::disk::gpt::GptPartition {
                part_num: 1,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: *p0_intent_pu.as_bytes(),
                first_lba: i0_off / 512,
                last_lba: (i0_off + part_len) / 512 - 1,
                attributes: 0,
                name: "p0-intent".into(),
            },
            ferraid_datapath::disk::gpt::GptPartition {
                part_num: 2,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: *p1_intent_pu.as_bytes(),
                first_lba: i1_off / 512,
                last_lba: (i1_off + part_len) / 512 - 1,
                attributes: 0,
                name: "p1-intent".into(),
            },
            ferraid_datapath::disk::gpt::GptPartition {
                part_num: 3,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: *foreign_meta_pu.as_bytes(),
                first_lba: fm_off / 512,
                last_lba: (fm_off + part_len) / 512 - 1,
                attributes: 0,
                name: "foreign-meta".into(),
            },
        ];
        let tbl =
            ferraid_datapath::disk::gpt::write_gpt_layout(&f, 8 << 20, 512, [0x99; 16], &parts)
                .unwrap();
        let fdev = FileDev::from_file(f).unwrap();
        let p0_pu = tbl
            .find_by_part_uuid(p0_intent_pu)
            .unwrap()
            .part_uuid_typed()
            .unwrap();
        let p1_pu = tbl
            .find_by_part_uuid(p1_intent_pu)
            .unwrap()
            .part_uuid_typed()
            .unwrap();
        let fm_pu = tbl
            .find_by_part_uuid(foreign_meta_pu)
            .unwrap()
            .part_uuid_typed()
            .unwrap();
        let ip0 = intent_params_with_epoch(
            *created.array_guid.as_bytes(),
            *p0_guid.as_bytes(),
            REGION,
            created.parity_cover,
            0,
        );
        let ip1 = intent_params_with_epoch(
            *created.array_guid.as_bytes(),
            *p1_guid.as_bytes(),
            REGION,
            created.parity_cover,
            0,
        );
        smol::block_on(IntentLog::create(
            fdev.slice(i0_off, part_len).unwrap(),
            ip0,
        ))
        .unwrap();
        smol::block_on(IntentLog::create(
            fdev.slice(i1_off, part_len).unwrap(),
            ip1,
        ))
        .unwrap();

        let mut foreign_meta = open_pool_in(
            "sharedwipe",
            &[d0.clone(), p0.clone(), p1.clone()],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap()
        .meta;
        foreign_meta.array_guid = PoolGuid::try_from(Guid([0xEE; 16])).unwrap();
        foreign_meta.array_name = PoolName::new("otherpool").unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(
                fdev.slice(fm_off, part_len).unwrap(),
                ReplicaId::Disk(MetaPartUuid::from_guid(fm_pu.as_guid()).unwrap()),
            )],
            foreign_meta,
        ))
        .unwrap();

        // Record both dedicated intent UUIDs in the pool config.
        let mut lp = open_pool_in(
            "sharedwipe",
            &[d0.clone(), p0.clone(), p1.clone()],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "attach intents", |m| {
            for mm in &mut m.members {
                if mm.part_uuid.as_guid() == p0_guid
                    && let ferraid_core::meta::MemberRoleSpec::Parity {
                        intent_part_uuid, ..
                    } = &mut mm.role_spec
                {
                    *intent_part_uuid = Some(
                        ferraid_core::meta::IntentPartUuid::from_guid(p0_pu.as_guid()).unwrap(),
                    );
                } else if mm.part_uuid.as_guid() == p1_guid
                    && let ferraid_core::meta::MemberRoleSpec::Parity {
                        intent_part_uuid, ..
                    } = &mut mm.role_spec
                {
                    *intent_part_uuid = Some(
                        ferraid_core::meta::IntentPartUuid::from_guid(p1_pu.as_guid()).unwrap(),
                    );
                }
            }
        })
        .unwrap();
    }

    // First verify the low-level slice wiper isolates sibling intent AND a
    // foreign pool's P2 on the same shared disk (open_pool_locked itself
    // fails closed on explicit mixed-pool device lists via reject_other_disk_pools).
    {
        let lock = ferraid_datapath::disk::device::open_exclusive_backing::<
            ferraid_datapath::disk::device::ReadWrite,
        >(&shared)
        .unwrap();
        let p0_pu = p0_intent_pu;
        let p1_pu = p1_intent_pu;
        let scope = ferraid_datapath::disk::member_format::WipeScope {
            array_guid: created.array_guid,
            target_part_uuids: BTreeSet::from([p1_pu]),
            keep_part_uuids: BTreeSet::from([p0_pu]),
            allow_unowned_pool_headers: false,
        };
        assert!(
            ferraid_datapath::disk::member_format::wipe_member_slices_locked(&lock, &scope)
                .unwrap()
        );
        let sf = FileDev::open(&shared, false).unwrap();
        assert!(
            smol::block_on(open_parity_intent(
                sf.slice(i1_off, part_len).unwrap(),
                *created.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_none(),
            "removed parity-1 intent MUST be wiped"
        );
        assert!(
            smol::block_on(open_parity_intent(
                sf.slice(i0_off, part_len).unwrap(),
                *created.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_some(),
            "active sibling parity-0 intent MUST remain intact"
        );
        let foreign_cfg = smol::block_on(read_best(&sf.slice(fm_off, part_len).unwrap(), None))
            .unwrap()
            .expect("foreign P2 MUST remain intact");
        assert_eq!(foreign_cfg.meta.array_name, "otherpool");
    }

    // Now recreate parity-1's intent without the foreign P2 (single-pool
    // shared intent disk) and run remove_disk_with_wipe end-to-end.
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shared)
            .unwrap();
        let parts = vec![
            ferraid_datapath::disk::gpt::GptPartition {
                part_num: 1,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: *p0_intent_pu.as_bytes(),
                first_lba: i0_off / 512,
                last_lba: (i0_off + part_len) / 512 - 1,
                attributes: 0,
                name: "p0-intent".into(),
            },
            ferraid_datapath::disk::gpt::GptPartition {
                part_num: 2,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: *p1_intent_pu.as_bytes(),
                first_lba: i1_off / 512,
                last_lba: (i1_off + part_len) / 512 - 1,
                attributes: 0,
                name: "p1-intent".into(),
            },
        ];
        ferraid_datapath::disk::gpt::write_gpt_layout(&f, 8 << 20, 512, [0x99; 16], &parts)
            .unwrap();
        let fdev = FileDev::from_file(f).unwrap();
        let ip1 = intent_params_with_epoch(
            *created.array_guid.as_bytes(),
            *p1_guid.as_bytes(),
            REGION,
            created.parity_cover,
            0,
        );
        smol::block_on(IntentLog::create(
            fdev.slice(i1_off, part_len).unwrap(),
            ip1,
        ))
        .unwrap();
        let ip0 = intent_params_with_epoch(
            *created.array_guid.as_bytes(),
            *p0_guid.as_bytes(),
            REGION,
            created.parity_cover,
            0,
        );
        smol::block_on(IntentLog::create(
            fdev.slice(i0_off, part_len).unwrap(),
            ip0,
        ))
        .unwrap();
    }

    let rep = remove_disk_with_wipe(
        "sharedwipe",
        &[d0, p0, p1, shared.clone()],
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![pools_dir],
            intent_log_dir: None,
            run_dir: Some(run_dir),
        },
    )
    .unwrap();
    assert!(rep.wiped);
    assert!(rep.wipe_errors.is_empty(), "errors: {:?}", rep.wipe_errors);
    assert!(
        rep.wiped_paths
            .iter()
            .any(|p| p.file_name() == shared.file_name()),
        "wiped_paths must include actual external intent device: {:?}",
        rep.wiped_paths
    );

    let sf = FileDev::open(&shared, false).unwrap();
    assert!(
        smol::block_on(open_parity_intent(
            sf.slice(i1_off, part_len).unwrap(),
            *created.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_none(),
        "removed parity-1 intent MUST be wiped"
    );
    assert!(
        smol::block_on(open_parity_intent(
            sf.slice(i0_off, part_len).unwrap(),
            *created.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_some(),
        "active sibling parity-0 intent MUST remain intact"
    );
}

#[test]
fn p2_d10_d11_d12_import_local_stale_intent_rename_collision_and_rebind_dup_uuid() {
    let dir = tempdir();
    let pools_a = dir.path().join("pools_a");
    let pools_b = dir.path().join("pools_b");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d0_alt = dir.path().join("d0_alt.img");
    let d1_host = dir.path().join("d1_host.img");
    let p0_host = dir.path().join("p0_host.img");
    for p in [&d0, &p0, &d0_alt, &d1_host, &p0_host] {
        make_disk(p, DISK_LEN);
    }

    // Pool A (`alpha`) with All placement.
    let alpha = format_pool_with_options(
        "alpha",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_a.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // P2-D10: re-importing an already-local pool is rejected.
    let err_local = import_pool(
        "alpha",
        &[d0.clone(), p0.clone()],
        None,
        false,
        std::slice::from_ref(&pools_a),
        Some(&run_dir),
    )
    .expect_err("re-importing local pool must fail");
    assert!(
        format!("{err_local:#}").contains("already local"),
        "got: {err_local:#}"
    );

    // P2-D10: `import_pool(..., assume_clean = true)` overwrites stale dirty/wrong-epoch intent file.
    let p0_guid = alpha.disks[1].guid;
    let stale_ipath = pool_intent_path(&pools_b, &alpha.array_guid.to_hex(), &p0_guid.to_hex());
    ferraid_datapath::disk::member_format::ensure_external_intent_file(&stale_ipath, 1 << 20)
        .unwrap();
    {
        let stale_dev = FileDev::open(&stale_ipath, true).unwrap();
        let stale_ip = intent_params_with_epoch(
            *alpha.array_guid.as_bytes(),
            *p0_guid.as_bytes(),
            REGION,
            alpha.parity_cover,
            99, // wrong stale epoch
        );
        let log = smol::block_on(IntentLog::create(stale_dev, stale_ip)).unwrap();
        smol::block_on(log.mark_dirty(0..1)).unwrap();
        assert!(!log.was_clean_shutdown());
    }
    let imp = import_pool(
        "alpha",
        &[d0.clone(), p0.clone()],
        None,
        true,
        std::slice::from_ref(&pools_b),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(imp.epochs_bumped, 0);
    let idev = FileDev::open(&stale_ipath, false).unwrap();
    let reopened_intent =
        smol::block_on(open_parity_intent(idev, *alpha.array_guid.as_bytes(), None))
            .unwrap()
            .expect("valid overwritten intent");
    assert!(reopened_intent.was_clean_shutdown());
    assert_eq!(reopened_intent.params().parity_epoch(), 0);

    // Pool B (`beta`) in `pools_a` with Host placement for rename collision & rebind tests.
    let first_lba = (1 << 20) / 512;
    let last_lba = (17 << 20) / 512 - 1;
    let alt_last_lba = (19 << 20) / 512 - 1;
    write_test_gpt_p1(&d1_host, DISK_LEN, first_lba, last_lba, 0, "beta-d0");
    write_test_gpt_p1(&d0_alt, DISK_LEN, first_lba, alt_last_lba, 0, "alt-d0");
    format_pool_with_options(
        "beta",
        std::slice::from_ref(&d1_host),
        std::slice::from_ref(&p0_host),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![pools_a.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // P2-D11: renaming `beta` -> `alpha` collides with existing local pool `alpha`.
    let err_rename = rename_pool_offline(
        "beta",
        "alpha",
        &[d1_host.clone(), p0_host.clone()],
        std::slice::from_ref(&pools_a),
        Some(&run_dir),
    )
    .expect_err("rename collision must fail");
    assert!(
        format!("{err_rename:#}").contains("already uses that name"),
        "got: {err_rename:#}"
    );

    // P2-D12: rebinding two members to distinct backing files carrying the same
    // GPT `part_uuid` violates global UUID uniqueness and fails `preview.validate()`.
    let d0_alt_dup = dir.path().join("d0_alt_dup.img");
    std::fs::copy(&d0_alt, &d0_alt_dup).unwrap();
    let err_dup_uuid = rebind_disks_with_devices(
        "beta",
        &[d1_host, p0_host],
        &[("data-0".into(), d0_alt), ("parity-0".into(), d0_alt_dup)],
        std::slice::from_ref(&pools_a),
        true,
        Some(&run_dir),
    )
    .expect_err("duplicate target part_uuid must fail");
    assert!(
        format!("{err_dup_uuid:#}").contains("invalid pool config")
            && format!("{err_dup_uuid:#}").contains("duplicate"),
        "got: {err_dup_uuid:#}"
    );
}

#[test]
fn f18_rebind_parity_role_and_import_epoch_overflow_propagate() {
    let dir = tempdir();
    let pools_a = dir.path().join("pools_a");
    let pools_b = dir.path().join("pools_b");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p0_new = dir.path().join("p0_new.img");
    let p0_xfs = dir.path().join("p0_xfs.img");
    for p in [&d0, &p0, &p0_new, &p0_xfs] {
        make_disk(p, DISK_LEN);
    }
    let first_lba = (1 << 20) / 512;
    let last_lba = (19 << 20) / 512 - 1;
    write_test_gpt_p1(&p0_new, DISK_LEN, first_lba, last_lba, 0, "p0-new");
    write_test_gpt_p1(&p0_xfs, DISK_LEN, first_lba, last_lba, 0, "p0-xfs");
    stamp_xfs_magic(&p0_xfs, 1 << 20, &[0x66; 16]);

    // Host-placement pool: parity-0 has `has_config == false`, eligible for rebind.
    format_pool_with_options(
        "parrebind",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dirs: vec![pools_a.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // P2-D12: `TargetRole::Parity` refuses unforced foreign XFS target (unlike DataAdd+adopt).
    let err_xfs = rebind_disks_with_devices(
        "parrebind",
        &[d0.clone(), p0.clone()],
        &[("parity-0".into(), p0_xfs)],
        std::slice::from_ref(&pools_a),
        false,
        Some(&run_dir),
    )
    .expect_err("parity rebind onto foreign XFS without --force must fail");
    assert!(
        format!("{err_xfs:#}").contains("pre-flight check failed"),
        "got: {err_xfs:#}"
    );

    // With `force = true`, parity rebind succeeds.
    let rep = rebind_disks_with_devices(
        "parrebind",
        &[d0, p0],
        &[("parity-0".into(), p0_new)],
        std::slice::from_ref(&pools_a),
        true,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep.rebound[0].0, "parity-0");

    // P2-D10: `import_pool` propagates `bump_all_parity_epochs` overflow (`u64::MAX`)
    // via `try_update` and rolls back newly created host `config.img`.
    let id0 = dir.path().join("id0.img");
    let ip0 = dir.path().join("ip0.img");
    make_disk(&id0, DISK_LEN);
    make_disk(&ip0, DISK_LEN);
    let ov = format_pool_with_options(
        "epochmax",
        std::slice::from_ref(&id0),
        std::slice::from_ref(&ip0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_a.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    {
        let mut lp = open_pool_in(
            "epochmax",
            &[id0.clone(), ip0.clone()],
            std::slice::from_ref(&pools_a),
        )
        .unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "max epoch", |m| {
            for mm in &mut m.members {
                if let ferraid_core::meta::MemberRoleSpec::Parity { parity_epoch, .. } =
                    &mut mm.role_spec
                {
                    *parity_epoch = u64::MAX;
                }
            }
        })
        .unwrap();
    }
    let err_ov = import_pool(
        "epochmax",
        &[id0, ip0],
        None,
        false,
        std::slice::from_ref(&pools_b),
        Some(&run_dir),
    )
    .expect_err("parity_epoch u64::MAX overflow must propagate");
    assert!(
        format!("{err_ov:#}").contains("parity_epoch overflow"),
        "got: {err_ov:#}"
    );
    assert_eq!(
        classify_pool_locality(ov.array_guid, &[pools_b]),
        PoolLocality::Foreign
    );
}

#[test]
fn f8c_remove_post_commit_wipe_error_preserves_report_and_runs_cleanup() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let intent_dir = dir.path().join("intent");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    for p in [&d0, &p0, &p1] {
        make_disk(p, DISK_LEN);
    }

    let created = format_pool_with_options(
        "wiperr",
        std::slice::from_ref(&d0),
        &[p0.clone(), p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dirs: vec![pools_dir.clone()],
            intent_log_dir: Some(intent_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let p1_guid = created.disks[2].guid;
    let pool_id = created.array_guid.to_hex();
    let cfg_path = host_config_path(&pools_dir.join(&pool_id));
    let seq_before = read_verified_config_img(&cfg_path).unwrap().seqno;
    let ipath = pool_intent_path(&intent_dir, &pool_id, &p1_guid.to_hex());
    assert!(ipath.exists(), "host intent file for parity-1 must exist");

    let rstate_path = rebuild_state_path(&intent_dir, &pool_id);
    let rstate = ferraid_core::rebuild_state::RebuildState {
        array_guid: PoolGuid::try_new(created.array_guid).unwrap(),
        member_role: MemberRole::Parity,
        clean_pause: false,
        old_part_uuid: PayloadPartUuid::try_new(p1_guid).unwrap(),
        new_part_uuid: PayloadPartUuid::from_bytes([0x56; 16]).unwrap(),
        new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x78; 16]).unwrap()),
        new_intent_part_uuid: Some(
            ferraid_core::meta::IntentPartUuid::from_bytes([0x9a; 16]).unwrap(),
        ),
        cursor_granule: 7,
        parity_epoch: 0,
    };
    ferraid_datapath::disk::rebuild_state::write_rebuild_state(&rstate_path, &rstate).unwrap();
    assert!(rstate_path.exists());

    let rep = remove_disk_inner_with_wiper(
        "wiperr",
        &[d0, p0, p1.clone()],
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![pools_dir],
            intent_log_dir: Some(intent_dir),
            run_dir: Some(run_dir),
        },
        None,
        |_rw, _scope| bail!("simulated wipe EIO"),
    )
    .expect("post-commit wipe failure must still return Ok(RemoveReport)");

    assert!(!rep.wiped);
    assert!(rep.wiped_paths.is_empty());
    assert_eq!(rep.wipe_errors.len(), 1);
    assert_eq!(
        rep.wipe_errors[0].0.file_name(),
        p1.file_name(),
        "unexpected wipe_errors: {:?}",
        rep.wipe_errors
    );
    assert!(
        rep.wipe_errors[0].1.contains("simulated wipe EIO"),
        "unexpected wipe_errors: {:?}",
        rep.wipe_errors
    );
    assert!(rep.seqno > seq_before, "removal must have committed");
    let after = read_verified_config_img(&cfg_path).unwrap();
    assert_eq!(after.seqno, rep.seqno);
    assert!(
        after
            .meta
            .members
            .iter()
            .all(|m| m.part_uuid.as_guid() != p1_guid),
        "removed parity-1 must be absent from committed config"
    );
    assert!(
        !rstate_path.exists(),
        "rebuild.state cleanup must run despite post-commit wipe error"
    );
    assert!(
        !ipath.exists(),
        "obsolete host intent cleanup must run despite post-commit wipe error"
    );
}

#[test]
fn f9_wipe_devices_for_pool_rejects_unowned_or_mixed_and_wipes_intent_only() {
    let dir = tempdir();
    let pools_a = dir.path().join("pools_a");
    let pools_b = dir.path().join("pools_b");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d1 = dir.path().join("d1.img");
    let p1 = dir.path().join("p1.img");
    let blank = dir.path().join("blank.img");
    let intent_only = dir.path().join("intent_only.img");
    for p in [&d0, &p0, &d1, &p1, &blank] {
        make_disk(p, DISK_LEN);
    }
    make_disk(&intent_only, 4 << 20);

    let alpha = format_pool_with_options(
        "wipea",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_a],
            ..Default::default()
        },
    )
    .unwrap();
    format_pool_with_options(
        "wipeb",
        std::slice::from_ref(&d1),
        std::slice::from_ref(&p1),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_b],
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Blank/unowned disk paired with pool disk MUST be refused.
    let err_blank = wipe_devices_for_pool(&[d0.clone(), blank], "wipea", &[], Some(&run_dir))
        .expect_err("unowned disk must be refused");
    assert!(
        format!("{err_blank:#}").contains("no authenticated ferraid"),
        "got: {err_blank:#}"
    );

    // 2. Mixed pools MUST be refused.
    let err_mix = wipe_devices_for_pool(&[d0, d1], "wipea", &[], Some(&run_dir))
        .expect_err("mixed pool devices must be refused");
    assert!(
        format!("{err_mix:#}").contains("multiple pools"),
        "got: {err_mix:#}"
    );

    // 3. Valid intent-only disk owned by `alpha` wipes cleanly when confirmed by GUID.
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&intent_only)
            .unwrap();
        let parts = vec![ferraid_datapath::disk::gpt::GptPartition {
            part_num: 1,
            type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: [0x61; 16],
            first_lba: (1 << 20) / 512,
            last_lba: (2 << 20) / 512 - 1,
            attributes: 0,
            name: "intent-only".into(),
        }];
        ferraid_datapath::disk::gpt::write_gpt_layout(&f, 4 << 20, 512, [0x62; 16], &parts)
            .unwrap();
        let fdev = FileDev::from_file(f)
            .unwrap()
            .slice(1 << 20, 1 << 20)
            .unwrap();
        let ip = intent_params_with_epoch(
            *alpha.array_guid.as_bytes(),
            [0x63; 16],
            REGION,
            alpha.parity_cover,
            0,
        );
        smol::block_on(IntentLog::create(fdev, ip)).unwrap();
    }
    let wrep = wipe_devices_for_pool(
        std::slice::from_ref(&intent_only),
        &alpha.array_guid.to_hex(),
        &[],
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(wrep.pool_guid, alpha.array_guid);
    assert_eq!(wrep.wiped_devices, vec![intent_only.clone()]);
    let islice = FileDev::open(&intent_only, false)
        .unwrap()
        .slice(1 << 20, 1 << 20)
        .unwrap();
    assert!(
        smol::block_on(open_parity_intent(
            islice,
            *alpha.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_none()
    );
}

#[test]
fn p1_10_add_with_unwritable_intent_dir_leaves_new_disk_untouched() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d1_new = dir.path().join("d1_new.img");
    for p in [&d0, &p0, &d1_new] {
        make_disk(p, DISK_LEN);
    }
    format_pool_with_options(
        "addstage",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let before = std::fs::read(&d1_new).unwrap();
    let blocked_intent = dir.path().join("blocked_intent");
    std::fs::write(&blocked_intent, b"not-a-dir").unwrap();

    assert!(
        add_data_disks_with_options(
            "addstage",
            &[d0, p0],
            std::slice::from_ref(&d1_new),
            &AddOptions {
                data_init: DataInitMode::Fresh,
                force: false,
                host_config_dirs: vec![pools_dir],
                intent_log_dir: Some(blocked_intent),
                run_dir: Some(run_dir),
            },
        )
        .is_err()
    );
    assert_eq!(
        std::fs::read(&d1_new).unwrap(),
        before,
        "new disk must remain byte-for-byte untouched"
    );
}

#[test]
fn p2_d9_wipe_verifies_confirm_before_locking_and_p2_d10_import_rolls_back_on_error() {
    let dir = tempdir();
    let pools_src = dir.path().join("pools_src");
    let pools_ok = dir.path().join("pools_ok");
    let pools_bad = dir.path().join("pools_bad");
    let run_dir = dir.path().join("run");
    std::fs::write(&pools_bad, b"not-a-dir").unwrap();

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);
    let created = format_pool_with_options(
        "lockord",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![pools_src.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    // P2-D9: with BOTH device flock and pool.lock held, wrong `confirm_pool` must still
    // fail on the ownership mismatch (lockless probe + confirm runs before any lock!).
    let _dev_lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
    let lock_path = ferraid_datapath::disk::pool_lock::pool_lock_path(&run_dir, created.array_guid);
    let _pool_lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path).unwrap();
    let err_wrong = wipe_devices_for_pool(
        std::slice::from_ref(&d0),
        "wrongpool",
        std::slice::from_ref(&pools_src),
        Some(&run_dir),
    )
    .expect_err("wrong confirm_pool must fail before locking");
    assert!(
        format!("{err_wrong:#}").contains("not 'wrongpool'"),
        "got: {err_wrong:#}"
    );
    drop(_pool_lock);
    drop(_dev_lock);

    // P2-D10: if creating the second host `config.img` fails during `import_pool`, the
    // first newly created `config.img` and its pool subdir are rolled back so the pool
    // does not appear `Local` on retry.
    let err_imp = import_pool(
        "lockord",
        &[d0.clone(), p0.clone()],
        None,
        false,
        &[pools_ok.clone(), pools_bad],
        Some(&run_dir),
    )
    .expect_err("import with unwritable second host dir must fail");
    assert!(
        format!("{err_imp:#}").contains("create config.img dir")
            || format!("{err_imp:#}").contains("Not a directory"),
        "got: {err_imp:#}"
    );
    let rolled_back_dir = pools_ok.join(created.array_guid.to_hex());
    assert!(
        !rolled_back_dir.join(CONFIG_IMG_FILENAME).exists(),
        "newly created config.img must be rolled back on error"
    );
    assert!(
        !rolled_back_dir.exists(),
        "newly created pool dir must be rolled back on error"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, std::slice::from_ref(&pools_ok)),
        PoolLocality::Foreign
    );

    // F-8(b): `import_pool(..., assume_clean = true)` with a blocking intent path rolls
    // back host `config.img` BEFORE committing so the pool remains `Foreign`.
    let p0_guid = created.disks[1].guid;
    let blocking_intent =
        pool_intent_path(&pools_ok, &created.array_guid.to_hex(), &p0_guid.to_hex());
    std::fs::create_dir_all(&blocking_intent).unwrap();
    let err_clean = import_pool(
        "lockord",
        &[d0, p0],
        None,
        true,
        std::slice::from_ref(&pools_ok),
        Some(&run_dir),
    )
    .expect_err("assume_clean import with blocked intent file must fail");
    assert!(
        format!("{err_clean:#}").contains("external intent")
            || format!("{err_clean:#}").contains("directory"),
        "got: {err_clean:#}"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, &[pools_ok]),
        PoolLocality::Foreign
    );
}

#[test]
fn offline_plan_cas_rejects_stale_seqno_under_pool_lock() {
    use crate::control::errors::{ExitClass, classify_error};
    use ferraid_datapath::disk::planner::{PlanCas, PlanError, derive_offline_plan};
    use ferraid_proto::rpc::{ConfirmFlags, PlanAction};

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, 20 << 20);
    make_disk(&p0, 20 << 20);
    let created = format_pool_with_options(
        "caspool",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        4096,
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![host_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let devs = vec![d0.clone(), p0.clone()];
    let action = PlanAction::PoolRename {
        pool: "caspool".into(),
        new_name: "caspool2".into(),
    };
    let derived = derive_offline_plan(&action, &devs, 1, Some(created.array_guid), 0).unwrap();
    let cas = PlanCas::from_plan(
        action,
        devs.clone(),
        Some(created.array_guid),
        &derived.plan,
        ConfirmFlags::default(),
    );

    // Concurrent offline mutation bumps seqno 1 -> 2 before our rename acquires PoolLockGuard.
    recover_pool_offline(
        "caspool",
        &devs,
        std::slice::from_ref(&host_dir),
        Some(&run_dir),
    )
    .unwrap();

    let err = rename_pool_offline_with_cas(
        "caspool",
        "caspool2",
        &devs,
        std::slice::from_ref(&host_dir),
        Some(&run_dir),
        Some(&cas),
    )
    .unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<PlanError>(),
            Some(PlanError::StalePlan(_))
        ),
        "expected PlanError::StalePlan under lock, got: {err:#}"
    );
    assert_eq!(classify_error(&err).exit_class, ExitClass::Conflict);

    // Pool name remained unchanged (`caspool`) at seqno 2.
    let lp = open_pool_in("caspool", &devs, std::slice::from_ref(&host_dir)).unwrap();
    assert_eq!(lp.meta.array_name, "caspool");
    assert_eq!(lp.seqno, 2);
}

#[test]
fn offline_mutations_refuse_orphaned_ublk_json_with_conflict() {
    use crate::control::errors::{CliExitError, ExitClass, classify_error_exit};
    use ferraid_datapath::disk::pool_lock::{
        UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable, ublk_json_path,
        write_ublk_table,
    };

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let all_host = dir.path().join("all_host");
    let foreign_host = dir.path().join("foreign_host");
    let host_only = dir.path().join("host_only");
    for d in [&run_dir, &all_host, &foreign_host, &host_only] {
        std::fs::create_dir_all(d).unwrap();
    }

    // Pool A (`ConfigPlacement::All`, 1 data + 2 parity) covers add, remove,
    // rename, recover, wipe, and foreign import.
    let a_d0 = dir.path().join("a_d0.img");
    let a_d1_spare = dir.path().join("a_d1_spare.img");
    let a_p0 = dir.path().join("a_p0.img");
    let a_p1 = dir.path().join("a_p1.img");
    for p in [&a_d0, &a_d1_spare, &a_p0, &a_p1] {
        make_disk(p, DISK_LEN);
    }
    let a_created = format_pool_with_options(
        "orphana",
        std::slice::from_ref(&a_d0),
        &[a_p0.clone(), a_p1.clone()],
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![all_host.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let a_devs = vec![a_d0.clone(), a_p0.clone(), a_p1.clone()];

    // Pool B (`ConfigPlacement::Host`, 1 data + 1 parity) covers rebind_disks_with_cas.
    let b_d0 = dir.path().join("b_d0.img");
    let b_p0 = dir.path().join("b_p0.img");
    let b_d0_moved = dir.path().join("b_d0_moved.img");
    let b_len = 8u64 << 20;
    make_gpt_disk(&b_d0, b_len, "b_d0");
    make_disk(&b_p0, b_len);
    let (_, b_moved_p1_uuid, _) = make_gpt_disk(&b_d0_moved, b_len, "b_d0_moved");
    stamp_xfs_magic(&b_d0_moved, 1 << 20, &[0x33u8; 16]);
    let b_created = format_pool_with_options(
        "orphanb",
        std::slice::from_ref(&b_d0),
        std::slice::from_ref(&b_p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![host_only.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let b_devs = vec![b_d0.clone(), b_p0.clone()];

    let assert_conflict = |op: &str, err: anyhow::Error, expected_ublk: &Path, raw: &[u8]| {
        let cli_err = err
            .downcast_ref::<CliExitError>()
            .unwrap_or_else(|| panic!("{op}: expected CliExitError, got: {err:#}"));
        assert_eq!(cli_err.code, ExitClass::Conflict, "{op}: {err:#}");
        assert_eq!(
            classify_error_exit(&err),
            ExitClass::Conflict.code(),
            "{op}: exit code must be 3"
        );
        assert_eq!(
            std::fs::read(expected_ublk).unwrap(),
            raw,
            "{op}: ublk.json must remain untouched"
        );
    };

    let a_ublk = ublk_json_path(&run_dir, a_created.array_guid);
    let b_ublk = ublk_json_path(&run_dir, b_created.array_guid);

    // Check BOTH valid v2 JSON and corrupt JSON bytes in `ublk.json`.
    for mode in ["valid_v2", "corrupt_json"] {
        if mode == "valid_v2" {
            for (path, guid) in [
                (&a_ublk, a_created.array_guid),
                (&b_ublk, b_created.array_guid),
            ] {
                write_ublk_table(
                    path,
                    &UblkRecoveryTable {
                        schema_version: UBLK_TABLE_SCHEMA_VERSION,
                        pool_guid: guid.to_hex(),
                        recovery_reissue: true,
                        devices: vec![UblkDeviceEntry {
                            label: "data-0".into(),
                            dev_id: 0,
                            size_bytes: 1 << 20,
                        }],
                    },
                )
                .unwrap();
            }
        } else {
            for path in [&a_ublk, &b_ublk] {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"{ not valid json").unwrap();
            }
        }
        let a_raw = std::fs::read(&a_ublk).unwrap();
        let b_raw = std::fs::read(&b_ublk).unwrap();
        let a_p1_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&a_p1).unwrap()).into();

        // 1. add_data_disks_with_cas
        let err = add_data_disks_with_cas(
            "orphana",
            &a_devs,
            std::slice::from_ref(&a_d1_spare),
            &AddOptions {
                host_config_dirs: vec![all_host.clone()],
                run_dir: Some(run_dir.clone()),
                ..Default::default()
            },
            None,
        )
        .err()
        .expect("add_data_disks_with_cas must refuse orphaned ublk.json");
        assert_conflict(
            &format!("{mode}/add_data_disks_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 2. remove_disk_with_cas
        let err = remove_disk_with_cas(
            "orphana",
            &a_devs,
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![all_host.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
            None,
        )
        .err()
        .expect("remove_disk_with_cas must refuse orphaned ublk.json");
        assert_conflict(
            &format!("{mode}/remove_disk_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 3. rename_pool_offline_with_cas
        let err = rename_pool_offline_with_cas(
            "orphana",
            "orphana2",
            &a_devs,
            std::slice::from_ref(&all_host),
            Some(&run_dir),
            None,
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/rename_pool_offline_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 4. recover_pool_offline_with_cas
        let err = recover_pool_offline_with_cas(
            "orphana",
            &a_devs,
            std::slice::from_ref(&all_host),
            Some(&run_dir),
            None,
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/recover_pool_offline_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 5. wipe_devices_for_pool_with_cas
        let err = wipe_devices_for_pool_with_cas(
            std::slice::from_ref(&a_p1),
            "orphana",
            std::slice::from_ref(&all_host),
            Some(&run_dir),
            None,
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/wipe_devices_for_pool_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 6. import_pool_with_cas (against foreign host dir)
        let err = import_pool_with_cas(
            "orphana",
            &a_devs,
            None,
            false,
            std::slice::from_ref(&foreign_host),
            Some(&run_dir),
            None,
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/import_pool_with_cas"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 7. rebind_disks_with_cas (on Host-placement pool B)
        let err = rebind_disks_with_cas(
            "orphanb",
            &b_devs,
            &[("data-0".into(), b_d0_moved.clone())],
            std::slice::from_ref(&host_only),
            false,
            Some(&run_dir),
            None,
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/rebind_disks_with_cas"),
            err,
            &b_ublk,
            &b_raw,
        );

        // Verify zero mutations occurred on either pool or target devices.
        let lp_a = open_pool_in("orphana", &a_devs, std::slice::from_ref(&all_host)).unwrap();
        assert_eq!(lp_a.meta.array_name, "orphana");
        assert_eq!(lp_a.seqno, 1);
        assert_eq!(lp_a.meta.members.len(), 3);
        let a_p1_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&a_p1).unwrap()).into();
        assert_eq!(a_p1_sha_after, a_p1_sha_before);
        assert_eq!(
            classify_pool_locality(a_created.array_guid, std::slice::from_ref(&foreign_host)),
            PoolLocality::Foreign
        );
        let lp_b = open_pool_in("orphanb", &b_devs, std::slice::from_ref(&host_only)).unwrap();
        assert_eq!(lp_b.seqno, 1);
        assert_ne!(lp_b.meta.members[0].part_uuid.to_string(), b_moved_p1_uuid);
    }

    // Once `ublk.json` is removed, every offline mutation succeeds cleanly.
    std::fs::remove_file(&a_ublk).unwrap();
    std::fs::remove_file(&b_ublk).unwrap();

    let rec = recover_pool_offline_with_cas(
        "orphana",
        &a_devs,
        std::slice::from_ref(&all_host),
        Some(&run_dir),
        None,
    )
    .unwrap();
    assert_eq!(rec.new_seqno, 2);

    let ren = rename_pool_offline_with_cas(
        "orphana",
        "orphana2",
        &a_devs,
        std::slice::from_ref(&all_host),
        Some(&run_dir),
        None,
    )
    .unwrap();
    assert_eq!(ren.new_name, "orphana2");

    let added = add_data_disks_with_cas(
        "orphana2",
        &a_devs,
        std::slice::from_ref(&a_d1_spare),
        &AddOptions {
            host_config_dirs: vec![all_host.clone()],
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(added.added[0].0, "data-1");

    let a_devs_grown = vec![a_d0.clone(), a_d1_spare.clone(), a_p0.clone(), a_p1.clone()];
    let rm = remove_disk_with_cas(
        "orphana2",
        &a_devs_grown,
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dirs: vec![all_host.clone()],
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        },
        None,
    )
    .unwrap();
    assert_eq!(rm.removed.label(), "parity-1");

    let a_devs_after_rm = vec![a_d0, a_d1_spare, a_p0];
    let imp = import_pool_with_cas(
        "orphana2",
        &a_devs_after_rm,
        None,
        false,
        std::slice::from_ref(&foreign_host),
        Some(&run_dir),
        None,
    )
    .unwrap();
    assert!(imp.was_foreign);

    let reb = rebind_disks_with_cas(
        "orphanb",
        &b_devs,
        &[("data-0".into(), b_d0_moved)],
        std::slice::from_ref(&host_only),
        false,
        Some(&run_dir),
        None,
    )
    .unwrap();
    assert_eq!(reb.rebound[0].1.to_string(), b_moved_p1_uuid);

    // Format a small scratch member and verify wipe succeeds without ublk.json.
    let w_d0 = dir.path().join("w_d0.img");
    let w_p0 = dir.path().join("w_p0.img");
    make_disk(&w_d0, DISK_LEN);
    make_disk(&w_p0, DISK_LEN);
    format_pool_with_options(
        "wipeok",
        std::slice::from_ref(&w_d0),
        std::slice::from_ref(&w_p0),
        GRANULE,
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            host_config_dirs: vec![all_host.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let wiped = wipe_devices_for_pool_with_cas(
        std::slice::from_ref(&w_p0),
        "wipeok",
        std::slice::from_ref(&all_host),
        Some(&run_dir),
        None,
    )
    .unwrap();
    assert_eq!(wiped.wiped_devices.len(), 1);
}
