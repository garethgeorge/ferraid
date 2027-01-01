use super::grow::{allocate_data_slots, push_clear_data_impacts, validate_add_flags};
use super::remove::remove_disk_inner_with_wiper;
use super::*;
use crate::admin::pool_create::{
    CreateOptions, DataInitMode, FormatReport, format_pool_with_options,
};
use crate::test_support::{
    AttachedSet, make_disk, make_gpt_disk, stamp_xfs_magic, tempdir, write_test_gpt_p1,
};
use ferraid_core::config_store::read_best;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{
    ConfigPlacement, MemberMeta, MemberRole, MemberState, PartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::DataSlot;
use ferraid_datapath::disk::assemble::AssembleError;
use ferraid_datapath::disk::checkpoints::checkpoints_path;
use ferraid_datapath::disk::device::{ReadWrite, open_exclusive_backing};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::host_config::{
    CONFIG_IMG_FILENAME, host_config_path, read_verified_config_img,
};
use ferraid_datapath::disk::member_format::{find_member_gpt_layout, open_parity_intent};
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_datapath::disk::select::{PoolLocality, classify_pool_locality};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

fn open_p2_slice(path: &Path, rw: bool) -> FileDev {
    let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
    let dev = FileDev::open(path, rw).unwrap();
    dev.slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
        .unwrap()
}

fn open_p3_slice(path: &Path, rw: bool) -> FileDev {
    let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
    let dev = FileDev::open(path, rw).unwrap();
    dev.slice(layout.intent_start.unwrap(), layout.intent_len.unwrap())
        .unwrap()
}

fn mark_p3_intent_clean(parity_path: &Path, array_guid: Guid) {
    let idev = open_p3_slice(parity_path, true);
    let intent = smol::block_on(open_parity_intent(idev, *array_guid.as_bytes(), None))
        .unwrap()
        .expect("valid on-disk P3 intent");
    let all = intent.dirty_regions();
    if !all.is_empty() {
        smol::block_on(intent.clear_dirty(&all)).unwrap();
    }
    smol::block_on(intent.set_clean_shutdown()).unwrap();
    assert!(intent.was_clean_shutdown());
    assert!(intent.dirty_regions().is_empty());
}

const DISK_LEN: u64 = 20 << 20;
const REGION: u64 = 64 << 10;

fn create_pool_in(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    placement: ConfigPlacement,
    data_init: DataInitMode,
    host_dir: &Path,
) -> FormatReport {
    format_pool_with_options(
        name,
        data,
        parity,
        REGION,
        &CreateOptions {
            config_placement: placement,
            data_init,
            host_config_dir: Some(host_dir.to_path_buf()),
            ..Default::default()
        },
    )
    .unwrap()
}

fn make_disks(dir: &Path, names: &[&str], len: u64) -> Vec<PathBuf> {
    names
        .iter()
        .map(|n| {
            let p = dir.join(n);
            make_disk(&p, len);
            p
        })
        .collect()
}

#[test]
fn remove_parity_keeps_remaining_parity_clean_and_failed_data_marks_dirty() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};
    use ferraid_proto::rpc::PlanImpact;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, d1, p0, p1]: [PathBuf; 4] = make_disks(
        dir.path(),
        &["d0.img", "d1.img", "p0.img", "p1.img"],
        DISK_LEN,
    )
    .try_into()
    .unwrap();
    let created = create_pool_in(
        "tank",
        &[d0.clone(), d1.clone()],
        &[p0.clone(), p1.clone()],
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    // Mark parity-0's same-disk GPT Partition 3 intent log clean first.
    mark_p3_intent_clean(&p0, created.array_guid);

    let scan = ScanConfig::only_dir(dir.path());
    let rm_opts = RemoveOptions {
        host_config_dir: Some(pools_dir.clone()),
        intent_log_dir: None,
        run_dir: Some(run_dir.clone()),
    };
    let rm_parity_op = RemoveDiskOp {
        target: LocalPoolTarget {
            pool: "tank",
            scan: &scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        spec: "parity-1",
        wipe: true,
        opts: &rm_opts,
    };
    let rm_parity_plan = rm_parity_op.preview().unwrap();
    assert!(
        !rm_parity_plan
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::FullParityResync { .. })),
        "parity removal preview must omit FullParityResync: {:?}",
        rm_parity_plan.impacts
    );

    let rep = rm_parity_op.apply(Some(&rm_parity_plan)).unwrap();
    assert_eq!(rep.removed.label(), "parity-1");
    assert!(
        !rep.parity_resync,
        "parity removal must not trigger parity resync"
    );
    assert_eq!(rep.config_placement, ConfigPlacement::OnDisk);

    // Verify parity-1 Partition 2 ConfigPage AND Partition 3 intent slots were wiped cleanly.
    let p2_rep = smol::block_on(inspect_config_device(&open_p2_slice(&p1, false))).unwrap();
    assert!(p2_rep.active_slot.is_none());
    assert_eq!(
        p2_rep.slots,
        [SlotInspectStatus::Blank, SlotInspectStatus::Blank]
    );
    assert!(
        smol::block_on(open_parity_intent(
            open_p3_slice(&p1, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .is_none(),
        "parity-1 same-disk P3 intent must be wiped"
    );

    // Verify remaining parity-0 same-disk P3 intent log stays CLEAN (0 dirty regions).
    {
        let intent = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        assert!(intent.was_clean_shutdown());
        assert!(intent.dirty_regions().is_empty());
    }

    // Removing a failed data member MUST still emit FullParityResync and mark parity-0 ALL-DIRTY.
    {
        let mut lp = open_pool_in("tank", &scan, Some(&pools_dir)).unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "mark data-1 failed", |m| {
            for mm in &mut m.members {
                if mm.label() == "data-1" {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .unwrap();
    }
    let rm_data_op = RemoveDiskOp {
        target: LocalPoolTarget {
            pool: "tank",
            scan: &scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        spec: "data-1",
        wipe: false,
        opts: &rm_opts,
    };
    let rm_data_plan = rm_data_op.preview().unwrap();
    assert!(
        rm_data_plan
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::FullParityResync { bytes } if *bytes > 0)),
        "failed data removal preview must include FullParityResync: {:?}",
        rm_data_plan.impacts
    );
    let rep_data = rm_data_op.apply(Some(&rm_data_plan)).unwrap();
    assert_eq!(rep_data.removed.label(), "data-1");
    assert!(rep_data.parity_resync);
    let intent = smol::block_on(open_parity_intent(
        open_p3_slice(&p0, false),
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
    let [d0, d1, d2, p0, p1]: [PathBuf; 5] = make_disks(
        dir.path(),
        &["d0.img", "d1.img", "d2.img", "p0.img", "p1.img"],
        DISK_LEN,
    )
    .try_into()
    .unwrap();
    create_pool_in(
        "tank",
        &[d0.clone(), d1.clone(), d2.clone()],
        &[p0.clone(), p1.clone()],
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let all_scan = ScanConfig::only_dir(dir.path());
    {
        let mut lp = open_pool_in("tank", &all_scan, Some(&pools_dir)).unwrap();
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

    let attached = AttachedSet::new(&[&d0, &p0, &p1]);
    let rep = remove_disk_with_options(
        "tank",
        &attached.scan(),
        "data-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(dir.path().join("run")),
        },
    )
    .unwrap();
    assert_eq!(rep.removed.label(), "data-1");
    assert!(rep.parity_resync);

    let lp = open_pool_in("tank", &attached.scan(), Some(&pools_dir)).unwrap();
    let labels: Vec<String> = lp.meta.members.iter().map(MemberMeta::label).collect();
    assert_eq!(labels, vec!["data-0", "data-2", "parity-0", "parity-1"]);
}

#[test]
fn open_pool_skips_roll_forward_on_failed_disk() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let [d0, d1, p0]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "d1.img", "p0.img"], DISK_LEN)
            .try_into()
            .unwrap();
    let created = create_pool_in(
        "tank",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let scan = ScanConfig::only_dir(dir.path());
    {
        let mut lp = open_pool_in("tank", &scan, Some(&pools_dir)).unwrap();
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

    let lp = open_pool_in("tank", &scan, Some(&pools_dir)).unwrap();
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
    let [d0, p0, d1]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "p0.img", "d1.img"], DISK_LEN)
            .try_into()
            .unwrap();
    create_pool_in(
        "tank",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let scan = ScanConfig::only_dir(dir.path());
    let opts = AddOptions {
        host_config_dir: Some(pools_dir),
        run_dir: Some(dir.path().join("run")),
        ..Default::default()
    };
    let err = add_data_disks_with_options("tank", &scan, &[d1.clone(), d1], &opts)
        .err()
        .expect("duplicate new_data must fail");
    assert!(
        format!("{err:#}").contains("duplicate device"),
        "got: {err:#}"
    );

    let err = add_data_disks_with_options("tank", &scan, std::slice::from_ref(&d0), &opts)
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

    let [d0, p0]: [PathBuf; 2] = make_disks(dir.path(), &["d0.img", "p0.img"], DISK_LEN)
        .try_into()
        .unwrap();

    let created = create_pool_in(
        "nomad",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &orig_host,
    );

    let scan = ScanConfig::only_dir(dir.path());
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&new_host_clean)),
        PoolLocality::Foreign
    );
    let foreign_err = open_pool_in("nomad", &scan, Some(&new_host_clean))
        .err()
        .expect("opening unimported foreign pool must fail");
    assert_eq!(
        crate::control::errors::classify_error(&foreign_err).exit_class,
        crate::control::errors::ExitClass::Conflict,
        "err: {foreign_err:#}"
    );
    assert!(
        matches!(
            foreign_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::ForeignPool { pool_guid, .. })
                if *pool_guid == created.array_guid
        ),
        "expected AssembleError::ForeignPool, got: {foreign_err:#}"
    );

    let run_dir = dir.path().join("run");
    // 1. Import with `--trust-existing-parity` onto `new_host_clean`.
    let rep_clean = import_pool(
        "nomad",
        &scan,
        false,
        true,
        Some(&new_host_clean),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_clean.array_name, "nomad");
    assert_eq!(rep_clean.array_guid, created.array_guid);
    assert!(rep_clean.was_foreign);
    assert!(rep_clean.assumed_clean);
    assert_eq!(rep_clean.epochs_bumped, 0);
    assert_eq!(rep_clean.seqno, 2);
    let env_clean = read_verified_config_img(&rep_clean.config_path).unwrap();
    assert_eq!(env_clean.meta.members[1].parity_epoch(), 0);

    // 2. Default import onto `new_host_default`: bumps parity_epoch 0 -> 1.
    let rep_def = import_pool(
        "nomad",
        &scan,
        false,
        false,
        Some(&new_host_default),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_def.epochs_bumped, 1);
    assert_eq!(rep_def.seqno, 3);
    let env_def = read_verified_config_img(&rep_def.config_path).unwrap();
    assert_eq!(env_def.meta.members[1].parity_epoch(), 1);

    // 3. Import from DATA DISK ALONE (parity lost + no host config):
    //    fails closed without `--allow-missing-disks`, succeeds with it!
    let data_only = AttachedSet::new(&[&d0]);
    let missing_err = import_pool(
        "nomad",
        &data_only.scan(),
        false,
        false,
        Some(&data_only_host),
        Some(&run_dir),
    )
    .expect_err("import with missing Ok parity must fail without --allow-missing-disks");
    assert!(
        matches!(
            missing_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1 && missing[0].label == "parity-0"
        ),
        "expected MissingMembers(parity-0, overridable=true), got: {missing_err:#}"
    );
    let rep_data = import_pool(
        "nomad",
        &data_only.scan(),
        true,
        false,
        Some(&data_only_host),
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
    let disk_len = 16u64 << 20;
    make_gpt_disk(&d0, disk_len, "d0");
    make_disk(&p0, disk_len);
    let (_, moved_p1_uuid, _) = make_gpt_disk(&d0_moved, disk_len, "d0_moved");
    make_gpt_disk(&d0_tiny, 3u64 << 20, "d0_tiny");

    stamp_xfs_magic(&d0_moved, 1 << 20, &[0x22u8; 16]);

    format_pool_with_options(
        "hostrebind",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    let scan = ScanConfig::only_dir(dir.path());
    let err = rebind_disks(
        "hostrebind",
        &scan,
        &[("data-0".into(), d0_tiny)],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

    let rep = rebind_disks(
        "hostrebind",
        &scan,
        &[("data-0".into(), d0_moved.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep.seqno, 2);
    assert_eq!(rep.rebound.len(), 1);
    assert_eq!(rep.rebound[0].0, "data-0");
    assert_eq!(rep.rebound[0].1.to_string(), moved_p1_uuid);

    let lp = open_pool_in("hostrebind", &scan, Some(&pools_dir)).unwrap();
    assert_eq!(lp.meta.members[0].part_uuid.to_string(), moved_p1_uuid);
}

#[test]
fn gpt_add_adopt_is_zero_touch_fresh_joins_p2_and_host_remove_cleans_intent() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");

    // 1. OnDisk-placement `--keep-existing-data` add of data-1 is strictly zero-touch,
    //    while fresh add of data-2 formats P2 and joins ConfigMirror!
    let d0 = dir.path().join("gpt_d0.img");
    let d1 = dir.path().join("gpt_d1.img");
    let d2 = dir.path().join("gpt_d2.img");
    let p0 = dir.path().join("gpt_p0.img");
    for p in [&d0, &d1, &d2, &p0] {
        make_disk(p, DISK_LEN);
    }
    {
        let p1_first_lba = (1u64 << 20) / 512;
        let p1_last_lba = ((3u64 << 20) / 512) - 1;
        write_test_gpt_p1(&d1, DISK_LEN, p1_first_lba, p1_last_lba, 0, "adopted-d1");
        stamp_xfs_magic(&d1, p1_first_lba * 512, &[0x55; 16]);
    }
    let d1_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d1).unwrap()).into();
    let _created = format_pool_with_options(
        "gptgrow",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    let scan = ScanConfig::only_dir(dir.path());
    let add_rep = add_data_disks_with_options(
        "gptgrow",
        &scan,
        std::slice::from_ref(&d1),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            allow_parity_invalidation: true,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep.seqno, 2);
    assert_eq!(add_rep.parity_marked, 1);
    assert_eq!(add_rep.added[0].0, "data-1");
    assert_eq!(
        Sha256::digest(std::fs::read(&d1).unwrap()).as_slice(),
        &d1_sha_before,
        "Option 3B: OnDisk Adopt add must leave d1 byte-for-byte untouched"
    );
    let d1_layout = find_member_gpt_layout(&d1).unwrap().unwrap();
    assert_eq!(d1_layout.partition_count, 1);
    assert_eq!(d1_layout.meta_part_uuid, None);

    // Fresh add of d2 under OnDisk formats Partition 2 blank (inactive until online
    // clearing finishes and promotes `Clearing -> Ok` via `commit_config_adding_replica`).
    let add_rep2 = add_data_disks_with_options(
        "gptgrow",
        &scan,
        std::slice::from_ref(&d2),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep2.seqno, 3);
    assert_eq!(add_rep2.added[0].0, "data-2");
    assert_eq!(add_rep2.clearing_disks, 1);
    let d2_p2 = open_p2_slice(&d2, false);
    let rep = smol::block_on(inspect_config_device(&d2_p2)).unwrap();
    assert_eq!(rep.active_slot, None);
    assert_eq!(rep.slots[0], SlotInspectStatus::Blank);
    assert_eq!(rep.slots[1], SlotInspectStatus::Blank);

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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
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
        &scan,
        "parity-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir),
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
    let [d0, p0]: [PathBuf; 2] = make_disks(dir.path(), &["d0.img", "p0.img"], DISK_LEN)
        .try_into()
        .unwrap();

    let created = create_pool_in(
        "traveler",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &orig_host,
    );

    let scan = ScanConfig::only_dir(dir.path());
    // Boot once on orig_host and settle cleanly so parity-0's IntentLog is CLEAN at epoch 0.
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dir = Some(dir.path().join("orig_host"));
        start_opts.scan = scan.clone();
        let boot = ferraid_datapath::coordinator::spawn_with_options(start_opts).unwrap();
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
        &scan,
        false,
        true,
        Some(&clean_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_clean.epochs_bumped, 0);
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dir = Some(clean_host);
        start_opts.scan = scan.clone();
        let boot = ferraid_datapath::coordinator::spawn_with_options(start_opts).unwrap();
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
        &scan,
        false,
        false,
        Some(&fenced_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep_fenced.epochs_bumped, 1);
    {
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
        start_opts.host_config_dir = Some(fenced_host);
        start_opts.scan = scan;
        let boot = ferraid_datapath::coordinator::spawn_with_options(start_opts).unwrap();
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let run_dir = dir.path().join("run");
    let scan = ScanConfig::only_dir(dir.path());
    // 1. Add d1_gpt with DataInitMode::Adopt (zero writes to existing GPT disk).
    let rep1 = add_data_disks_with_options(
        "hostgrow",
        &scan,
        std::slice::from_ref(&d1_gpt),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            allow_parity_invalidation: true,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
            ..Default::default()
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
        &scan,
        std::slice::from_ref(&d2_fresh),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
            ..Default::default()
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
        &scan,
        std::slice::from_ref(&d3_raw),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            allow_parity_invalidation: true,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir),
            ..Default::default()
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
    // Existing dirty regions from step 1 (`Adopt`) remain preserved; online
    // `Clear` add in step 2 (`d2_fresh`) adds 0 new regions to resync.
    assert!(!intent.was_clean_shutdown());
    assert_eq!(rep2.regions_to_sync, 0);
    assert_eq!(rep2.clearing_disks, 1);
    assert_eq!(intent.dirty_regions().len() as u64, rep1.regions_to_sync);

    let lp = open_pool_in("hostgrow", &scan, Some(&pools_dir)).unwrap();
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let scan = ScanConfig::only_dir(dir.path());
    let err = add_data_disks_with_options(
        "hostsmallp",
        &scan,
        std::slice::from_ref(&d_big),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            force: false,
            allow_parity_invalidation: true,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(dir.path().join("run")),
            ..Default::default()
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
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            mk(MemberRole::Data, 0, 1),
            mk(MemberRole::Data, 2, 2),
            mk(MemberRole::Parity, 1, 3), // parity slot 1 must NOT block data slot 1
        ],
    };
    assert_eq!(allocate_data_slots(&meta, 2).unwrap(), vec![1, 3]);
}

#[test]
fn remove_wipe_handles_absent_precommit_and_non_config_stale_header() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, p0, p1]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "p0.img", "p1.img"], DISK_LEN)
            .try_into()
            .unwrap();

    let created = create_pool_in(
        "hostwipe",
        std::slice::from_ref(&d0),
        &[p0.clone(), p1.clone()],
        ConfigPlacement::Host,
        DataInitMode::Fresh,
        &pools_dir,
    );

    // 1. Absent member with `--wipe-metadata` fails pre-commit without bumping seqno.
    let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
    let seq_before = read_verified_config_img(&cfg_path).unwrap().seqno;
    let without_p1 = AttachedSet::new(&[&d0, &p0]);
    let err_absent = remove_disk_with_wipe(
        "hostwipe",
        &without_p1.scan(),
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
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
    let full_scan = ScanConfig::only_dir(dir.path());
    let rep = remove_disk_with_wipe(
        "hostwipe",
        &full_scan,
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dir: Some(pools_dir),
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
fn remove_wipe_isolates_shared_disk_sibling_intent_and_p2() {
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_config_dir: Some(pools_dir.clone()),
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

        let scan = ScanConfig::only_dir(dir.path());
        let mut foreign_meta = open_pool_in("sharedwipe", &scan, Some(&pools_dir))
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
    }

    // First verify the low-level slice wiper isolates sibling intent AND a
    // foreign pool's P2 on the same shared disk.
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

    // Now run `remove_disk_with_wipe` end-to-end on the default OnDisk pool
    // where p0 and p1 each carry their own same-disk P2 + P3: removing parity-1
    // must wipe p1's P2 and P3 while leaving p0's P2 and P3 untouched.
    let _ = std::fs::remove_file(&shared);
    let scan = ScanConfig::only_dir(dir.path());
    let rep = remove_disk_with_wipe(
        "sharedwipe",
        &scan,
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dir: Some(pools_dir),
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
            .any(|p| p.file_name() == p1.file_name()),
        "wiped_paths must include removed parity-1 device: {:?}",
        rep.wiped_paths
    );

    assert!(
        smol::block_on(open_parity_intent(
            open_p3_slice(&p1, false),
            *created.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_none(),
        "removed parity-1 same-disk P3 intent MUST be wiped"
    );
    assert!(
        smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None
        ))
        .unwrap()
        .is_some(),
        "active sibling parity-0 same-disk P3 intent MUST remain intact"
    );
}

#[test]
fn import_local_stale_intent_rename_collision_and_rebind_dup_uuid() {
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

    // Pool A (`alpha`) with OnDisk config + Host intent placement to test stale host intent overwrite.
    let alpha = format_pool_with_options(
        "alpha",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_only_intent: true,
            host_config_dir: Some(pools_a.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let scan = ScanConfig::only_dir(dir.path());
    // P2-D10: re-importing an already-local pool is rejected.
    let err_local = import_pool("alpha", &scan, false, false, Some(&pools_a), Some(&run_dir))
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
    let imp = import_pool("alpha", &scan, false, true, Some(&pools_b), Some(&run_dir)).unwrap();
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_a.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    // P2-D11: renaming `beta` -> `alpha` collides with existing local pool `alpha`.
    let err_rename = rename_pool_offline("beta", "alpha", &scan, Some(&pools_a), Some(&run_dir))
        .expect_err("rename collision must fail");
    assert!(
        format!("{err_rename:#}").contains("already uses that name"),
        "got: {err_rename:#}"
    );

    // P2-D12: rebinding two members to distinct backing files carrying the same
    // GPT `part_uuid` violates global UUID uniqueness and fails `preview.validate()`.
    let d0_alt_dup = dir.path().join("d0_alt_dup.img");
    std::fs::copy(&d0_alt, &d0_alt_dup).unwrap();
    let err_dup_uuid = rebind_disks(
        "beta",
        &scan,
        &[("data-0".into(), d0_alt), ("parity-0".into(), d0_alt_dup)],
        Some(&pools_a),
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
fn rebind_parity_role_and_import_epoch_overflow_propagate() {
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dir: Some(pools_a.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let scan = ScanConfig::only_dir(dir.path());
    // P2-D12: `TargetRole::Parity` refuses unforced foreign XFS target (unlike DataAdd+adopt).
    let err_xfs = rebind_disks(
        "parrebind",
        &scan,
        &[("parity-0".into(), p0_xfs)],
        Some(&pools_a),
        false,
        Some(&run_dir),
    )
    .expect_err("parity rebind onto foreign XFS without --force must fail");
    assert!(
        format!("{err_xfs:#}").contains("pre-flight check failed"),
        "got: {err_xfs:#}"
    );

    // With `force = true`, parity rebind succeeds.
    let rep = rebind_disks(
        "parrebind",
        &scan,
        &[("parity-0".into(), p0_new)],
        Some(&pools_a),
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_config_dir: Some(pools_a.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    {
        let mut lp = open_pool_in("epochmax", &scan, Some(&pools_a)).unwrap();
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
        &scan,
        false,
        false,
        Some(&pools_b),
        Some(&run_dir),
    )
    .expect_err("parity_epoch u64::MAX overflow must propagate");
    assert!(
        format!("{err_ov:#}").contains("parity_epoch overflow"),
        "got: {err_ov:#}"
    );
    assert_eq!(
        classify_pool_locality(ov.array_guid, Some(&pools_b)),
        PoolLocality::Foreign
    );
}

#[test]
fn remove_post_commit_wipe_error_preserves_report_and_runs_cleanup() {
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            host_config_dir: Some(pools_dir.clone()),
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

    let rstate_path = checkpoints_path(&intent_dir, &pool_id);
    let rstate = ferraid_core::checkpoints::TaskCheckpoints {
        array_guid: PoolGuid::try_new(created.array_guid).unwrap(),
        entries: vec![ferraid_core::checkpoints::TaskCheckpoint {
            task_kind: ferraid_core::checkpoints::TaskKind::ReplaceParity,
            clean_pause: false,
            phase: 0,
            old_part_uuid: PayloadPartUuid::try_new(p1_guid).unwrap(),
            new_part_uuid: PayloadPartUuid::from_bytes([0x56; 16]).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x78; 16]).unwrap()),
            new_intent_part_uuid: Some(
                ferraid_core::meta::IntentPartUuid::from_bytes([0x9a; 16]).unwrap(),
            ),
            cursor_bytes: 7 * 4096,
            parity_epoch: 0,
        }],
        last_sweep: None,
    };
    ferraid_datapath::disk::checkpoints::write_checkpoints(&rstate_path, &rstate).unwrap();
    assert!(rstate_path.exists());

    let scan = ScanConfig::only_dir(dir.path());
    let rep = remove_disk_inner_with_wiper(
        "wiperr",
        &scan,
        "parity-1",
        true,
        &RemoveOptions {
            host_config_dir: Some(pools_dir),
            intent_log_dir: Some(intent_dir),
            run_dir: Some(run_dir),
        },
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
        ferraid_datapath::disk::checkpoints::read_checkpoints(&rstate_path)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty()),
        "checkpoints.state cleanup must run despite post-commit wipe error"
    );
    assert!(
        !ipath.exists(),
        "obsolete host intent cleanup must run despite post-commit wipe error"
    );
}

#[test]
fn wipe_devices_for_pool_rejects_unowned_or_mixed_and_wipes_intent_only() {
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_config_dir: Some(pools_a),
            ..Default::default()
        },
    )
    .unwrap();
    format_pool_with_options(
        "wipeb",
        std::slice::from_ref(&d1),
        std::slice::from_ref(&p1),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_config_dir: Some(pools_b),
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Blank/unowned disk paired with pool disk MUST be refused.
    let err_blank = wipe_devices_for_pool(&[d0.clone(), blank], "wipea", None, Some(&run_dir))
        .expect_err("unowned disk must be refused");
    assert!(
        format!("{err_blank:#}").contains("no authenticated ferraid"),
        "got: {err_blank:#}"
    );

    // 2. Mixed pools MUST be refused.
    let err_mix = wipe_devices_for_pool(&[d0, d1], "wipea", None, Some(&run_dir))
        .expect_err("mixed pool devices must be refused");
    assert!(
        format!("{err_mix:#}").contains("multiple pools"),
        "got: {err_mix:#}"
    );

    // 3. Valid intent-only disk owned by `alpha` wipes cleanly when confirmed by GUID,
    //    and a member disk wipes cleanly when confirmed by an 8-char GUID prefix.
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
        None,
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

    // 4. Matching 8-char GUID prefix wipes a parity member cleanly.
    let prefix = &alpha.array_guid.to_hex()[..8];
    let wrep_prefix =
        wipe_devices_for_pool(std::slice::from_ref(&p0), prefix, None, Some(&run_dir)).unwrap();
    assert_eq!(wrep_prefix.wiped_devices, vec![p0]);
}

#[test]
fn add_with_unwritable_intent_dir_leaves_new_disk_untouched() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    // Make d1_new larger than d0 (with p0 sized to accommodate it) so online
    // `Clear` tail expansion must update `intent_log_dir`, and also test
    // adding a parity disk — both must fail BEFORE touching the new disk!
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d1_new = dir.path().join("d1_new.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN * 2);
    make_disk(&d1_new, DISK_LEN * 2);
    create_pool_in(
        "addstage",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::Host,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let before = std::fs::read(&d1_new).unwrap();
    let blocked_intent = dir.path().join("blocked_intent");
    std::fs::write(&blocked_intent, b"not-a-dir").unwrap();

    let scan = ScanConfig::only_dir(dir.path());
    let add_err = add_data_disks_with_options(
        "addstage",
        &scan,
        std::slice::from_ref(&d1_new),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dir: Some(pools_dir),
            intent_log_dir: Some(blocked_intent),
            run_dir: Some(run_dir),
            ..Default::default()
        },
    )
    .err()
    .expect("blocked intent_log_dir must fail");
    assert!(
        add_err
            .chain()
            .any(|c| c.downcast_ref::<std::io::Error>().is_some()),
        "expected io::Error cause for blocked intent_log_dir, got: {add_err:#}"
    );
    assert_eq!(
        std::fs::read(&d1_new).unwrap(),
        before,
        "new disk must remain byte-for-byte untouched"
    );
}

#[test]
fn wipe_verifies_confirm_before_locking_and_import_rolls_back_on_error() {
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_only_intent: true,
            host_config_dir: Some(pools_src.clone()),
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
        Some(&pools_src),
        Some(&run_dir),
    )
    .expect_err("wrong confirm_pool must fail before locking");
    assert!(
        format!("{err_wrong:#}").contains("not 'wrongpool'"),
        "got: {err_wrong:#}"
    );
    drop(_pool_lock);
    drop(_dev_lock);

    let scan = ScanConfig::only_dir(dir.path());
    // Import with unwritable host config dir fails cleanly before committing.
    let err_imp = import_pool(
        "lockord",
        &scan,
        false,
        false,
        Some(&pools_bad),
        Some(&run_dir),
    )
    .expect_err("import with unwritable host dir must fail");
    assert!(
        format!("{err_imp:#}").contains("create config.img dir")
            || format!("{err_imp:#}").contains("Not a directory"),
        "got: {err_imp:#}"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&pools_ok)),
        PoolLocality::Foreign
    );

    // `import_pool(..., assume_clean = true)` with a blocking intent path rolls
    // back host `config.img` BEFORE committing so the pool remains `Foreign`.
    let p0_guid = created.disks[1].guid;
    let blocking_intent =
        pool_intent_path(&pools_ok, &created.array_guid.to_hex(), &p0_guid.to_hex());
    std::fs::create_dir_all(&blocking_intent).unwrap();
    let err_clean = import_pool(
        "lockord",
        &scan,
        false,
        true,
        Some(&pools_ok),
        Some(&run_dir),
    )
    .expect_err("assume_clean import with blocked intent file must fail");
    assert!(
        format!("{err_clean:#}").contains("external intent")
            || format!("{err_clean:#}").contains("directory"),
        "got: {err_clean:#}"
    );
    assert!(
        !pools_ok
            .join(created.array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME)
            .exists(),
        "newly created config.img must be rolled back on blocked intent error"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&pools_ok)),
        PoolLocality::Foreign
    );
}

#[test]
fn offline_rename_op_rejects_stale_seqno_under_pool_lock() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};
    use crate::control::errors::{ExitClass, classify_error};
    use ferraid_datapath::disk::planner::PlanError;

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let host_dir = dir.path().join("var");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    let [d0, p0]: [PathBuf; 2] = make_disks(dir.path(), &["d0.img", "p0.img"], DISK_LEN)
        .try_into()
        .unwrap();
    create_pool_in(
        "caspool",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &host_dir,
    );

    let scan = ScanConfig::only_dir(dir.path());
    let op = RenamePoolOp {
        target: LocalPoolTarget {
            pool: "caspool",
            scan: &scan,
            host_config_dir: Some(&host_dir),
            run_dir: Some(&run_dir),
        },
        new_name: "caspool2",
    };
    let plan = op.preview().unwrap();
    assert_eq!(plan.config_seqno, 1);

    // Concurrent offline mutation bumps seqno 1 -> 2 before our rename acquires PoolLockGuard.
    recover_pool_offline("caspool", &scan, false, Some(&host_dir), Some(&run_dir)).unwrap();

    let err = op.apply(Some(&plan)).unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<PlanError>(),
            Some(PlanError::StalePlan(_))
        ),
        "expected PlanError::StalePlan under lock, got: {err:#}"
    );
    assert_eq!(classify_error(&err).exit_class, ExitClass::Conflict);

    // Pool name remained unchanged (`caspool`) at seqno 2.
    let lp = open_pool_in("caspool", &scan, Some(&host_dir)).unwrap();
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

    let scan = ScanConfig::only_dir(dir.path());
    // Pool A (`ConfigPlacement::OnDisk`, 1 data + 2 parity) covers add, remove,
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(all_host.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    // Pool B (`ConfigPlacement::Host`, 1 data + 1 parity) covers rebind_disks.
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
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(host_only.clone()),
            ..Default::default()
        },
    )
    .unwrap();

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
                        config_hash: "aa".repeat(16),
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

        // 1. add_data_disks_with_options
        let err = add_data_disks_with_options(
            "orphana",
            &scan,
            std::slice::from_ref(&a_d1_spare),
            &AddOptions {
                host_config_dir: Some(all_host.clone()),
                run_dir: Some(run_dir.clone()),
                ..Default::default()
            },
        )
        .err()
        .expect("add_data_disks_with_options must refuse orphaned ublk.json");
        assert_conflict(
            &format!("{mode}/add_data_disks_with_options"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 2. remove_disk_with_wipe
        let err = remove_disk_with_wipe(
            "orphana",
            &scan,
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dir: Some(all_host.clone()),
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
        )
        .err()
        .expect("remove_disk_with_wipe must refuse orphaned ublk.json");
        assert_conflict(
            &format!("{mode}/remove_disk_with_wipe"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 3. rename_pool_offline
        let err = rename_pool_offline(
            "orphana",
            "orphana2",
            &scan,
            Some(&all_host),
            Some(&run_dir),
        )
        .unwrap_err();
        assert_conflict(&format!("{mode}/rename_pool_offline"), err, &a_ublk, &a_raw);

        // 4. recover_pool_offline
        let err = recover_pool_offline("orphana", &scan, false, Some(&all_host), Some(&run_dir))
            .unwrap_err();
        assert_conflict(
            &format!("{mode}/recover_pool_offline"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 5. wipe_devices_for_pool
        let err = wipe_devices_for_pool(
            std::slice::from_ref(&a_p1),
            "orphana",
            Some(&all_host),
            Some(&run_dir),
        )
        .unwrap_err();
        assert_conflict(
            &format!("{mode}/wipe_devices_for_pool"),
            err,
            &a_ublk,
            &a_raw,
        );

        // 6. import_pool (against foreign host dir)
        let err = import_pool(
            "orphana",
            &scan,
            false,
            false,
            Some(&foreign_host),
            Some(&run_dir),
        )
        .unwrap_err();
        assert_conflict(&format!("{mode}/import_pool"), err, &a_ublk, &a_raw);

        // 7. rebind_disks (on Host-placement pool B)
        let err = rebind_disks(
            "orphanb",
            &scan,
            &[("data-0".into(), b_d0_moved.clone())],
            Some(&host_only),
            false,
            Some(&run_dir),
        )
        .unwrap_err();
        assert_conflict(&format!("{mode}/rebind_disks"), err, &b_ublk, &b_raw);

        // Verify zero mutations occurred on either pool or target devices.
        let lp_a = open_pool_in("orphana", &scan, Some(&all_host)).unwrap();
        assert_eq!(lp_a.meta.array_name, "orphana");
        assert_eq!(lp_a.seqno, 1);
        assert_eq!(lp_a.meta.members.len(), 3);
        let a_p1_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&a_p1).unwrap()).into();
        assert_eq!(a_p1_sha_after, a_p1_sha_before);
        assert_eq!(
            classify_pool_locality(a_created.array_guid, Some(&foreign_host)),
            PoolLocality::Foreign
        );
        let lp_b = open_pool_in("orphanb", &scan, Some(&host_only)).unwrap();
        assert_eq!(lp_b.seqno, 1);
        assert_ne!(lp_b.meta.members[0].part_uuid.to_string(), b_moved_p1_uuid);
    }

    // Once `ublk.json` is removed, offline mutations on both pools unblock cleanly
    // (full post-removal happy paths for all 7 verbs are covered by their dedicated
    // unit tests and `sim_pool_lifecycle`).
    std::fs::remove_file(&a_ublk).unwrap();
    std::fs::remove_file(&b_ublk).unwrap();

    let ren = rename_pool_offline(
        "orphana",
        "orphana2",
        &scan,
        Some(&all_host),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(ren.new_name, "orphana2");

    let reb = rebind_disks(
        "orphanb",
        &scan,
        &[("data-0".into(), b_d0_moved)],
        Some(&host_only),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(reb.rebound[0].1.to_string(), b_moved_p1_uuid);
}

#[test]
fn import_local_corrupt_refuses_without_force_and_repairs_with_force() {
    use crate::admin::op::OfflineOp;
    use ferraid_datapath::disk::planner::PlanError;
    use ferraid_datapath::disk::select::PoolSelectError;

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let orig_host = dir.path().join("orig_host");
    let corrupt_host = dir.path().join("corrupt_host");
    let cas_corrupt_host = dir.path().join("cas_corrupt_host");
    std::fs::create_dir_all(&run_dir).unwrap();

    let [d0, p0]: [PathBuf; 2] = make_disks(dir.path(), &["d0.img", "p0.img"], DISK_LEN)
        .try_into()
        .unwrap();
    let created = create_pool_in(
        "corruptimp",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &orig_host,
    );
    let scan = ScanConfig::only_dir(dir.path());

    // Plant a 0-byte `config.img` at `corrupt_host/<guid>/config.img`.
    let zero_cfg = host_config_path(&corrupt_host.join(created.array_guid.to_hex()));
    std::fs::create_dir_all(zero_cfg.parent().unwrap()).unwrap();
    std::fs::write(&zero_cfg, b"").unwrap();

    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&corrupt_host)),
        PoolLocality::LocalCorrupt
    );

    // 1. `open_pool_in` (`allow_foreign = false`) refuses `LocalCorrupt`.
    let open_err = open_pool_in("corruptimp", &scan, Some(&corrupt_host))
        .err()
        .expect("open_pool_in must refuse LocalCorrupt");
    assert!(
        matches!(
            open_err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Corrupt(_))
        ),
        "expected PoolSelectError::Corrupt, got: {open_err:#}"
    );

    // 2. `import` without `--force` refuses with a clear error explaining corrupt/empty config.img.
    let err_no_force = import_pool(
        "corruptimp",
        &scan,
        false,
        false,
        Some(&corrupt_host),
        Some(&run_dir),
    )
    .expect_err("import of LocalCorrupt without --force must fail");
    assert!(
        matches!(
            err_no_force.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(_))
        ),
        "expected PlanError::MissingConfirmation, got: {err_no_force:#}"
    );
    assert!(
        format!("{err_no_force:#}").contains("corrupt or empty")
            && format!("{err_no_force:#}").contains("--force"),
        "got: {err_no_force:#}"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&corrupt_host)),
        PoolLocality::LocalCorrupt
    );

    // 3. `ImportPoolOp { force: true, .. }.apply(None)` overwrites the 0-byte file from verified P2 replicas.
    let rep = ImportPoolOp {
        pool: "corruptimp",
        scan: &scan,
        allow_missing_disks: false,
        assume_clean: false,
        rename: None,
        force: true,
        host_config_dir: Some(&corrupt_host),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect("import with --force must repair LocalCorrupt");
    assert!(!rep.was_foreign);
    assert_eq!(rep.array_guid, created.array_guid);
    assert_eq!(rep.seqno, 2);
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&corrupt_host)),
        PoolLocality::Local
    );
    let lp = open_pool_in("corruptimp", &scan, Some(&corrupt_host)).unwrap();
    assert_eq!(lp.seqno, 2);
    drop(lp);

    // 4. `ImportPoolOp::preview()` marks `LocalCorrupt` with `required_confirmations.force = true`
    //    and `apply(Some(&plan))` with `force = true` repairs it cleanly.
    let zero_cfg_cas = host_config_path(&cas_corrupt_host.join(created.array_guid.to_hex()));
    std::fs::create_dir_all(zero_cfg_cas.parent().unwrap()).unwrap();
    std::fs::write(&zero_cfg_cas, b"").unwrap();
    let op_no_force = ImportPoolOp {
        pool: "corruptimp",
        scan: &scan,
        allow_missing_disks: false,
        assume_clean: false,
        rename: None,
        force: false,
        host_config_dir: Some(&cas_corrupt_host),
        run_dir: Some(&run_dir),
    };
    let preview = op_no_force
        .preview()
        .expect("preview of LocalCorrupt must succeed locklessly");
    assert!(preview.required_confirmations.force);
    let mut stale_preview = preview.clone();
    stale_preview.config_seqno = preview.config_seqno.saturating_add(1);
    assert!(matches!(
        op_no_force
            .apply(Some(&stale_preview))
            .unwrap_err()
            .downcast_ref::<PlanError>(),
        Some(PlanError::StalePlan(_))
    ));
    assert!(
        std::fs::read(&zero_cfg_cas).unwrap().is_empty(),
        "stale LocalCorrupt import without --force must leave corrupt config.img untouched"
    );
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&cas_corrupt_host)),
        PoolLocality::LocalCorrupt
    );
    assert!(matches!(
        op_no_force
            .apply(Some(&preview))
            .unwrap_err()
            .downcast_ref::<PlanError>(),
        Some(PlanError::MissingConfirmation(_))
    ));
    let op_force = ImportPoolOp {
        force: true,
        ..op_no_force
    };
    let rep_cas = op_force
        .apply(Some(&preview))
        .expect("import with preview plan + force = true must repair LocalCorrupt");
    assert_eq!(rep_cas.seqno, 3);
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&cas_corrupt_host)),
        PoolLocality::Local
    );

    // 5. Wrong-GUID `LocalCorrupt` carrying a HIGHER-seqno foreign `ConfigPage` in both A/B slots:
    //    `import` without `--force` refuses; `import --force` scrubs BOTH slots so
    //    `classify_pool_locality == Local` AND `scan_host_configs` returns the imported pool.
    let wrong_host = dir.path().join("wrong_guid_host");
    let other_host = dir.path().join("other_pool_host");
    let [od0, op0]: [PathBuf; 2] = make_disks(dir.path(), &["od0.img", "op0.img"], DISK_LEN)
        .try_into()
        .unwrap();
    let other = create_pool_in(
        "otherpool",
        std::slice::from_ref(&od0),
        std::slice::from_ref(&op0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &other_host,
    );
    let other_cfg_src = host_config_path(&other_host.join(other.array_guid.to_hex()));
    // Advance `otherpool` to seqno 10 (> corruptimp's seqno 3) so stale slot-1 survival would win `read_best(..., None)`.
    {
        let other_pg = PoolGuid::try_from(other.array_guid).unwrap();
        let (mut om, _) = smol::block_on(ferraid_core::config_store::ConfigMirror::assemble(
            vec![(
                FileDev::open(&other_cfg_src, true).unwrap(),
                ReplicaId::Host(0),
            )],
            Some(&other_pg),
        ))
        .unwrap();
        for _ in 0..9 {
            smol::block_on(om.update(|_| {})).unwrap();
        }
        assert_eq!(om.seqno(), 10);
    }
    let wrong_cfg = host_config_path(&wrong_host.join(created.array_guid.to_hex()));
    std::fs::create_dir_all(wrong_cfg.parent().unwrap()).unwrap();
    std::fs::copy(&other_cfg_src, &wrong_cfg).unwrap();

    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&wrong_host)),
        PoolLocality::LocalCorrupt
    );
    assert!(
        import_pool(
            "corruptimp",
            &scan,
            false,
            false,
            Some(&wrong_host),
            Some(&run_dir),
        )
        .is_err(),
        "wrong-GUID LocalCorrupt must be rejected without --force"
    );

    let rep_wrong = ImportPoolOp {
        pool: "corruptimp",
        scan: &scan,
        allow_missing_disks: false,
        assume_clean: false,
        rename: None,
        force: true,
        host_config_dir: Some(&wrong_host),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect("import --force must scrub both slots of wrong-GUID LocalCorrupt");
    assert_eq!(rep_wrong.array_guid, created.array_guid);
    assert_eq!(rep_wrong.seqno, 4);
    assert_eq!(
        classify_pool_locality(created.array_guid, Some(&wrong_host)),
        PoolLocality::Local
    );
    let scanned = ferraid_datapath::disk::host_config::scan_host_configs(&wrong_host);
    assert_eq!(scanned.len(), 1);
    assert_eq!(scanned[0].1.meta.array_guid.as_guid(), created.array_guid);
    assert_eq!(scanned[0].1.meta.array_name, "corruptimp");
    // Verify BOTH A/B slots now belong to `created.array_guid` (zero residual `otherpool` page).
    let both_slots = smol::block_on(ferraid_core::config_store::read_both_slots(
        &FileDev::open(&wrong_cfg, false).unwrap(),
        None,
    ))
    .unwrap();
    for (idx, slot) in both_slots.iter().enumerate() {
        let doc = slot.as_ref().expect("both A/B slots must be populated");
        assert_eq!(
            doc.meta.array_guid.as_guid(),
            created.array_guid,
            "slot {idx} must belong to imported pool, not stale wrong-GUID pool"
        );
    }
}

#[test]
fn rebind_disks_handles_swap_and_two_step_chain_by_immutable_slot() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let d2 = dir.path().join("d2.img");
    let p0 = dir.path().join("p0.img");
    let disk_len = 16u64 << 20;

    let (_, u0, _) = make_gpt_disk(&d0, disk_len, "d0");
    let (_, u1, _) = make_gpt_disk(&d1, disk_len, "d1");
    let (_, u2, _) = make_gpt_disk(&d2, disk_len, "d2");
    make_disk(&p0, disk_len);

    format_pool_with_options(
        "rebindchain",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let scan = ScanConfig::only_dir(dir.path());
    let slot_uuid = |pools_dir: &PathBuf, slot: u8| -> String {
        let lp = open_pool_in("rebindchain", &scan, Some(pools_dir.as_path())).unwrap();
        lp.meta
            .members_of(MemberRole::Data)
            .find(|m| m.slot() == slot)
            .unwrap()
            .part_uuid
            .to_string()
    };
    assert_eq!(slot_uuid(&pools_dir, 0), u0);
    assert_eq!(slot_uuid(&pools_dir, 1), u1);

    // 1. Direct swap: (data-0: U0 -> U1, data-1: U1 -> U0).
    let swap_rep = rebind_disks(
        "rebindchain",
        &scan,
        &[("data-0".into(), d1.clone()), ("data-1".into(), d0.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(swap_rep.seqno, 2);
    assert_eq!(slot_uuid(&pools_dir, 0), u1, "swap must set data-0 -> U1");
    assert_eq!(slot_uuid(&pools_dir, 1), u0, "swap must set data-1 -> U0");

    // Swap back to (data-0 = U0, data-1 = U1) before testing 2-step chain.
    rebind_disks(
        "rebindchain",
        &scan,
        &[("data-0".into(), d0.clone()), ("data-1".into(), d1.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(slot_uuid(&pools_dir, 0), u0);
    assert_eq!(slot_uuid(&pools_dir, 1), u1);

    // 2. 2-step chain: (data-0: U0 -> U1, data-1: U1 -> U2).
    //    Old mutable-UUID lookup corrupted this into (data-0: U2, data-1: U1).
    let chain_rep = rebind_disks(
        "rebindchain",
        &scan,
        &[("data-0".into(), d1.clone()), ("data-1".into(), d2.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(chain_rep.seqno, 4);
    assert_eq!(slot_uuid(&pools_dir, 0), u1, "chain must set data-0 -> U1");
    assert_eq!(slot_uuid(&pools_dir, 1), u2, "chain must set data-1 -> U2");

    // 3. Reversed-order 2-step chain: (data-1: U2 -> U0, data-0: U1 -> U2).
    rebind_disks(
        "rebindchain",
        &scan,
        &[("data-1".into(), d0), ("data-0".into(), d2)],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(slot_uuid(&pools_dir, 0), u2);
    assert_eq!(slot_uuid(&pools_dir, 1), u0);
}

#[test]
fn import_rejects_local_name_collision_and_supports_rename() {
    use crate::admin::op::OfflineOp;

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let local_host = dir.path().join("local_host");
    let foreign_orig_host = dir.path().join("foreign_orig_host");
    std::fs::create_dir_all(&run_dir).unwrap();

    // Local pools: `alpha` and `beta`.
    let [a_d0, a_p0, b_d0, b_p0, f_d0, f_p0]: [PathBuf; 6] = make_disks(
        dir.path(),
        &[
            "a_d0.img", "a_p0.img", "b_d0.img", "b_p0.img", "f_d0.img", "f_p0.img",
        ],
        DISK_LEN,
    )
    .try_into()
    .unwrap();

    let local_alpha = create_pool_in(
        "alpha",
        std::slice::from_ref(&a_d0),
        std::slice::from_ref(&a_p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &local_host,
    );
    let _local_beta = create_pool_in(
        "beta",
        std::slice::from_ref(&b_d0),
        std::slice::from_ref(&b_p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &local_host,
    );
    // Foreign pool ALSO named `alpha` (different GUID).
    let foreign_alpha = create_pool_in(
        "alpha",
        std::slice::from_ref(&f_d0),
        std::slice::from_ref(&f_p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &foreign_orig_host,
    );
    assert_ne!(local_alpha.array_guid, foreign_alpha.array_guid);
    let f_attached = AttachedSet::new(&[&f_d0, &f_p0]);
    let f_scan = f_attached.scan();
    let a_attached = AttachedSet::new(&[&a_d0, &a_p0]);

    // 1. Importing colliding name without `--rename` is rejected cleanly with zero host writes.
    let err_coll = import_pool(
        "alpha",
        &f_scan,
        false,
        false,
        Some(&local_host),
        Some(&run_dir),
    )
    .expect_err("colliding local pool name must be rejected");
    assert!(
        format!("{err_coll:#}").contains("already exists")
            && format!("{err_coll:#}").contains("--rename"),
        "got: {err_coll:#}"
    );
    assert_eq!(
        classify_pool_locality(foreign_alpha.array_guid, Some(&local_host)),
        PoolLocality::Foreign
    );
    assert!(
        !local_host.join(foreign_alpha.array_guid.to_hex()).exists(),
        "rejected collision must not leave pool directory"
    );

    // 2. `--rename` to another colliding local name (`beta`) is also rejected.
    let err_ren_coll = ImportPoolOp {
        pool: "alpha",
        scan: &f_scan,
        allow_missing_disks: false,
        assume_clean: false,
        rename: Some("beta"),
        force: false,
        host_config_dir: Some(&local_host),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect_err("--rename to colliding local pool name must be rejected");
    assert!(
        format!("{err_ren_coll:#}").contains("already exists"),
        "got: {err_ren_coll:#}"
    );
    assert_eq!(
        classify_pool_locality(foreign_alpha.array_guid, Some(&local_host)),
        PoolLocality::Foreign
    );

    // 3. Invalid `--rename` name is rejected upfront.
    assert!(
        ImportPoolOp {
            pool: "alpha",
            scan: &f_scan,
            allow_missing_disks: false,
            assume_clean: false,
            rename: Some("../bad"),
            force: false,
            host_config_dir: Some(&local_host),
            run_dir: Some(&run_dir),
        }
        .apply(None)
        .is_err()
    );

    // 4. `--rename` to a non-colliding name (`alpha-2`) succeeds and persists across P2 + host.
    let rep = ImportPoolOp {
        pool: "alpha",
        scan: &f_scan,
        allow_missing_disks: false,
        assume_clean: false,
        rename: Some("alpha-2"),
        force: false,
        host_config_dir: Some(&local_host),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect("--rename to non-colliding name must succeed");
    assert_eq!(rep.array_name, "alpha-2");
    assert_eq!(rep.array_guid, foreign_alpha.array_guid);
    assert!(rep.was_foreign);
    assert_eq!(
        classify_pool_locality(foreign_alpha.array_guid, Some(&local_host)),
        PoolLocality::Local
    );

    let host_cfg = read_verified_config_img(&rep.config_path).unwrap();
    assert_eq!(host_cfg.meta.array_name, "alpha-2");
    let p2_doc = smol::block_on(read_best(
        &open_p2_slice(&f_d0, false),
        Some(&PoolGuid::try_from(foreign_alpha.array_guid).unwrap()),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(p2_doc.meta.array_name, "alpha-2");

    // Existing local `alpha` remains intact.
    let lp_a = open_pool_in("alpha", &a_attached.scan(), Some(&local_host)).unwrap();
    assert_eq!(lp_a.meta.array_guid.as_guid(), local_alpha.array_guid);
    assert_eq!(lp_a.meta.array_name, "alpha");
}

#[test]
fn allocate_data_slots_exhaustion_rename_same_name_noop_and_wipe_zero_error() {
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, PayloadPartUuid};
    use ferraid_core::parity::ParityKind;

    // 1. Direct `allocate_data_slots` exhaustion when 0..=MAX_DATA_SLOT are all occupied.
    let mut members: Vec<MemberMeta> = (0u8..=ferraid_core::parity::MAX_DATA_SLOT)
        .map(|slot| {
            let mut bytes = [0x10u8; 16];
            bytes[15] = slot;
            bytes[14] = 1;
            MemberMeta::new_data(
                PayloadPartUuid::try_from(Guid(bytes)).unwrap(),
                DataSlot::new(slot).unwrap(),
                MemberState::Ok,
                16 << 20,
                None,
            )
        })
        .collect();
    members.push(MemberMeta::new_parity(
        PayloadPartUuid::try_from(Guid([0xFE; 16])).unwrap(),
        ParityKind::P,
        MemberState::Ok,
        16 << 20,
        0,
        None,
        None,
    ));
    let full_meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(Guid([0x55; 16])).unwrap(),
        array_name: PoolName::new("fullslots").unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let slot_err = allocate_data_slots(&full_meta, 1).unwrap_err();
    assert!(
        format!("{slot_err:#}").contains("no unused data slot available"),
        "expected slot exhaustion error, got: {slot_err:#}"
    );

    // 2. `rename_pool_offline` with the same name is a no-op with unchanged seqno.
    let dir = tempdir();
    let host_dir = dir.path().join("host");
    let run_dir = dir.path().join("run");
    let [d0, p0, blank]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "p0.img", "blank.img"], DISK_LEN)
            .try_into()
            .unwrap();
    let created = create_pool_in(
        "samepool",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &host_dir,
    );
    let scan = ScanConfig::only_dir(dir.path());
    let rep = rename_pool_offline(
        "samepool",
        "samepool",
        &scan,
        Some(&host_dir),
        Some(&run_dir),
    )
    .unwrap();
    assert_eq!(rep.old_name, "samepool");
    assert_eq!(rep.new_name, "samepool");
    assert_eq!(rep.array_guid, created.array_guid);
    assert_eq!(rep.seqno, 1);

    // 3. `wipe_devices_for_pool` refuses a blank device carrying no authenticated metadata.
    let wipe_err = wipe_devices_for_pool(
        std::slice::from_ref(&blank),
        "samepool",
        Some(&host_dir),
        Some(run_dir.as_path()),
    )
    .unwrap_err();
    assert!(
        format!("{wipe_err:#}")
            .contains("carries no authenticated ferraid config or intent header; refusing wipe"),
        "expected no-authenticated-metadata refusal, got: {wipe_err:#}"
    );
}

#[test]
fn add_data_disks_force_refuses_active_members_on_host_and_on_disk_placement() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};
    use ferraid_datapath::disk::planner::PlanError;

    for placement in [ConfigPlacement::Host, ConfigPlacement::OnDisk] {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&p0, DISK_LEN);
        let data_init = match placement {
            ConfigPlacement::Host => {
                make_disk(&d0, DISK_LEN);
                DataInitMode::Fresh
            }
            ConfigPlacement::OnDisk => {
                // Zero-touch adopted data disk under OnDisk carries no P2, so
                // passing only `p0` as `member_devices` satisfies
                // `require_ok_members_present` while omitting `d0`.
                make_gpt_disk(&d0, 8 << 20, "adopted-d0");
                DataInitMode::Adopt
            }
        };

        let created = format_pool_with_options(
            "guardadd",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            REGION,
            &CreateOptions {
                config_placement: placement,
                data_init,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let d0_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d0).unwrap()).into();
        let p0_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&p0).unwrap()).into();
        let scan = ScanConfig::only_dir(dir.path());

        // Separate copy outside `scan` carrying the active member's GPT UUID
        // exercises `ensure_not_pool_member` directly even when canonical path
        // dedup does not fire.
        let copy_dir = tempdir();
        let d0_copy = copy_dir.path().join("d0_copy.img");
        let p0_copy = copy_dir.path().join("p0_copy.img");
        std::fs::copy(&d0, &d0_copy).unwrap();
        std::fs::copy(&p0, &p0_copy).unwrap();

        let opts = AddOptions {
            data_init: DataInitMode::Fresh,
            clear_mode: DataClearMode::Resync,
            force: true,
            allow_parity_invalidation: false,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: None,
            run_dir: Some(run_dir.clone()),
        };

        // 1. Targeting active `data-0` directly with `--force` is rejected by
        //    canonical dedup, and a separate copy carrying `data-0`'s GPT UUID
        //    is refused by `ensure_not_pool_member` in BOTH `preview()` and `apply()`.
        let op_d0_direct = AddDisksOp {
            target: LocalPoolTarget {
                pool: "guardadd",
                scan: &scan,
                host_config_dir: opts.host_config_dir.as_deref(),
                run_dir: opts.run_dir.as_deref(),
            },
            new_data: std::slice::from_ref(&d0),
            new_parity: &[],
            opts: &opts,
        };
        assert!(op_d0_direct.preview().is_err());
        assert!(op_d0_direct.apply(None).is_err());

        let op_d0 = AddDisksOp {
            target: LocalPoolTarget {
                pool: "guardadd",
                scan: &scan,
                host_config_dir: opts.host_config_dir.as_deref(),
                run_dir: opts.run_dir.as_deref(),
            },
            new_data: std::slice::from_ref(&d0_copy),
            new_parity: &[],
            opts: &opts,
        };
        let prev_err = op_d0
            .preview()
            .expect_err("preview must refuse active data-0 even with --force");
        assert!(
            matches!(
                prev_err.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg)) if msg.contains("data-0")
            ),
            "{placement:?}: expected PreFlightFailed naming data-0 in preview, got: {prev_err:#}"
        );
        let apply_err = op_d0
            .apply(None)
            .err()
            .expect("apply must refuse active data-0 even with --force");
        assert!(
            matches!(
                apply_err.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg)) if msg.contains("data-0")
            ),
            "{placement:?}: expected PreFlightFailed naming data-0 in apply, got: {apply_err:#}"
        );

        // 2. Targeting `parity-0` with `--force` is likewise refused in BOTH `preview()` and `apply()`.
        if placement == ConfigPlacement::Host {
            let op_p0 = AddDisksOp {
                target: LocalPoolTarget {
                    pool: "guardadd",
                    scan: &scan,
                    host_config_dir: opts.host_config_dir.as_deref(),
                    run_dir: opts.run_dir.as_deref(),
                },
                new_data: std::slice::from_ref(&p0_copy),
                new_parity: &[],
                opts: &opts,
            };
            let prev_p0_err = op_p0
                .preview()
                .expect_err("preview must refuse active parity-0 even with --force");
            assert!(
                matches!(
                    prev_p0_err.downcast_ref::<PlanError>(),
                    Some(PlanError::PreFlightFailed(msg)) if msg.contains("parity-0")
                ),
                "Host: expected PreFlightFailed naming parity-0 in preview, got: {prev_p0_err:#}"
            );
            let apply_p0_err = op_p0
                .apply(None)
                .err()
                .expect("apply must refuse active parity-0 even with --force");
            assert!(
                matches!(
                    apply_p0_err.downcast_ref::<PlanError>(),
                    Some(PlanError::PreFlightFailed(msg)) if msg.contains("parity-0")
                ),
                "Host: expected PreFlightFailed naming parity-0 in apply, got: {apply_p0_err:#}"
            );
        }

        // Neither member disk was modified, and config seqno stayed at 1.
        assert_eq!(
            Sha256::digest(std::fs::read(&d0).unwrap()).as_slice(),
            &d0_sha_before,
            "{placement:?}: refused add --force must not touch data-0 bytes"
        );
        assert_eq!(
            Sha256::digest(std::fs::read(&p0).unwrap()).as_slice(),
            &p0_sha_before,
            "{placement:?}: refused add --force must not touch parity-0 bytes"
        );
        let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(env.seqno, 1);
    }
}

#[test]
fn recover_pool_accept_replica_resolves_split_brain_and_lag_two_and_enforces_guards() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};
    use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
    use ferraid_datapath::disk::planner::PlanError;
    use ferraid_datapath::disk::pool_lock::{PoolLockGuard, PoolLockedError, pool_lock_path};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, d1, p0]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "d1.img", "p0.img"], DISK_LEN)
            .try_into()
            .unwrap();
    let created = create_pool_in(
        "splitpool",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    let pool_guid = PoolGuid::try_from(created.array_guid).unwrap();
    let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
    let all_scan = ScanConfig::only_dir(dir.path());

    let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
    let d1_layout = find_member_gpt_layout(&d1).unwrap().unwrap();
    let p0_layout = find_member_gpt_layout(&p0).unwrap().unwrap();
    let d0_mu = d0_layout.meta_part_uuid.unwrap();
    let d1_mu = d1_layout.meta_part_uuid.unwrap();
    let p0_mu = p0_layout.meta_part_uuid.unwrap();

    // ---- Scenario A: Split-brain (Diverged at seqno 2) ----
    // Branch A on (d0, d1): rename to `branch-a` at seqno 2.
    {
        let (mut m, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (open_p2_slice(&d0, true), ReplicaId::Disk(d0_mu)),
                (open_p2_slice(&d1, true), ReplicaId::Disk(d1_mu)),
            ],
            Some(&pool_guid),
        ))
        .unwrap();
        smol::block_on(m.update(|meta| {
            meta.array_name = PoolName::new("branch-a").unwrap();
        }))
        .unwrap();
    }
    // Branch B on (p0, host): rename to `branch-b` at seqno 2.
    {
        let (mut m, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (open_p2_slice(&p0, true), ReplicaId::Disk(p0_mu)),
                (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
            ],
            Some(&pool_guid),
        ))
        .unwrap();
        smol::block_on(m.update(|meta| {
            meta.array_name = PoolName::new("branch-b").unwrap();
        }))
        .unwrap();
    }

    // Normal open & normal recover MUST fail with Diverged carrying structured ReplicaSummary entries.
    let err_open = open_pool_in(&pool_guid.to_hex(), &all_scan, Some(&pools_dir))
        .err()
        .expect("split-brain pool must fail normal open");
    let cfg_err = err_open
        .chain()
        .find_map(|c| c.downcast_ref::<ConfigStoreError>())
        .expect("expected ConfigStoreError::Diverged in chain");
    assert!(
        matches!(cfg_err, ConfigStoreError::Diverged { seqno: 2, replicas } if replicas.len() == 4),
        "expected Diverged at seqno 2 with 4 replica summaries, got: {cfg_err:?}"
    );
    assert!(
        recover_pool_offline(
            &pool_guid.to_hex(),
            &all_scan,
            false,
            Some(&pools_dir),
            Some(&run_dir)
        )
        .is_err(),
        "normal recover without --accept-replica must fail on split-brain"
    );

    // Missing active member (`p0` omitted) fails closed without `--allow-missing-disks` in both preview() and apply().
    let without_p0 = AttachedSet::new(&[&d0, &d1]);
    let without_p0_scan = without_p0.scan();
    let op_missing = RecoverPoolOp {
        target: LocalPoolTarget {
            pool: &pool_guid.to_hex(),
            scan: &without_p0_scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        accept_replica: Some("data-0".into()),
        allow_missing_disks: false,
    };
    let prev_missing_err = op_missing.preview().unwrap_err();
    assert!(
        matches!(
            prev_missing_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1 && missing[0].label == "parity-0"
        ),
        "preview with missing active config member must return MissingMembers(parity-0, overridable=true), got: {prev_missing_err:#}"
    );
    let apply_missing_err = op_missing.apply(None).unwrap_err();
    assert!(
        matches!(
            apply_missing_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1 && missing[0].label == "parity-0"
        ),
        "apply with missing active config member must return MissingMembers(parity-0, overridable=true), got: {apply_missing_err:#}"
    );
    // With `allow_missing_disks: true`, preview succeeds cleanly even with `p0` absent!
    let op_missing_ok = RecoverPoolOp {
        allow_missing_disks: true,
        ..op_missing
    };
    assert!(op_missing_ok.preview().is_ok());

    // Cloned disk (duplicate MetaPartUuid) fails closed in both preview() and apply().
    let clone_dir = tempdir();
    let d0_clone = clone_dir.path().join("d0_clone.img");
    std::fs::copy(&d0, &d0_clone).unwrap();
    let with_clone = AttachedSet::new(&[&d0, &d0_clone, &d1, &p0]);
    let with_clone_scan = with_clone.scan();
    let op_cloned = RecoverPoolOp {
        target: LocalPoolTarget {
            pool: &pool_guid.to_hex(),
            scan: &with_clone_scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        accept_replica: Some("host".into()),
        allow_missing_disks: false,
    };
    assert!(
        format!("{:#}", op_cloned.preview().unwrap_err()).contains("duplicate GPT Partition 2"),
        "cloned disk must be rejected in preview"
    );
    assert!(
        format!("{:#}", op_cloned.apply(None).unwrap_err()).contains("duplicate GPT Partition 2"),
        "cloned disk must be rejected in apply"
    );

    // Preview + stale plan check + PoolLockGuard contention + successful apply with `--accept-replica data-0`.
    let op_accept_d0 = RecoverPoolOp {
        target: LocalPoolTarget {
            pool: &pool_guid.to_hex(),
            scan: &all_scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        accept_replica: Some("data-0".into()),
        allow_missing_disks: false,
    };
    let plan = op_accept_d0.preview().unwrap();
    assert_eq!(plan.config_seqno, 2);
    assert!(plan.summary.contains("data-0") && plan.summary.contains("seqno 3"));

    let mut stale_plan = plan.clone();
    stale_plan.config_seqno = 99;
    assert!(matches!(
        op_accept_d0
            .apply(Some(&stale_plan))
            .unwrap_err()
            .downcast_ref::<PlanError>(),
        Some(PlanError::StalePlan(_))
    ));

    // Held pool lock must fail closed with PoolLockedError.
    {
        let _held = PoolLockGuard::acquire(&pool_lock_path(&run_dir, created.array_guid)).unwrap();
        let lock_err = op_accept_d0.apply(Some(&plan)).unwrap_err();
        assert!(
            lock_err.downcast_ref::<PoolLockedError>().is_some(),
            "expected PoolLockedError, got: {lock_err:#}"
        );
    }

    let rep = op_accept_d0.apply(Some(&plan)).unwrap();
    assert_eq!(rep.array_name, "branch-a");
    assert_eq!(rep.array_guid, created.array_guid);
    assert_eq!(rep.prev_seqno, 2);
    assert_eq!(rep.new_seqno, 3);
    assert_eq!(rep.replicas_synced, 4);

    // Standard open now succeeds cleanly at seqno 3 and every replica holds `branch-a`!
    let lp = open_pool_in("branch-a", &all_scan, Some(&pools_dir)).unwrap();
    assert_eq!(lp.seqno, 3);
    assert_eq!(lp.meta.array_name, "branch-a");
    drop(lp);

    // ---- Scenario B: Lag >= 2 (LineageDiverged) & all target selector formats ----
    // Advance (d0, p0, host) by 2 commits to seqno 5, leaving d1 lagging at seqno 3 (gap = 2).
    {
        let (mut m, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (open_p2_slice(&d0, true), ReplicaId::Disk(d0_mu)),
                (open_p2_slice(&p0, true), ReplicaId::Disk(p0_mu)),
                (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
            ],
            Some(&pool_guid),
        ))
        .unwrap();
        smol::block_on(m.update(|meta| {
            meta.array_name = PoolName::new("advance-4").unwrap();
        }))
        .unwrap();
        smol::block_on(m.update(|meta| {
            meta.array_name = PoolName::new("advance-5").unwrap();
        }))
        .unwrap();
    }

    let err_lag = open_pool_in(&pool_guid.to_hex(), &all_scan, Some(&pools_dir))
        .err()
        .expect("lag >= 2 active replica must fail normal open");
    let lag_cfg_err = err_lag
        .chain()
        .find_map(|c| c.downcast_ref::<ConfigStoreError>())
        .expect("expected ConfigStoreError::LineageDiverged in chain");
    assert!(
        matches!(
            lag_cfg_err,
            ConfigStoreError::LineageDiverged {
                older_seq: 3,
                newer_seq: 5,
                replicas,
            } if replicas.len() == 4
        ),
        "expected LineageDiverged(3 vs 5), got: {lag_cfg_err:?}"
    );

    // Verify every target format resolves cleanly in preview().
    let selector_cases = [
        "host".to_string(),
        "host:0".to_string(),
        "config.img".to_string(),
        "data-0".to_string(),
        format!("disk:{d0_mu}"),
        d0_mu.to_string(),
        d0_layout.payload_part_uuid.to_string(),
        d0.display().to_string(),
    ];
    for sel in &selector_cases {
        let p = RecoverPoolOp {
            target: LocalPoolTarget {
                pool: &pool_guid.to_hex(),
                scan: &all_scan,
                host_config_dir: Some(&pools_dir),
                run_dir: Some(&run_dir),
            },
            accept_replica: Some(sel.clone()),
            allow_missing_disks: false,
        }
        .preview()
        .unwrap_or_else(|e| panic!("selector {sel:?} failed preview: {e:#}"));
        assert_eq!(p.config_seqno, 5, "selector {sel:?}");
    }

    // Apply using `--accept-replica host`: commits at seqno 6 across all 4 replicas!
    let rep_lag = RecoverPoolOp {
        target: LocalPoolTarget {
            pool: &pool_guid.to_hex(),
            scan: &all_scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        accept_replica: Some("host".into()),
        allow_missing_disks: false,
    }
    .apply(None)
    .unwrap();
    assert_eq!(rep_lag.array_name, "advance-5");
    assert_eq!(rep_lag.prev_seqno, 5);
    assert_eq!(rep_lag.new_seqno, 6);
    assert_eq!(rep_lag.replicas_synced, 4);

    let lp_final = open_pool_in("advance-5", &all_scan, Some(&pools_dir)).unwrap();
    assert_eq!(lp_final.seqno, 6);
    assert_eq!(lp_final.meta.array_name, "advance-5");
    drop(lp_final);

    // ---- Scenario C: Blank/corrupt-P2 active disk + retired/failed disk present ----
    // 1. Mark `d1` Failed on (d0, p0, host) at seqno 7 -> `d1` is now a retired/failed disk.
    // 2. Also bump `d1` independently to seqno 8 (`retired-branch`) so `d1` has a higher seqno
    //    than active replicas AND conflicts with them; zero `p0`'s P2 (blank/corrupt active P2!).
    // 3. Running `--accept-replica host` MUST repair `p0`'s blank P2, commit at seqno 9
    //    (> max_observed_seqno = 8), and leave `d1` (retired/failed) byte-for-byte untouched!
    {
        let (mut m, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (open_p2_slice(&d0, true), ReplicaId::Disk(d0_mu)),
                (open_p2_slice(&p0, true), ReplicaId::Disk(p0_mu)),
                (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
            ],
            Some(&pool_guid),
        ))
        .unwrap();
        smol::block_on(m.update(|meta| {
            meta.members
                .iter_mut()
                .find(|mm| mm.label() == "data-1")
                .unwrap()
                .state = MemberState::Failed;
            meta.array_name = PoolName::new("active-d1-failed").unwrap();
        }))
        .unwrap();
    }
    // Bump retired `d1` alone to seqno 7 then seqno 8 so it carries a stale divergent branch.
    {
        let (mut m_ret, _) = smol::block_on(ConfigMirror::assemble(
            vec![(open_p2_slice(&d1, true), ReplicaId::Disk(d1_mu))],
            Some(&pool_guid),
        ))
        .unwrap();
        smol::block_on(m_ret.update(|meta| {
            meta.array_name = PoolName::new("retired-7").unwrap();
        }))
        .unwrap();
        smol::block_on(m_ret.update(|meta| {
            meta.array_name = PoolName::new("retired-8").unwrap();
        }))
        .unwrap();
    }
    // Wipe `p0`'s Partition 2 A/B config slots to simulate a blank/corrupt active P2.
    {
        use ferraid_core::blockdev::{AlignedBuf, BlockDev};
        let p0_p2 = open_p2_slice(&p0, true);
        let zero = AlignedBuf::new(8192);
        smol::block_on(async {
            p0_p2.write_at(0, &zero).await.unwrap();
            p0_p2.flush().await.unwrap();
        });
    }
    let d1_before = std::fs::read(&d1).unwrap();

    // Even while retired `d1` is held under an exclusive flock, `--accept-replica host`
    // must NOT lock or open `d1` RW and must repair `p0`'s blank P2 cleanly!
    let _retired_lock = ferraid_datapath::disk::device::open_exclusive_backing::<
        ferraid_datapath::disk::device::ReadWrite,
    >(&d1)
    .unwrap();
    let rep_blank = RecoverPoolOp {
        target: LocalPoolTarget {
            pool: &pool_guid.to_hex(),
            scan: &all_scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        accept_replica: Some("host".into()),
        allow_missing_disks: false,
    }
    .apply(None)
    .unwrap();
    assert_eq!(rep_blank.array_name, "active-d1-failed");
    assert_eq!(rep_blank.prev_seqno, 8);
    assert_eq!(rep_blank.new_seqno, 9);
    // Active replicas are d0, p0 (repaired from blank!), and host = 3 (retired d1 excluded!).
    assert_eq!(rep_blank.replicas_synced, 3);
    drop(_retired_lock);

    // Retired `d1` must be byte-for-byte untouched!
    assert_eq!(
        std::fs::read(&d1).unwrap(),
        d1_before,
        "retired/failed disk must not be modified by --accept-replica"
    );
    // Active `p0`'s formerly blank P2 must now carry seqno 9 (`active-d1-failed`).
    let p0_doc = smol::block_on(ferraid_core::config_store::read_best(
        &open_p2_slice(&p0, false),
        Some(&pool_guid),
    ))
    .unwrap()
    .expect("p0 blank P2 must be repaired by --accept-replica");
    assert_eq!(p0_doc.seqno, 9);
    assert_eq!(p0_doc.meta.array_name, "active-d1-failed");

    // Standard open with all 3 disks (including retired d1 at seqno 8) now succeeds cleanly at seqno 9!
    let lp_repaired = open_pool_in("active-d1-failed", &all_scan, Some(&pools_dir)).unwrap();
    assert_eq!(lp_repaired.seqno, 9);
    assert_eq!(lp_repaired.meta.array_name, "active-d1-failed");
}

fn mark_intent_clean(pools_dir: &Path, array_guid: Guid, member_guid: Guid) {
    let ipath = pool_intent_path(pools_dir, &array_guid.to_hex(), &member_guid.to_hex());
    let idev = FileDev::open(&ipath, true).unwrap();
    let intent = smol::block_on(open_parity_intent(idev, *array_guid.as_bytes(), None))
        .unwrap()
        .expect("valid intent");
    let all = intent.dirty_regions();
    if !all.is_empty() {
        smol::block_on(intent.clear_dirty(&all)).unwrap();
    }
    smol::block_on(intent.set_clean_shutdown()).unwrap();
    assert!(intent.was_clean_shutdown());
    assert!(intent.dirty_regions().is_empty());
}

#[test]
fn add_parity_upgrades_p_to_q_to_r_keeps_existing_clean_and_enforces_guards() {
    use crate::admin::op::OfflineOp;
    use ferraid_core::parity::ParityKind;
    use ferraid_datapath::disk::planner::PlanError;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, d1, p0, p1, p2, p3]: [PathBuf; 6] = make_disks(
        dir.path(),
        &["d0.img", "d1.img", "p0.img", "p1.img", "p2.img", "p3.img"],
        DISK_LEN,
    )
    .try_into()
    .unwrap();
    let tiny_p = dir.path().join("tiny_p.img");
    make_disk(&tiny_p, 14 << 20);

    let created = create_pool_in(
        "growpar",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    mark_p3_intent_clean(&p0, created.array_guid);

    let base_opts = AddOptions {
        host_config_dir: Some(pools_dir.clone()),
        run_dir: Some(run_dir.clone()),
        ..Default::default()
    };

    let scan = ScanConfig::only_dir(dir.path());
    // 1. Undersized parity disk is cleanly rejected before touching anything.
    let err_small = add_disks_with_options(
        "growpar",
        &scan,
        &[],
        std::slice::from_ref(&tiny_p),
        &base_opts,
    )
    .err()
    .expect("undersized parity must fail");
    assert!(
        format!("{err_small:#}").contains("too small"),
        "unexpected err: {err_small:#}"
    );

    // 2. Active pool member passed to `--parity --force` (even as a distinct
    //    file carrying the active member's GPT UUID) is unconditionally refused
    //    in BOTH `preview()` and `apply()` by `ensure_not_pool_member`, leaving
    //    disks byte-for-byte untouched.
    {
        let h_dir = tempdir();
        let h_pools = h_dir.path().join("pools");
        let h_run = h_dir.path().join("run");
        let [hd0, hp0]: [PathBuf; 2] = make_disks(h_dir.path(), &["hd0.img", "hp0.img"], DISK_LEN)
            .try_into()
            .unwrap();
        create_pool_in(
            "hostpar",
            std::slice::from_ref(&hd0),
            std::slice::from_ref(&hp0),
            ConfigPlacement::Host,
            DataInitMode::Fresh,
            &h_pools,
        );
        let hd0_sha: [u8; 32] = Sha256::digest(std::fs::read(&hd0).unwrap()).into();
        let hp0_sha: [u8; 32] = Sha256::digest(std::fs::read(&hp0).unwrap()).into();
        let h_scan = ScanConfig::only_dir(h_dir.path());
        let copy_dir = tempdir();
        let hd0_copy = copy_dir.path().join("hd0_copy.img");
        let hp0_copy = copy_dir.path().join("hp0_copy.img");
        std::fs::copy(&hd0, &hd0_copy).unwrap();
        std::fs::copy(&hp0, &hp0_copy).unwrap();
        let force_opts = AddOptions {
            force: true,
            host_config_dir: Some(h_pools.clone()),
            run_dir: Some(h_run.clone()),
            ..Default::default()
        };
        for (dev, expected_lbl) in [(&hd0_copy, "data-0"), (&hp0_copy, "parity-0")] {
            let active_op = AddDisksOp {
                target: crate::admin::op::LocalPoolTarget {
                    pool: "hostpar",
                    scan: &h_scan,
                    host_config_dir: Some(&h_pools),
                    run_dir: Some(&h_run),
                },
                new_data: &[],
                new_parity: std::slice::from_ref(dev),
                opts: &force_opts,
            };
            assert!(matches!(
                active_op.preview().unwrap_err().downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg)) if msg.contains(expected_lbl)
            ));
            assert!(matches!(
                active_op.apply(None).err().unwrap().downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg)) if msg.contains(expected_lbl)
            ));
        }
        assert_eq!(
            Sha256::digest(std::fs::read(&hd0).unwrap()).as_slice(),
            &hd0_sha
        );
        assert_eq!(
            Sha256::digest(std::fs::read(&hp0).unwrap()).as_slice(),
            &hp0_sha
        );
    }

    // 3. Add Q (`parity-1`): preview emits `OnlineParitySync` (NOT `FullParityResync`),
    //    existing P intent log stays CLEAN, ONLY Q is all-dirty (`parity_epoch = 0`).
    let q_plan = AddDisksOp {
        target: crate::admin::op::LocalPoolTarget {
            pool: "growpar",
            scan: &scan,
            host_config_dir: Some(&pools_dir),
            run_dir: base_opts.run_dir.as_deref(),
        },
        new_data: &[],
        new_parity: std::slice::from_ref(&p1),
        opts: &base_opts,
    }
    .preview()
    .unwrap();
    assert!(
        q_plan.impacts.iter().any(|i| matches!(
            i,
            ferraid_proto::rpc::PlanImpact::OnlineParitySync {
                parity_disks: 1,
                bytes
            } if *bytes > 0
        )),
        "expected OnlineParitySync on parity add preview, got {:?}",
        q_plan.impacts
    );
    assert!(
        !q_plan
            .impacts
            .iter()
            .any(|i| matches!(i, ferraid_proto::rpc::PlanImpact::FullParityResync { .. })),
        "parity add preview must omit FullParityResync, got {:?}",
        q_plan.impacts
    );
    let rep_q =
        add_disks_with_options("growpar", &scan, &[], std::slice::from_ref(&p1), &base_opts)
            .unwrap();
    assert_eq!(rep_q.added.len(), 1);
    assert_eq!(rep_q.added[0].0, "parity-1");
    assert_eq!(
        rep_q.parity_marked, 0,
        "existing P must NOT be marked dirty"
    );
    assert_eq!(rep_q.new_parity_initialized, 1);
    assert_eq!(rep_q.parity_resync_kind, AddParityResyncKind::NewParityOnly);
    assert_eq!(rep_q.regions_to_sync, created.regions_to_sync);

    let p0_intent = smol::block_on(open_parity_intent(
        open_p3_slice(&p0, false),
        *created.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .unwrap();
    assert!(p0_intent.was_clean_shutdown());
    assert!(p0_intent.dirty_regions().is_empty());

    let p1_intent = smol::block_on(open_parity_intent(
        open_p3_slice(&p1, false),
        *created.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .unwrap();
    assert!(!p1_intent.was_clean_shutdown());
    assert_eq!(p1_intent.params().parity_epoch(), 0);
    assert_eq!(
        p1_intent.dirty_regions().len() as u64,
        created.regions_to_sync
    );

    // Mark Q clean too, then add R (`parity-2`).
    mark_p3_intent_clean(&p1, created.array_guid);
    let rep_r =
        add_disks_with_options("growpar", &scan, &[], std::slice::from_ref(&p2), &base_opts)
            .unwrap();
    assert_eq!(rep_r.added[0].0, "parity-2");
    assert_eq!(rep_r.parity_marked, 0);
    assert_eq!(rep_r.new_parity_initialized, 1);

    // Config carries P, Q, R in order.
    let lp = open_pool_in("growpar", &scan, Some(&pools_dir)).unwrap();
    let pkinds: Vec<ParityKind> = lp
        .meta
        .members_of(MemberRole::Parity)
        .filter_map(|m| ParityKind::try_from(m.slot()).ok())
        .collect();
    assert_eq!(pkinds, vec![ParityKind::P, ParityKind::Q, ParityKind::R]);
    drop(lp);

    // Existing P and Q remain clean; ONLY R is all-dirty.
    for p in [&p0, &p1] {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(p, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        assert!(log.was_clean_shutdown());
        assert!(log.dirty_regions().is_empty());
    }
    let p2_intent = smol::block_on(open_parity_intent(
        open_p3_slice(&p2, false),
        *created.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .unwrap();
    assert!(!p2_intent.was_clean_shutdown());
    assert_eq!(p2_intent.params().parity_epoch(), 0);
    assert_eq!(
        p2_intent.dirty_regions().len() as u64,
        created.regions_to_sync
    );

    // 4. Attempting to add a 4th parity disk is cleanly rejected.
    let err_4th =
        add_disks_with_options("growpar", &scan, &[], std::slice::from_ref(&p3), &base_opts)
            .err()
            .expect("4th parity must be rejected");
    assert!(
        format!("{err_4th:#}").contains("max 3"),
        "unexpected err: {err_4th:#}"
    );
}

#[test]
fn add_data_clear_zeroes_payload_keeps_parity_clean_and_guards_tail_expansion() {
    use crate::admin::op::OfflineOp;
    use ferraid_proto::rpc::PlanImpact;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");

    // Start with d0 = 18 MiB (7 MiB usable), p0 = 32 MiB (21 MiB usable) so parity has headroom for tail expansion.
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, 18 << 20);
    make_disk(&p0, 32 << 20);

    let created = create_pool_in(
        "cleartank",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    let old_cover = created.parity_cover;
    let old_regions = old_cover.div_ceil(REGION);
    mark_p3_intent_clean(&p0, created.array_guid);

    // 1. Default online `Clear` with new data disk <= old_parity_cover:
    //    Commits as `MemberState::Clearing` with blank Partition 2 (excluded from
    //    active config mirror until promoted), schedules zero parity resync, and
    //    leaves existing `parity-0` intent log CLEAN.
    let d1 = dir.path().join("d1.img");
    make_disk(&d1, 18 << 20);
    let clear_opts = AddOptions {
        clear_mode: DataClearMode::Clear,
        force: false,
        host_config_dir: Some(pools_dir.clone()),
        run_dir: Some(run_dir.clone()),
        ..Default::default()
    };
    let scan = ScanConfig::only_dir(dir.path());
    let op_same = AddDisksOp {
        target: crate::admin::op::LocalPoolTarget {
            pool: "cleartank",
            scan: &scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        new_data: std::slice::from_ref(&d1),
        new_parity: &[],
        opts: &clear_opts,
    };
    let plan_same = op_same.preview().unwrap();
    assert!(
        plan_same
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::ZeroFillsDevice { bytes, .. } if *bytes > 0)),
        "expected ZeroFillsDevice impact: {:?}",
        plan_same.impacts
    );
    assert!(
        !plan_same
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::FullParityResync { .. })),
        "<= old_parity_cover online clear must schedule zero resync: {:?}",
        plan_same.impacts
    );

    let rep_same = op_same.apply(Some(&plan_same)).unwrap();
    assert_eq!(rep_same.parity_marked, 0);
    assert_eq!(rep_same.regions_to_sync, 0);
    assert_eq!(rep_same.parity_resync_kind, AddParityResyncKind::None);
    assert_eq!(rep_same.clearing_disks, 1);
    assert!(rep_same.online_clearing_bytes > 0);

    // d1 is committed as MemberState::Clearing with blank Partition 2 (inactive
    // config replica until promoted online).
    let lp_mid = open_pool_in("cleartank", &scan, Some(&pools_dir)).unwrap();
    let d1_meta = lp_mid
        .meta
        .members
        .iter()
        .find(|m| m.label() == "data-1")
        .expect("data-1 present");
    assert_eq!(d1_meta.state, MemberState::Clearing);
    drop(lp_mid);
    let d1_gpt = find_member_gpt_layout(&d1).unwrap().expect("GPT on d1");
    let d1_meta_start = d1_gpt.meta_start.expect("Partition 2 on d1");
    let d1_meta_len = d1_gpt.meta_len.expect("Partition 2 len on d1");
    {
        let fdev = FileDev::open(&d1, false).unwrap();
        let slice = fdev.slice(d1_meta_start, d1_meta_len).unwrap();
        let inspected = smol::block_on(ferraid_core::format::config_page::inspect_config_device(
            &slice,
        ))
        .unwrap();
        assert_eq!(
            inspected.slots[0],
            ferraid_core::format::config_page::SlotInspectStatus::Blank
        );
        assert_eq!(
            inspected.slots[1],
            ferraid_core::format::config_page::SlotInspectStatus::Blank
        );
    }

    // Existing parity-0 same-disk P3 intent log must remain CLEAN!
    {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        assert!(log.was_clean_shutdown());
        assert!(log.dirty_regions().is_empty());
    }

    // 2. Default online `Clear` with new data disk > old_parity_cover (tail expansion):
    //    Pre-dirty region 2 on p0 first to prove `expand_parity_intent_clean`
    //    preserves ONLY pre-existing dirty bits `< old_regions` while keeping ALL
    //    new tail regions `[old_regions..new_regions)` CLEAN (zero boot recovery block).
    {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, true),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        smol::block_on(log.mark_dirty(2..3)).unwrap();
    }

    let d2 = dir.path().join("d2.img");
    make_disk(&d2, 24 << 20);
    let op_expand = AddDisksOp {
        target: crate::admin::op::LocalPoolTarget {
            pool: "cleartank",
            scan: &scan,
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        new_data: std::slice::from_ref(&d2),
        new_parity: &[],
        opts: &clear_opts,
    };
    let plan_expand = op_expand.preview().unwrap();
    assert!(
        !plan_expand
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::FullParityResync { .. })),
        "online clear tail expansion must NOT emit blocking parity resync impacts: {:?}",
        plan_expand.impacts
    );
    let rep_expand = op_expand.apply(Some(&plan_expand)).unwrap();
    assert_eq!(rep_expand.parity_marked, 0);
    assert_eq!(rep_expand.regions_to_sync, 0);
    assert_eq!(rep_expand.parity_resync_kind, AddParityResyncKind::None);
    assert_eq!(rep_expand.clearing_disks, 1);

    let lp_after = open_pool_in("cleartank", &scan, Some(&pools_dir)).unwrap();
    let new_cover = lp_after.meta.parity_cover();
    assert!(new_cover > old_cover);
    let new_regions = new_cover.div_ceil(REGION);
    assert!(new_regions > old_regions);
    let d2_guid = lp_after
        .meta
        .members
        .iter()
        .find(|m| m.label() == "data-2")
        .unwrap()
        .part_uuid;
    drop(lp_after);

    {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(log.params().region_count(), new_regions);
        assert_eq!(
            log.dirty_regions(),
            vec![2],
            "expand_parity_intent_clean must preserve pre-existing dirty bit 2 while keeping tail [{old_regions}..{new_regions}) clean"
        );
    }

    // 2b. Seed a `ClearData` checkpoint for `data-2`, then run offline `disk remove data-2`:
    //     Must skip full resync, shrink `parity_cover` cleanly back to `old_cover`
    //     preserving dirty bit 2 via `shrink_parity_intent_clean`, and remove the checkpoint!
    {
        let cp_path = ferraid_datapath::disk::checkpoints::checkpoints_path(
            &pools_dir,
            &created.array_guid.to_hex(),
        );
        let cps = ferraid_core::checkpoints::TaskCheckpoints::single(
            ferraid_core::meta::PoolGuid::try_from(created.array_guid).unwrap(),
            ferraid_core::checkpoints::TaskCheckpoint {
                task_kind: ferraid_core::checkpoints::TaskKind::ClearData,
                clean_pause: true,
                phase: ferraid_core::checkpoints::CLEAR_PHASE_PAYLOAD,
                old_part_uuid: d2_guid,
                new_part_uuid: d2_guid,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 1 << 20,
                parity_epoch: 0,
            },
        );
        ferraid_datapath::disk::checkpoints::write_checkpoints(&cp_path, &cps).unwrap();
    }
    let rem_rep = remove_disk_with_wipe(
        "cleartank",
        &scan,
        "data-2",
        false,
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !rem_rep.parity_resync,
        "removing a Clearing disk must not trigger FullParityResync"
    );
    {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            log.params().region_count(),
            old_regions,
            "shrink_parity_intent_clean must restore region_count after removing larger Clearing disk"
        );
        assert_eq!(
            log.dirty_regions(),
            vec![2],
            "shrink_parity_intent_clean must preserve dirty bits < new_region_count"
        );
        let cp_path = ferraid_datapath::disk::checkpoints::checkpoints_path(
            &pools_dir,
            &created.array_guid.to_hex(),
        );
        let cps = ferraid_datapath::disk::checkpoints::read_checkpoints(&cp_path).unwrap();
        assert!(
            cps.is_none_or(|c| !c.entries.iter().any(|e| e.old_part_uuid == d2_guid)),
            "removing a Clearing disk must remove its ClearData checkpoint entry"
        );
    }
}

#[test]
fn rebind_on_disk_pool_refuses_missing_ok_config_member_with_resolution_guidance() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let d0_moved = dir.path().join("d0_moved.img");
    // OnDisk pool with adopted data-0 (no P2, rebind-eligible) and fresh data-1 + parity-0 (with P2).
    make_gpt_disk(&d0, 16 << 20, "d0");
    make_disk(&d1, DISK_LEN);
    make_disk(&p0, 28 << 20);
    make_gpt_disk(&d0_moved, 16 << 20, "d0_moved");

    create_pool_in(
        "ondiskrebind",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Adopt,
        &pools_dir,
    );
    let full_scan = ScanConfig::only_dir(dir.path());
    add_data_disks_with_options(
        "ondiskrebind",
        &full_scan,
        std::slice::from_ref(&d1),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    // Omit `data-1` (an Ok config-bearing member) while attempting to rebind `data-0`.
    let without_d1 = AttachedSet::new(&[&d0, &p0]);
    let err = rebind_disks(
        "ondiskrebind",
        &without_d1.scan(),
        &[("data-0".into(), d0_moved)],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .expect_err("rebind on OnDisk pool must refuse when an Ok config member is missing");

    let missing_err = err
        .downcast_ref::<AssembleError>()
        .expect("expected AssembleError::MissingMembers");
    match missing_err {
        AssembleError::MissingMembers {
            missing,
            overridable,
            ..
        } => {
            assert!(
                !*overridable,
                "offline rebind refusal must be hard-refused (not overridable)"
            );
            assert_eq!(missing.len(), 1);
            assert_eq!(missing[0].label, "data-1");
        }
        other => panic!("expected MissingMembers, got: {other:?}"),
    }
    let msg = format!("{err:#}");
    assert!(
        msg.contains("ferraid disk fail") && msg.contains("ferraid disk replace"),
        "rebind refusal must include fail/replace guidance, got: {msg}"
    );
}

#[test]
fn plain_recover_requires_allow_missing_disks_when_ok_member_missing() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, d1, p0]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "d1.img", "p0.img"], DISK_LEN)
            .try_into()
            .unwrap();
    create_pool_in(
        "recovmiss",
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let without_d1 = AttachedSet::new(&[&d0, &p0]);
    let err = recover_pool_offline(
        "recovmiss",
        &without_d1.scan(),
        false,
        Some(&pools_dir),
        Some(&run_dir),
    )
    .expect_err("plain recover must fail when Ok member is missing without --allow-missing-disks");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1 && missing[0].label == "data-1"
        ),
        "expected MissingMembers(data-1, overridable=true), got: {err:#}"
    );

    let rep = recover_pool_offline(
        "recovmiss",
        &without_d1.scan(),
        true,
        Some(&pools_dir),
        Some(&run_dir),
    )
    .expect("plain recover with allow_missing_disks=true must succeed");
    assert_eq!(rep.new_seqno, 2);
}

#[test]
fn disk_add_non_blank_warns_destructive_and_adopt_requires_parity_invalidation_guard() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};
    use ferraid_datapath::disk::planner::PlanError;
    use ferraid_proto::rpc::PlanImpact;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d_gpt = dir.path().join("d_gpt.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, 32 << 20);
    make_gpt_disk(&d_gpt, DISK_LEN, "existing-gpt");
    stamp_xfs_magic(&d_gpt, 1 << 20, &[0x6B; 16]);
    let d_gpt_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d_gpt).unwrap()).into();

    let created = create_pool_in(
        "safegrow",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    mark_p3_intent_clean(&p0, created.array_guid);

    let scan = ScanConfig::only_dir(dir.path());
    let target = LocalPoolTarget {
        pool: "safegrow",
        scan: &scan,
        host_config_dir: Some(&pools_dir),
        run_dir: Some(&run_dir),
    };

    // 1. Unflagged `disk add --data` on a populated GPT+XFS disk MUST emit
    //    ForeignSignature (including inner XFS in GPT part 1) + DestroysData +
    //    required.force = true, and NEVER AdoptsExistingData!
    let unflagged_opts = AddOptions {
        host_config_dir: Some(pools_dir.clone()),
        run_dir: Some(run_dir.clone()),
        ..Default::default()
    };
    let unflagged_op = AddDisksOp {
        target,
        new_data: std::slice::from_ref(&d_gpt),
        new_parity: &[],
        opts: &unflagged_opts,
    };
    let unflagged_plan = unflagged_op.preview().unwrap();
    assert!(unflagged_plan.required_confirmations.force);
    assert!(!unflagged_plan.required_confirmations.adopt);
    assert!(
        unflagged_plan
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::DestroysData { .. })),
        "unflagged disk add on non-blank disk must emit DestroysData: {:?}",
        unflagged_plan.impacts
    );
    assert!(
        unflagged_plan.impacts.iter().any(|i| matches!(
            i,
            PlanImpact::ForeignSignature { signature, .. }
                if signature.contains("Xfs filesystem in GPT part 1")
        )),
        "unflagged disk add must name inner GPT XFS signature: {:?}",
        unflagged_plan.impacts
    );
    assert!(
        !unflagged_plan
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. })),
        "unflagged disk add must NOT suggest adoption: {:?}",
        unflagged_plan.impacts
    );

    // 2. `disk add --data --keep-existing-data` WITHOUT `--allow-parity-invalidation`:
    //    preview requires both flags; apply(None) and apply(Some(&plan)) fail with
    //    typed MissingConfirmation without modifying disk or parity intent log.
    let adopt_unconfirmed_opts = AddOptions {
        data_init: DataInitMode::Adopt,
        allow_parity_invalidation: false,
        host_config_dir: Some(pools_dir.clone()),
        run_dir: Some(run_dir.clone()),
        ..Default::default()
    };
    let adopt_unconfirmed_op = AddDisksOp {
        target,
        new_data: std::slice::from_ref(&d_gpt),
        new_parity: &[],
        opts: &adopt_unconfirmed_opts,
    };
    let adopt_plan = adopt_unconfirmed_op.preview().unwrap();
    assert!(adopt_plan.required_confirmations.adopt);
    assert!(adopt_plan.required_confirmations.allow_parity_invalidation);
    assert!(!adopt_plan.required_confirmations.force);
    assert!(
        adopt_plan.impacts.iter().any(
            |i| matches!(i, PlanImpact::AdoptsExistingData { fstype: Some(fs), .. } if fs == "xfs")
        ),
        "expected xfs fstype from GPT part 1 in AdoptsExistingData: {:?}",
        adopt_plan.impacts
    );
    for res in [
        adopt_unconfirmed_op.apply(None),
        adopt_unconfirmed_op.apply(Some(&adopt_plan)),
    ] {
        let err = res
            .err()
            .expect("missing --allow-parity-invalidation must fail");
        assert!(
            matches!(
                err.downcast_ref::<PlanError>(),
                Some(PlanError::MissingConfirmation(msg))
                    if msg.contains("--allow-parity-invalidation")
            ),
            "expected MissingConfirmation, got: {err:#}"
        );
    }
    // Disk and clean parity intent log must remain completely untouched.
    assert_eq!(
        Sha256::digest(std::fs::read(&d_gpt).unwrap()).as_slice(),
        &d_gpt_sha_before
    );
    {
        let log = smol::block_on(open_parity_intent(
            open_p3_slice(&p0, false),
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .unwrap();
        assert!(log.was_clean_shutdown());
        assert!(log.dirty_regions().is_empty());
    }

    // 3. `validate_add_flags` rejects incompatible `--allow-parity-invalidation` combos.
    let one_data = vec![PathBuf::from("/dev/null")];
    let one_parity = vec![PathBuf::from("/dev/zero")];
    for bad in [
        // Standalone without --keep-existing-data
        AddOptions {
            allow_parity_invalidation: true,
            ..Default::default()
        },
        // With --force
        AddOptions {
            force: true,
            allow_parity_invalidation: true,
            ..Default::default()
        },
        // With --clear
        AddOptions {
            clear_mode: DataClearMode::Clear,
            allow_parity_invalidation: true,
            ..Default::default()
        },
    ] {
        assert!(
            validate_add_flags(&one_data, &[], &bad).is_err(),
            "expected validate_add_flags error for {bad:?}"
        );
    }
    assert!(
        validate_add_flags(
            &[],
            &one_parity,
            &AddOptions {
                data_init: DataInitMode::Adopt,
                allow_parity_invalidation: true,
                ..Default::default()
            }
        )
        .is_err(),
        "parity-only add must reject --keep-existing-data --allow-parity-invalidation"
    );

    // 4. `push_clear_data_impacts` emits explicit DestroysData + ZeroFillsDevice on
    //    `--host-only-config` partition leaves (`is_partition == true`) while avoiding
    //    duplicate DestroysData on whole disks (`is_partition == false`).
    let mut part_impacts = Vec::new();
    push_clear_data_impacts(&mut part_impacts, "/dev/sda1".into(), 4 << 30, true);
    assert!(matches!(
        part_impacts.as_slice(),
        [
            PlanImpact::DestroysData { device: d1, detail },
            PlanImpact::ZeroFillsDevice { device: d2, bytes }
        ] if d1 == "/dev/sda1" && d2 == "/dev/sda1" && *bytes == (4 << 30) && detail.contains("ALL EXISTING DATA WILL BE DESTROYED")
    ));
    let mut whole_impacts = Vec::new();
    push_clear_data_impacts(&mut whole_impacts, "/dev/sda".into(), 4 << 30, false);
    assert!(matches!(
        whole_impacts.as_slice(),
        [PlanImpact::ZeroFillsDevice { device, bytes }] if device == "/dev/sda" && *bytes == (4 << 30)
    ));

    // 5. Pairing `--keep-existing-data` + `--allow-parity-invalidation` succeeds.
    let adopt_confirmed_opts = AddOptions {
        data_init: DataInitMode::Adopt,
        allow_parity_invalidation: true,
        host_config_dir: Some(pools_dir.clone()),
        run_dir: Some(run_dir.clone()),
        ..Default::default()
    };
    let adopt_confirmed_op = AddDisksOp {
        target,
        new_data: std::slice::from_ref(&d_gpt),
        new_parity: &[],
        opts: &adopt_confirmed_opts,
    };
    let rep = adopt_confirmed_op.apply(Some(&adopt_plan)).unwrap();
    assert_eq!(rep.added[0].0, "data-1");
    assert_eq!(rep.parity_resync_kind, AddParityResyncKind::Full);
    assert_eq!(
        Sha256::digest(std::fs::read(&d_gpt).unwrap()).as_slice(),
        &d_gpt_sha_before
    );
}

#[test]
fn add_parity_commits_syncing_with_blank_p2_checks_cover_and_removes_zero_resync() {
    use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
    use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
    use ferraid_datapath::disk::checkpoints::{read_checkpoints, write_checkpoints};
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use std::os::unix::fs::FileExt;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    let d1_too_big = dir.path().join("d1_big.img");
    make_disk(&d0, 12 << 20);
    make_disk(&p0, 20 << 20);
    // p1 is 12 MiB (enough for d0, NOT enough for 18 MiB d1_too_big!).
    make_disk(&p1, 12 << 20);
    make_disk(&d1_too_big, 18 << 20);
    // Fill p1 completely with non-zero bytes so `--force` proves Partition 2 is
    // explicitly zeroed rather than inheriting stale garbage bytes.
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p1)
            .unwrap();
        let junk = vec![0xCCu8; 1 << 20];
        for mb in 0..12u64 {
            f.write_all_at(&junk, mb << 20).unwrap();
        }
        f.sync_data().unwrap();
    }

    let created = format_pool_with_options(
        "syncadd",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_only_intent: true,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let scan = ScanConfig::only_dir(dir.path());
    let rep_q = add_disks_with_options(
        "syncadd",
        &scan,
        &[],
        std::slice::from_ref(&p1),
        &AddOptions {
            force: true,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_q.parity_resync_kind, AddParityResyncKind::NewParityOnly);
    assert_eq!(rep_q.parity_marked, 0);
    assert_eq!(rep_q.new_parity_initialized, 1);

    // 1. Committed config has parity-1 in `MemberState::Syncing`, NOT in ConfigMirror,
    //    and its GPT Partition 2 first 8 KiB are strictly all-zero (`Blank`).
    let lp = open_pool_in("syncadd", &scan, Some(&pools_dir)).unwrap();
    let p1_m = lp
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-1")
        .expect("parity-1 committed");
    assert_eq!(p1_m.state, MemberState::Syncing);
    assert!(p1_m.meta_part_uuid.is_some());
    // ConfigMirror has ONLY Ok replicas: d0 + p0 + host = 3 (NOT p1!).
    assert_eq!(lp.mirror.total_replicas(), 3);
    let p1_pu = p1_m.part_uuid;
    drop(lp);

    let lay = find_member_gpt_layout(&p1).unwrap().unwrap();
    let p2_dev = FileDev::open(&p1, false)
        .unwrap()
        .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
        .unwrap();
    let insp = smol::block_on(inspect_config_device(&p2_dev)).unwrap();
    assert!(matches!(insp.slots[0], SlotInspectStatus::Blank));
    assert!(matches!(insp.slots[1], SlotInspectStatus::Blank));
    let mut hdr_a = [0xFFu8; ferraid_core::format::sealed::PAGE_SIZE];
    let mut hdr_b = [0xFFu8; ferraid_core::format::sealed::PAGE_SIZE];
    let f = std::fs::File::open(&p1).unwrap();
    f.read_exact_at(&mut hdr_a, lay.meta_start.unwrap())
        .unwrap();
    f.read_exact_at(
        &mut hdr_b,
        lay.meta_start.unwrap() + ferraid_core::format::config_page::CONFIG_SLOT_BYTES,
    )
    .unwrap();
    assert!(
        hdr_a.iter().all(|&b| b == 0) && hdr_b.iter().all(|&b| b == 0),
        "syncing parity GPT Partition 2 must have zeroed A/B header pages"
    );

    // 2. `compute_and_check_add_parity_cover` enforces `usable_bytes >= parity_cover`
    //    against `MemberState::Syncing` parity-1 when adding a larger data disk.
    let err_small = add_disks_with_options(
        "syncadd",
        &scan,
        std::slice::from_ref(&d1_too_big),
        &[],
        &AddOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .err()
    .expect("adding data disk larger than Syncing parity-1 must fail");
    assert!(
        format!("{err_small:#}").contains("parity-1")
            && format!("{err_small:#}").contains("too small"),
        "unexpected cover error: {err_small:#}"
    );

    // 3. `disk remove` of `Syncing` parity-1 succeeds with zero resync, removes ONLY
    //    parity-1's checkpoint entry (preserving sibling), and removes its host intent.
    let pool_id = created.array_guid.to_hex();
    let pool_guid = PoolGuid::try_new(created.array_guid).unwrap();
    let cp_path = checkpoints_path(&pools_dir, &pool_id);
    let sibling_pu = PayloadPartUuid::from_bytes([0x99; 16]).unwrap();
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints {
            array_guid: pool_guid,
            entries: vec![
                TaskCheckpoint {
                    task_kind: TaskKind::SyncParity,
                    clean_pause: true,
                    phase: 0,
                    old_part_uuid: p1_pu,
                    new_part_uuid: p1_pu,
                    new_meta_part_uuid: None,
                    new_intent_part_uuid: None,
                    cursor_bytes: 64 << 10,
                    parity_epoch: 0,
                },
                TaskCheckpoint {
                    task_kind: TaskKind::SyncParity,
                    clean_pause: false,
                    phase: 0,
                    old_part_uuid: sibling_pu,
                    new_part_uuid: sibling_pu,
                    new_meta_part_uuid: None,
                    new_intent_part_uuid: None,
                    cursor_bytes: 32 << 10,
                    parity_epoch: 0,
                },
            ],
            last_sweep: None,
        },
    )
    .unwrap();
    let p1_intent = pool_intent_path(&pools_dir, &pool_id, &p1_pu.to_hex());
    assert!(p1_intent.exists());

    let rem = remove_disk_with_options(
        "syncadd",
        &scan,
        "parity-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !rem.parity_resync,
        "removing Syncing parity requires zero resync"
    );
    assert_eq!(rem.removed.state, MemberState::Syncing);
    assert!(
        !p1_intent.exists(),
        "host intent file for removed Syncing parity must be removed"
    );
    let remaining_cp = read_checkpoints(&cp_path)
        .unwrap()
        .expect("sibling entry must keep checkpoints.state alive");
    assert_eq!(remaining_cp.entries.len(), 1);
    assert_eq!(remaining_cp.entries[0].old_part_uuid, sibling_pu);
}

#[test]
fn shrink_then_grow_clearing_cleans_stale_nonzero_parity_tail() {
    use ferraid_core::array::OpKind;
    use ferraid_core::blockdev::{AlignedBuf, MaybeFilled, UnfilledBuf};
    use ferraid_datapath::coordinator::{
        CoordHandle, CoordMsg, QueueBridge, StartOptions, VdevOp, spawn_with_options,
    };
    use ferraid_proto::status::{JobOutcome, JobTerminalState};
    use std::os::unix::fs::FileExt;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let io_roundtrip =
        |handle: &CoordHandle, vdev: usize, op: VdevOp| -> (i32, Option<MaybeFilled>) {
            let bridge = QueueBridge::new().unwrap();
            handle.send(CoordMsg::Io {
                vdev,
                tag: 0,
                op,
                reply: Arc::clone(&bridge),
            });
            let mut counter = 0u64;
            let fd = bridge.eventfd_raw();
            loop {
                let rc =
                    unsafe { libc::read(fd, &mut counter as *mut u64 as *mut libc::c_void, 8) };
                if rc == 8 {
                    break;
                }
                assert_eq!(
                    std::io::Error::last_os_error().kind(),
                    std::io::ErrorKind::Interrupted
                );
            }
            let mut replies = bridge.drain();
            assert_eq!(replies.len(), 1);
            let r = replies.pop().unwrap();
            (r.result, r.data)
        };

    let write_bytes = |handle: &CoordHandle, vdev: usize, off: u64, bytes: &[u8]| {
        let mut buf = AlignedBuf::new(bytes.len());
        buf.as_mut_slice().copy_from_slice(bytes);
        let (rc, _) = io_roundtrip(handle, vdev, VdevOp::Write { off, data: buf });
        assert_eq!(rc, bytes.len() as i32);
    };
    let read_bytes = |handle: &CoordHandle, vdev: usize, off: u64, len: usize| -> Vec<u8> {
        let buf = UnfilledBuf::new(len);
        let (rc, data) = io_roundtrip(handle, vdev, VdevOp::Read { off, buf });
        assert_eq!(rc, len as i32);
        data.unwrap().as_filled().unwrap().as_slice().to_vec()
    };
    let flush_vdev = |handle: &CoordHandle, vdev: usize| {
        let (rc, _) = io_roundtrip(handle, vdev, VdevOp::Flush);
        assert_eq!(rc, 0);
    };

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let pool_name = "stgclr";

    // Start with small d0 (16 MiB), large d1_old (22 MiB), and large p0 (22 MiB).
    let d0 = dir.path().join("d0.img");
    let d1_old = dir.path().join("d1_old.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, 16 << 20);
    make_disk(&d1_old, 22 << 20);
    make_disk(&p0, 22 << 20);

    create_pool_in(
        pool_name,
        &[d0.clone(), d1_old.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    let scan = ScanConfig::only_dir(dir.path());
    let lp0 = open_pool_in(pool_name, &scan, Some(&pools_dir)).unwrap();
    let d0_usable = lp0
        .meta
        .members
        .iter()
        .find(|m| m.label() == "data-0")
        .unwrap()
        .usable_bytes;
    let small_cover = ferraid_core::layout::align_up(d0_usable, u64::from(lp0.meta.io_align));
    let large_cover = lp0.meta.parity_cover();
    assert!(large_cover > small_cover);
    drop(lp0);

    let mut start_opts = StartOptions::for_pool(pool_name);
    start_opts.host_config_dir = Some(pools_dir.clone());
    start_opts.scan = scan.clone();

    // 1. Boot, write non-zero bytes into d0 AND into d1_old's upper tail
    //    [small_cover..large_cover) so parity disk p0 holds real non-zero
    //    bytes in its upper tail, then stop cleanly.
    let d0_payload = vec![0x3Cu8; 64 << 10];
    let old_tail_payload = vec![0xA5u8; 256 << 10];
    let tail_off = small_cover;
    assert!(tail_off + (old_tail_payload.len() as u64) <= large_cover);
    {
        let boot = spawn_with_options(start_opts.clone()).unwrap();
        boot.waiter.wait().unwrap();
        write_bytes(&boot.handle, 0, 0, &d0_payload);
        write_bytes(&boot.handle, 1, tail_off, &old_tail_payload);
        flush_vdev(&boot.handle, 0);
        flush_vdev(&boot.handle, 1);
        // Fail data-1 online so offline `disk remove data-1` can shrink the pool.
        boot.handle.fail("data-1".into()).unwrap();
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    // Verify parity-0's GPT Partition 1 upper tail on disk is non-zero!
    let p0_layout = find_member_gpt_layout(&p0).unwrap().unwrap();
    let read_p0_tail = || -> Vec<u8> {
        let mut buf = vec![0u8; old_tail_payload.len()];
        std::fs::File::open(&p0)
            .unwrap()
            .read_exact_at(&mut buf, p0_layout.payload_start + tail_off)
            .unwrap();
        buf
    };
    assert!(
        read_p0_tail().iter().any(|&b| b != 0),
        "parity-0 upper tail must hold non-zero bytes from removed d1_old"
    );

    // 2. Offline `disk remove data-1` (shrinks `parity_cover` to `small_cover`),
    //    boot to resync prefix [0..small_cover), and stop cleanly.
    let rem = remove_disk_with_options(
        pool_name,
        &scan,
        "data-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rem.removed.label(), "data-1");
    let lp_shrunk = open_pool_in(pool_name, &scan, Some(&pools_dir)).unwrap();
    assert_eq!(lp_shrunk.meta.parity_cover(), small_cover);
    drop(lp_shrunk);
    {
        let boot = spawn_with_options(start_opts.clone()).unwrap();
        boot.waiter.wait().unwrap();
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }
    // Confirm stale non-zero bytes STILL sit in p0's upper tail after shrink!
    assert!(
        read_p0_tail().iter().any(|&b| b != 0),
        "stale non-zero parity bytes must remain in p0 upper tail after shrink"
    );

    // 3. Offline `disk add` a new larger disk `d1_new` (22 MiB) using default online `Clear`.
    let d1_new = dir.path().join("d1_new.img");
    make_disk(&d1_new, 22 << 20);
    // Poison d1_new payload past GPT headers with non-zero bytes to prove online Clear zeroes it.
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(&d1_new)
        .unwrap();
    f.write_all_at(&vec![0x5Au8; 256 << 10], 2 << 20).unwrap();
    f.sync_data().unwrap();
    let add_rep = add_data_disks_with_options(
        pool_name,
        &scan,
        std::slice::from_ref(&d1_new),
        &AddOptions {
            clear_mode: DataClearMode::Clear,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep.added[0].0, "data-1");
    assert_eq!(add_rep.clearing_disks, 1);
    assert_eq!(add_rep.parity_resync_kind, AddParityResyncKind::None);

    // 4. Boot, wait for `Clear` to finish, write fresh guest bytes into
    //    `data-1`'s grown tail, run full `verify` (0 mismatches), fail `data-1`,
    //    and confirm degraded read reconstructs the grown tail!
    let boot = spawn_with_options(start_opts).unwrap();
    boot.waiter.wait().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for grown disk to become Healthy"
        );
        let st = boot.handle.status().unwrap();
        let all_ok = st.members.len() == 3
            && st.members.iter().all(|m| {
                m.state == MemberState::Ok && m.health == ferraid_core::array::DiskHealth::Healthy
            });
        if all_ok && st.op(OpKind::Clear).is_none() && st.op(OpKind::Resync).is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let new_tail_payload: Vec<u8> = (0..(256 << 10))
        .map(|i| ((i * 13 + 7) & 0xFF) as u8)
        .collect();
    write_bytes(&boot.handle, 1, tail_off, &new_tail_payload);
    flush_vdev(&boot.handle, 1);

    let vh = boot.handle.scrub_or_verify(true).unwrap();
    let v_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(Instant::now() < v_deadline, "verify timed out");
        let st = boot.handle.status().unwrap();
        if let Some(done) = st
            .recent_jobs
            .iter()
            .find(|j| j.boot_id == vh.boot_id && j.job_id == vh.job_id)
        {
            assert_eq!(done.terminal, JobTerminalState::Succeeded);
            match &done.outcome {
                JobOutcome::Verify { report } => {
                    assert_eq!(
                        report.mismatched_bytes, 0,
                        "verify must report 0 mismatches after shrink-then-grow"
                    );
                }
                other => panic!("expected Verify outcome, got {other:?}"),
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Fail `data-1` and verify degraded reconstruction of prefix AND grown tail!
    boot.handle.fail("data-1".into()).unwrap();
    assert_eq!(read_bytes(&boot.handle, 0, 0, d0_payload.len()), d0_payload);
    assert_eq!(
        read_bytes(&boot.handle, 1, 0, 64 << 10),
        vec![0u8; 64 << 10],
        "degraded read of grown disk prefix must be all-zero"
    );
    assert_eq!(
        read_bytes(&boot.handle, 1, tail_off, new_tail_payload.len()),
        new_tail_payload,
        "degraded read of grown disk upper tail must match written bytes bit-for-bit"
    );

    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

#[test]
fn offline_add_and_remove_bump_syncing_parity_epoch_and_fence_stale_checkpoints() {
    use ferraid_core::array::OpKind;
    use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
    use ferraid_datapath::coordinator::{StartOptions, spawn_with_options};
    use ferraid_datapath::disk::checkpoints::write_checkpoints;
    use ferraid_proto::status::{JobOutcome, JobTerminalState};
    use std::os::unix::fs::FileExt;
    use std::time::{Duration, Instant};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let pool_name = "syncepoch";

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    let d_clear = dir.path().join("d_clear.img");
    let d_adopt = dir.path().join("d_adopt.img");
    for p in [&d0, &d1, &d_clear] {
        make_disk(p, 12 << 20);
    }
    for p in [&p0, &p1] {
        make_disk(p, 24 << 20);
    }
    make_gpt_disk(&d_adopt, 12 << 20, "adopt-sync");
    stamp_xfs_magic(&d_adopt, 1 << 20, &[0x44; 16]);

    let created = create_pool_in(
        pool_name,
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    let pool_guid = PoolGuid::try_from(created.array_guid).unwrap();
    let pool_id = created.array_guid.to_hex();

    // Add parity-1 offline so it starts in MemberState::Syncing at parity_epoch == 0.
    let base_attached = AttachedSet::new(&[&d0, &d1, &p0]);
    let rep_p1 = add_disks_with_options(
        pool_name,
        &base_attached.scan(),
        &[],
        std::slice::from_ref(&p1),
        &AddOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_p1.added[0].0, "parity-1");

    let scan_with_p1 = AttachedSet::new(&[&d0, &d1, &p0, &p1]);
    let p1_pu = {
        let lp = open_pool_in(pool_name, &scan_with_p1.scan(), Some(&pools_dir)).unwrap();
        let p0_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap();
        let p1_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-1")
            .unwrap();
        assert_eq!(p0_m.state, MemberState::Ok);
        assert_eq!(p0_m.parity_epoch(), 0);
        assert_eq!(p1_m.state, MemberState::Syncing);
        assert_eq!(p1_m.parity_epoch(), 0);
        p1_m.part_uuid
    };

    // Online clearing add + clearing remove must NOT bump parity-1's epoch.
    add_data_disks_with_options(
        pool_name,
        &scan_with_p1.scan(),
        std::slice::from_ref(&d_clear),
        &AddOptions {
            clear_mode: DataClearMode::Clear,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let scan_with_clear = AttachedSet::new(&[&d0, &d1, &p0, &p1, &d_clear]);
    {
        let lp = open_pool_in(pool_name, &scan_with_clear.scan(), Some(&pools_dir)).unwrap();
        let p1_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-1")
            .unwrap();
        assert_eq!(
            p1_m.parity_epoch(),
            0,
            "zero-invalidation Clear add must not bump Syncing parity_epoch"
        );
    }
    remove_disk_with_options(
        pool_name,
        &scan_with_clear.scan(),
        "data-2",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Offline full-resync `disk add --data --keep-existing-data --allow-parity-invalidation`
    //    MUST bump Syncing parity-1's parity_epoch (0 -> 1) while leaving Ok parity-0 at 0.
    let add_adopt = add_data_disks_with_options(
        pool_name,
        &scan_with_p1.scan(),
        std::slice::from_ref(&d_adopt),
        &AddOptions {
            data_init: DataInitMode::Adopt,
            allow_parity_invalidation: true,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_adopt.parity_resync_kind, AddParityResyncKind::Full);

    let scan_after_adopt = AttachedSet::new(&[&d0, &d1, &d_adopt, &p0, &p1]);
    {
        let mut lp = open_pool_in(pool_name, &scan_after_adopt.scan(), Some(&pools_dir)).unwrap();
        let p0_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap();
        let p1_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-1")
            .unwrap();
        assert_eq!(p0_m.parity_epoch(), 0, "Ok parity-0 epoch must remain 0");
        assert_eq!(
            p1_m.parity_epoch(),
            1,
            "Full-resync offline add must bump Syncing parity-1 epoch 0 -> 1"
        );

        // Mark data-1 Failed in preparation for offline data removal.
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "fail data-1", |m| {
            for mm in &mut m.members {
                if mm.label() == "data-1" {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .unwrap();
    }

    // Seed a clean-paused SyncParity checkpoint at stale epoch 1 with cursor = 2 * REGION,
    // and poison p1's on-disk payload below that cursor with 0xDD garbage bytes.
    let cp_path = checkpoints_path(&pools_dir, &pool_id);
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(
            pool_guid,
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: true,
                phase: 0,
                old_part_uuid: p1_pu,
                new_part_uuid: p1_pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 2 * REGION,
                parity_epoch: 1,
            },
        ),
    )
    .unwrap();
    let p1_layout = find_member_gpt_layout(&p1).unwrap().unwrap();
    {
        let f = std::fs::OpenOptions::new().write(true).open(&p1).unwrap();
        f.write_all_at(
            &vec![0xDDu8; (2 * REGION) as usize],
            p1_layout.payload_start,
        )
        .unwrap();
        f.sync_data().unwrap();
    }

    // 2. Offline `disk remove` of Failed data-1 MUST bump Syncing parity-1's
    //    parity_epoch (1 -> 2), fencing the epoch-1 checkpoint.
    let rem = remove_disk_with_options(
        pool_name,
        &scan_after_adopt.scan(),
        "data-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rem.parity_resync);

    let scan_final = AttachedSet::new(&[&d0, &d_adopt, &p0, &p1]);
    {
        let lp = open_pool_in(pool_name, &scan_final.scan(), Some(&pools_dir)).unwrap();
        let p0_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap();
        let p1_m = lp
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-1")
            .unwrap();
        assert_eq!(p0_m.parity_epoch(), 0, "Ok parity-0 epoch must remain 0");
        assert_eq!(
            p1_m.parity_epoch(),
            2,
            "Offline failed-data remove must bump Syncing parity-1 epoch 1 -> 2"
        );
    }

    // 3. Boot coordinator: the stale epoch-1 checkpoint must be fenced and restarted
    //    from offset 0, overwriting the 0xDD garbage below 2 * REGION so full verify
    //    reports 0 mismatched bytes.
    let mut start_opts = StartOptions::for_pool(pool_name);
    start_opts.host_config_dir = Some(pools_dir);
    start_opts.scan = scan_final.scan();
    let boot = spawn_with_options(start_opts).unwrap();
    boot.waiter.wait().unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for fenced SyncParity to complete"
        );
        let st = boot.handle.status().unwrap();
        let all_ok = st.members.len() == 4
            && st.members.iter().all(|m| {
                m.state == MemberState::Ok && m.health == ferraid_core::array::DiskHealth::Healthy
            });
        if all_ok && st.op(OpKind::SyncParity).is_none() && st.op(OpKind::Resync).is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let vh = boot.handle.scrub_or_verify(true).unwrap();
    let v_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(Instant::now() < v_deadline, "verify timed out");
        let st = boot.handle.status().unwrap();
        if let Some(done) = st
            .recent_jobs
            .iter()
            .find(|j| j.boot_id == vh.boot_id && j.job_id == vh.job_id)
        {
            assert_eq!(done.terminal, JobTerminalState::Succeeded);
            match &done.outcome {
                JobOutcome::Verify { report } => {
                    assert_eq!(
                        report.mismatched_bytes, 0,
                        "fenced SyncParity must recompute [0..2*REGION) and pass verify cleanly"
                    );
                }
                other => panic!("expected Verify outcome, got {other:?}"),
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

#[test]
fn resize_parity_intent_clean_falls_back_to_all_dirty_when_missing_or_corrupt() {
    use std::os::unix::fs::FileExt;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let d0 = dir.path().join("d0.img");
    let d1_big = dir.path().join("d1_big.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, 8 << 20);
    make_disk(&d1_big, 14 << 20);
    make_disk(&p0, 14 << 20);

    let created = format_pool_with_options(
        "corruptresize",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            host_only_intent: true,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let p0_guid = created
        .disks
        .iter()
        .find(|d| d.label == "parity-0")
        .unwrap()
        .guid;
    let p0_ipath = pool_intent_path(&pools_dir, &created.array_guid.to_hex(), &p0_guid.to_hex());
    let small_regions = created.regions_to_sync;

    // 1. Delete parity-0's host intent file before an offline Clearing add that
    //    expands parity_cover -> expand_parity_intent_clean must conservatively
    //    recreate it ALL-DIRTY rather than clean.
    mark_intent_clean(&pools_dir, created.array_guid, p0_guid);
    std::fs::remove_file(&p0_ipath).unwrap();
    assert!(!p0_ipath.exists());

    let scan_initial = AttachedSet::new(&[&d0, &p0]);
    let add_rep = add_data_disks_with_options(
        "corruptresize",
        &scan_initial.scan(),
        std::slice::from_ref(&d1_big),
        &AddOptions {
            clear_mode: DataClearMode::Clear,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep.clearing_disks, 1);

    let scan_grown = AttachedSet::new(&[&d0, &d1_big, &p0]);
    let expanded_regions = {
        let lp = open_pool_in("corruptresize", &scan_grown.scan(), Some(&pools_dir)).unwrap();
        let expanded_cover = lp.meta.parity_cover();
        assert!(expanded_cover > created.parity_cover);
        expanded_cover.div_ceil(REGION)
    };
    {
        let idev = FileDev::open(&p0_ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(
            idev,
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("missing intent file must be recreated");
        assert!(
            !intent.was_clean_shutdown(),
            "missing intent file during expand must fall back conservatively to ALL-DIRTY"
        );
        assert_eq!(intent.dirty_regions().len() as u64, expanded_regions);
    }

    // 2. Corrupt parity-0's host intent file before an offline Clearing remove
    //    that shrinks parity_cover -> shrink_parity_intent_clean must also fall
    //    back conservatively to ALL-DIRTY.
    {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&p0_ipath)
            .unwrap();
        f.write_all_at(&vec![0xEEu8; 16 << 10], 0).unwrap();
        f.sync_data().unwrap();
    }
    let rem_rep = remove_disk_with_options(
        "corruptresize",
        &scan_grown.scan(),
        "data-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rem_rep.removed.state, MemberState::Clearing);
    {
        let idev = FileDev::open(&p0_ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(
            idev,
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("corrupt intent file must be recreated");
        assert!(
            !intent.was_clean_shutdown(),
            "corrupt intent file during shrink must fall back conservatively to ALL-DIRTY"
        );
        assert_eq!(intent.dirty_regions().len() as u64, small_regions);
    }
}

#[test]
fn offline_grow_and_remove_update_dedicated_gpt_intent_partition_and_validate_errors() {
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, IntentPartUuid, MetaPartUuid,
    };
    use ferraid_core::parity::ParityKind;
    use ferraid_datapath::disk::gpt::{
        FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES,
        FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        generate_gpt_uuid, write_gpt_layout,
    };
    let guid_to_gpt_bytes = |guid: Guid| -> [u8; 16] {
        let mut g = guid.0;
        g[0..4].reverse();
        g[4..6].reverse();
        g[6..8].reverse();
        g
    };
    use ferraid_datapath::disk::host_config::create_or_ensure_config_img;
    use ferraid_datapath::disk::host_config::host_config_path_for_pool;

    const LBS: u64 = 512;
    const DATA_LEN: u64 = 10 << 20;
    const PARITY_LEN: u64 = 16 << 20;
    const DATA_P1_OFF: u64 = 1 << 20;
    const DATA_P1_LEN: u64 = 7 << 20;
    const DATA_P2_OFF: u64 = 8 << 20;
    const META_LEN: u64 = 1 << 20;
    const PARITY_P1_OFF: u64 = 1 << 20;
    const PARITY_P1_LEN: u64 = 12 << 20;
    const PARITY_P2_OFF: u64 = 13 << 20;
    const PARITY_P3_OFF: u64 = 14 << 20;
    const PARITY_P3_LEN: u64 = 1 << 20;

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let pool_name = "dedint";

    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let d2_resync = dir.path().join("d2_resync.img");
    let d3_clear = dir.path().join("d3_clear.img");
    make_disk(&d0, DATA_LEN);
    make_disk(&d1, DATA_LEN);
    make_disk(&p0, PARITY_LEN);
    make_disk(&d2_resync, 20 << 20);
    make_disk(&d3_clear, 22 << 20);

    let array_guid = Guid([0x51; 16]);
    let pool_guid = PoolGuid::try_from(array_guid).unwrap();
    let pool_id = array_guid.to_hex();
    let d0_pu = PayloadPartUuid::try_from(Guid([0x61; 16])).unwrap();
    let d0_mu = MetaPartUuid::try_from(Guid([0x62; 16])).unwrap();
    let d1_pu = PayloadPartUuid::try_from(Guid([0x63; 16])).unwrap();
    let d1_mu = MetaPartUuid::try_from(Guid([0x64; 16])).unwrap();
    let p0_pu = PayloadPartUuid::try_from(Guid([0x65; 16])).unwrap();
    let p0_mu = MetaPartUuid::try_from(Guid([0x66; 16])).unwrap();
    let p0_iu = IntentPartUuid::try_from(Guid([0x67; 16])).unwrap();

    for (path, pu, mu) in [(&d0, d0_pu, d0_mu), (&d1, d1_pu, d1_mu)] {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        write_gpt_layout(
            &f,
            DATA_LEN,
            LBS,
            generate_gpt_uuid().unwrap(),
            &[
                GptPartition {
                    part_num: 1,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(pu.as_guid()),
                    first_lba: DATA_P1_OFF / LBS,
                    last_lba: (DATA_P1_OFF + DATA_P1_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-data".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(mu.as_guid()),
                    first_lba: DATA_P2_OFF / LBS,
                    last_lba: (DATA_P2_OFF + META_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-meta".into(),
                },
            ],
        )
        .unwrap();
    }
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p0)
            .unwrap();
        write_gpt_layout(
            &f,
            PARITY_LEN,
            LBS,
            generate_gpt_uuid().unwrap(),
            &[
                GptPartition {
                    part_num: 1,
                    type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(p0_pu.as_guid()),
                    first_lba: PARITY_P1_OFF / LBS,
                    last_lba: (PARITY_P1_OFF + PARITY_P1_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-parity".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(p0_mu.as_guid()),
                    first_lba: PARITY_P2_OFF / LBS,
                    last_lba: (PARITY_P2_OFF + META_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-meta".into(),
                },
                GptPartition {
                    part_num: 3,
                    type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(p0_iu.as_guid()),
                    first_lba: PARITY_P3_OFF / LBS,
                    last_lba: (PARITY_P3_OFF + PARITY_P3_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-intent".into(),
                },
            ],
        )
        .unwrap();
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid,
        array_name: PoolName::new(pool_name).unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                DATA_P1_LEN,
                Some(d0_mu),
            ),
            MemberMeta::new_data(
                d1_pu,
                DataSlot::new(1).unwrap(),
                MemberState::Ok,
                DATA_P1_LEN,
                Some(d1_mu),
            ),
            MemberMeta::new_parity(
                p0_pu,
                ParityKind::P,
                MemberState::Ok,
                PARITY_P1_LEN,
                0,
                Some(p0_mu),
                Some(p0_iu),
            ),
        ],
    };

    let host_cfg = host_config_path_for_pool(Some(&pools_dir), array_guid);
    create_or_ensure_config_img(&host_cfg).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(DATA_P2_OFF, META_LEN)
                    .unwrap(),
                ReplicaId::Disk(d0_mu),
            ),
            (
                FileDev::open(&d1, true)
                    .unwrap()
                    .slice(DATA_P2_OFF, META_LEN)
                    .unwrap(),
                ReplicaId::Disk(d1_mu),
            ),
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(PARITY_P2_OFF, META_LEN)
                    .unwrap(),
                ReplicaId::Disk(p0_mu),
            ),
            (FileDev::open(&host_cfg, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    let open_p3 = |rw: bool| {
        FileDev::open(&p0, rw)
            .unwrap()
            .slice(PARITY_P3_OFF, PARITY_P3_LEN)
            .unwrap()
    };
    let clean_p3 = || {
        let log = smol::block_on(open_parity_intent(
            open_p3(true),
            *array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid P3 intent log");
        let all = log.dirty_regions();
        if !all.is_empty() {
            smol::block_on(log.clear_dirty(&all)).unwrap();
        }
        smol::block_on(log.set_clean_shutdown()).unwrap();
    };
    let iparams = intent_params_with_epoch(
        *array_guid.as_bytes(),
        *p0_pu.as_bytes(),
        REGION,
        DATA_P1_LEN,
        0,
    );
    smol::block_on(format_parity_intent(open_p3(true), &iparams)).unwrap();
    clean_p3();

    let host_intent_file = pool_intent_path(&pools_dir, &pool_id, &p0_pu.to_hex());
    assert!(!host_intent_file.exists());

    // 1. Fresh Resync add of `d2_resync` (12 MiB -> P1 = 9 MiB) exercises:
    //    - `resolve_parity_intent_dev` happy path on P3 during `mark_all_parity_dirty`
    //    - `sync_and_commit_offline_update` pushing `extra` disk P2 replica (`d2_resync`)!
    let scan0 = AttachedSet::new(&[&d0, &d1, &p0]);
    let add_resync = add_data_disks_with_options(
        pool_name,
        &scan0.scan(),
        std::slice::from_ref(&d2_resync),
        &AddOptions {
            data_init: DataInitMode::Fresh,
            clear_mode: DataClearMode::Resync,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_resync.seqno, 2);
    assert_eq!(add_resync.parity_marked, 1);
    assert!(
        !host_intent_file.exists(),
        "dedicated P3 intent pool must not create host intent file"
    );
    // Verify `d2_resync`'s Partition 2 received seqno 2 directly via `extra` mirror push.
    let d2_doc = smol::block_on(read_best(
        &open_p2_slice(&d2_resync, false),
        Some(&pool_guid),
    ))
    .unwrap()
    .expect("newly added resync disk must carry committed P2 config");
    assert_eq!(d2_doc.seqno, 2);
    // Verify P3 intent partition was updated ALL-DIRTY for the grown 9 MiB parity_cover.
    {
        let log = smol::block_on(open_parity_intent(
            open_p3(false),
            *array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid P3 intent log after resync grow");
        assert!(!log.was_clean_shutdown());
        assert_eq!(log.dirty_regions().len() as u64, (9 << 20) / REGION);
    }

    // 2. Cleanly expand and shrink P3 via Clearing add + remove of larger `d3_clear` (14 MiB).
    clean_p3();
    let scan1 = AttachedSet::new(&[&d0, &d1, &d2_resync, &p0]);
    add_data_disks_with_options(
        pool_name,
        &scan1.scan(),
        std::slice::from_ref(&d3_clear),
        &AddOptions {
            clear_mode: DataClearMode::Clear,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    {
        let log = smol::block_on(open_parity_intent(
            open_p3(false),
            *array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid P3 intent log after clean expand");
        assert!(log.dirty_regions().is_empty());
        assert_eq!(log.params().region_count(), (11 << 20) / REGION);
    }
    let scan2 = AttachedSet::new(&[&d0, &d1, &d2_resync, &d3_clear, &p0]);
    remove_disk_with_options(
        pool_name,
        &scan2.scan(),
        "data-3",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    {
        let log = smol::block_on(open_parity_intent(
            open_p3(false),
            *array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid P3 intent log after clean shrink");
        assert!(log.dirty_regions().is_empty());
        assert_eq!(log.params().region_count(), (9 << 20) / REGION);
    }

    // 3. Offline `disk remove` of Failed data-1 marks dedicated P3 ALL-DIRTY.
    {
        let mut lp = open_pool_in(pool_name, &scan1.scan(), Some(&pools_dir)).unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "fail data-1", |m| {
            for mm in &mut m.members {
                if mm.label() == "data-1" {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .unwrap();
    }
    let rem = remove_disk_with_options(
        pool_name,
        &scan1.scan(),
        "data-1",
        &RemoveOptions {
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rem.parity_resync);
    assert!(!host_intent_file.exists());
    {
        let log = smol::block_on(open_parity_intent(
            open_p3(false),
            *array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid P3 intent log after remove");
        assert!(!log.was_clean_shutdown());
        assert_eq!(log.dirty_regions().len() as u64, (9 << 20) / REGION);
    }

    // 4. Directly exercise all three `resolve_parity_intent_dev` error paths:
    //    too-small partition, missing `intent_part`, and missing parity disk.
    let scan_after_rm = AttachedSet::new(&[&d0, &d2_resync, &p0]);
    let mut lp = open_pool_in(pool_name, &scan_after_rm.scan(), Some(&pools_dir)).unwrap();
    let p0_meta = lp
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap()
        .clone();
    let err_small = resolve_parity_intent_dev(&lp, &p0_meta, &pools_dir, &pool_id, 2 << 20)
        .err()
        .expect("oversized min_bytes must fail");
    assert!(
        format!("{err_small:#}").contains("is too small"),
        "got: {err_small:#}"
    );
    lp.disks
        .get_mut(&p0_pu.as_guid())
        .expect("p0 disk present")
        .intent_part = None;
    let err_no_part = resolve_parity_intent_dev(&lp, &p0_meta, &pools_dir, &pool_id, 4096)
        .err()
        .expect("missing intent_part must fail");
    assert!(
        format!("{err_no_part:#}").contains("dedicated intent partition not found"),
        "got: {err_no_part:#}"
    );
    lp.disks.remove(&p0_pu.as_guid());
    let err_missing_dev = resolve_parity_intent_dev(&lp, &p0_meta, &pools_dir, &pool_id, 4096)
        .err()
        .expect("missing parity disk entry must fail");
    assert!(
        format!("{err_missing_dev:#}")
            .contains("dedicated intent partition device must be present"),
        "got: {err_missing_dev:#}"
    );
}

#[test]
fn remove_refuses_last_non_clearing_data_member_when_clearing_member_exists() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let [d0, d1, p0]: [PathBuf; 3] =
        make_disks(dir.path(), &["d0.img", "d1.img", "p0.img"], 18 << 20)
            .try_into()
            .unwrap();
    create_pool_in(
        "lastnonclear",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );

    let scan_init = AttachedSet::new(&[&d0, &p0]);
    let add = add_data_disks_with_options(
        "lastnonclear",
        &scan_init.scan(),
        std::slice::from_ref(&d1),
        &AddOptions {
            clear_mode: DataClearMode::Clear,
            host_config_dir: Some(pools_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add.clearing_disks, 1);

    let scan_all = AttachedSet::new(&[&d0, &d1, &p0]);
    {
        let mut lp = open_pool_in("lastnonclear", &scan_all.scan(), Some(&pools_dir)).unwrap();
        sync_and_commit_offline_update(&mut lp, None, Vec::new(), "fail data-0", |m| {
            for mm in &mut m.members {
                if mm.label() == "data-0" {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .unwrap();
    }

    let rm_opts = RemoveOptions {
        host_config_dir: Some(pools_dir.clone()),
        intent_log_dir: None,
        run_dir: Some(run_dir.clone()),
    };
    let op = RemoveDiskOp {
        target: LocalPoolTarget {
            pool: "lastnonclear",
            scan: &scan_all.scan(),
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        spec: "data-0",
        wipe: false,
        opts: &rm_opts,
    };
    for res in [op.preview().map(|_| ()), op.apply(None).map(|_| ())] {
        let err = res.expect_err("removing last non-clearing data member must fail");
        assert!(
            format!("{err:#}").contains("cannot remove the last non-clearing data member"),
            "got: {err:#}"
        );
    }
}

#[test]
fn rebind_rejects_empty_maps_unknown_spec_duplicate_member_and_p2_config_member() {
    use crate::admin::op::{LocalPoolTarget, OfflineOp};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    let disk_len = 16u64 << 20;

    let d0 = dir.path().join("ondisk_d0.img");
    let p0 = dir.path().join("ondisk_p0.img");
    let target_a = dir.path().join("target_a.img");
    let target_b = dir.path().join("target_b.img");
    make_disk(&d0, disk_len);
    make_disk(&p0, disk_len);
    make_gpt_disk(&target_a, disk_len, "ta");
    make_gpt_disk(&target_b, disk_len, "tb");

    create_pool_in(
        "ondiskrb",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &pools_dir,
    );
    let scan_ondisk = AttachedSet::new(&[&d0, &p0]);

    // 1. Empty --map list rejected by both preview() and apply().
    let empty_op = RebindDiskOp {
        target: LocalPoolTarget {
            pool: "ondiskrb",
            scan: &scan_ondisk.scan(),
            host_config_dir: Some(&pools_dir),
            run_dir: Some(&run_dir),
        },
        maps: &[],
        force: false,
    };
    for res in [
        empty_op.preview().map(|_| ()),
        empty_op.apply(None).map(|_| ()),
    ] {
        let err = res.expect_err("empty --map list must fail");
        assert!(
            format!("{err:#}").contains("at least one --map LABEL=PATH is required"),
            "got: {err:#}"
        );
    }

    // 2. Unknown member spec rejected.
    let err_unknown = rebind_disks(
        "ondiskrb",
        &scan_ondisk.scan(),
        &[("data-99".into(), target_a.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap_err();
    assert!(
        format!("{err_unknown:#}").contains("data-99"),
        "expected unknown member spec error, got: {err_unknown:#}"
    );

    // 3. Rebind refused on Partition 2 config-bearing member (`has_config() == true`).
    let err_p2 = rebind_disks(
        "ondiskrb",
        &scan_ondisk.scan(),
        &[("data-0".into(), target_a.clone())],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap_err();
    assert!(
        format!("{err_p2:#}").contains("carries Partition 2 config metadata"),
        "expected P2 config refusal, got: {err_p2:#}"
    );

    // 4. Duplicate member spec in --map list rejected on a Host-placement pool.
    let hd0 = dir.path().join("host_d0.img");
    let hp0 = dir.path().join("host_p0.img");
    make_gpt_disk(&hd0, disk_len, "hd0");
    make_disk(&hp0, disk_len);
    create_pool_in(
        "hostdup",
        std::slice::from_ref(&hd0),
        std::slice::from_ref(&hp0),
        ConfigPlacement::Host,
        DataInitMode::Adopt,
        &pools_dir,
    );
    let scan_host = AttachedSet::new(&[&hd0, &hp0]);
    let err_dup = rebind_disks(
        "hostdup",
        &scan_host.scan(),
        &[("data-0".into(), target_a), ("data-0".into(), target_b)],
        Some(&pools_dir),
        false,
        Some(&run_dir),
    )
    .unwrap_err();
    assert!(
        format!("{err_dup:#}").contains("duplicate member 'data-0'"),
        "expected duplicate member refusal, got: {err_dup:#}"
    );
}

#[test]
fn import_pool_rejects_post_probe_gpt_slice_drift_and_unpreviewed_phase_drift() {
    use super::import::IMPORT_AFTER_PHASE1_HOOK;
    use crate::admin::op::OfflineOp;
    use ferraid_datapath::disk::gpt::{
        LINUX_FILESYSTEM_TYPE_GUID_BYTES, read_gpt_any_lbs, write_gpt_layout,
    };
    use std::fs::OpenOptions;

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let orig_host = dir.path().join("orig_host");
    std::fs::create_dir_all(&run_dir).unwrap();

    // ---- Case 1: Post-probe GPT Partition 2 type drift -> AssembleError::DeviceDrift ----
    let [d0, p0]: [PathBuf; 2] =
        make_disks(dir.path(), &["drift_d0.img", "drift_p0.img"], DISK_LEN)
            .try_into()
            .unwrap();
    let created1 = create_pool_in(
        "gptdrift",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &orig_host,
    );
    let scan1 = AttachedSet::new(&[&d0, &p0]);

    // Plant a forensic LocalCorrupt host config.img that must stay untouched on drift.
    let corrupt_host1 = dir.path().join("corrupt_host_1");
    let corrupt_cfg1 = host_config_path(&corrupt_host1.join(created1.array_guid.to_hex()));
    std::fs::create_dir_all(corrupt_cfg1.parent().unwrap()).unwrap();
    let forensic_bytes1 = b"FORENSIC_SLICE_DRIFT_GUARD";
    std::fs::write(&corrupt_cfg1, forensic_bytes1).unwrap();

    let d0_hook = d0.clone();
    IMPORT_AFTER_PHASE1_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&d0_hook)
                .unwrap();
            let mut gpt = read_gpt_any_lbs(&f, DISK_LEN, 512, false).unwrap().unwrap();
            gpt.partitions[1].type_guid = LINUX_FILESYSTEM_TYPE_GUID_BYTES;
            write_gpt_layout(&f, DISK_LEN, gpt.logical_bs, gpt.disk_guid, &gpt.partitions).unwrap();
            f.sync_all().unwrap();
        }));
    });

    let err_slice = ImportPoolOp {
        pool: "gptdrift",
        scan: &scan1.scan(),
        allow_missing_disks: false,
        assume_clean: false,
        rename: None,
        force: true,
        host_config_dir: Some(&corrupt_host1),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect_err("post-probe GPT metadata slice drift must fail import");
    assert!(
        matches!(
            err_slice.downcast_ref::<AssembleError>(),
            Some(AssembleError::DeviceDrift { .. })
        ),
        "expected AssembleError::DeviceDrift, got: {err_slice:#}"
    );
    assert_eq!(
        std::fs::read(&corrupt_cfg1).unwrap(),
        forensic_bytes1,
        "LocalCorrupt host config.img must remain untouched when slice drift aborts import"
    );

    // ---- Case 2: Unpreviewed (`expected = None`) Phase-1-to-Phase-2 seqno drift -> ConfigDrift ----
    let [d1, p1]: [PathBuf; 2] =
        make_disks(dir.path(), &["phase_d1.img", "phase_p1.img"], DISK_LEN)
            .try_into()
            .unwrap();
    let created2 = create_pool_in(
        "phasedrift",
        std::slice::from_ref(&d1),
        std::slice::from_ref(&p1),
        ConfigPlacement::OnDisk,
        DataInitMode::Fresh,
        &orig_host,
    );
    let scan2 = AttachedSet::new(&[&d1, &p1]);

    let corrupt_host2 = dir.path().join("corrupt_host_2");
    let corrupt_cfg2 = host_config_path(&corrupt_host2.join(created2.array_guid.to_hex()));
    std::fs::create_dir_all(corrupt_cfg2.parent().unwrap()).unwrap();
    let forensic_bytes2 = b"FORENSIC_PHASE_DRIFT_GUARD";
    std::fs::write(&corrupt_cfg2, forensic_bytes2).unwrap();

    let d1_hook = d1.clone();
    let p1_hook = p1.clone();
    let pg2 = PoolGuid::try_from(created2.array_guid).unwrap();
    IMPORT_AFTER_PHASE1_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let d1_layout = find_member_gpt_layout(&d1_hook).unwrap().unwrap();
            let p1_layout = find_member_gpt_layout(&p1_hook).unwrap().unwrap();
            let (mut m, _) = smol::block_on(ConfigMirror::assemble(
                vec![
                    (
                        open_p2_slice(&d1_hook, true),
                        ReplicaId::Disk(d1_layout.meta_part_uuid.unwrap()),
                    ),
                    (
                        open_p2_slice(&p1_hook, true),
                        ReplicaId::Disk(p1_layout.meta_part_uuid.unwrap()),
                    ),
                ],
                Some(&pg2),
            ))
            .unwrap();
            smol::block_on(m.update(|meta| {
                meta.region_size = 131_072;
            }))
            .unwrap();
        }));
    });

    let err_phase = ImportPoolOp {
        pool: "phasedrift",
        scan: &scan2.scan(),
        allow_missing_disks: false,
        assume_clean: false,
        rename: None,
        force: true,
        host_config_dir: Some(&corrupt_host2),
        run_dir: Some(&run_dir),
    }
    .apply(None)
    .expect_err("unpreviewed Phase-1-to-Phase-2 seqno drift must fail import");
    assert!(
        matches!(
            err_phase.downcast_ref::<AssembleError>(),
            Some(AssembleError::ConfigDrift {
                phase1_seqno: 1,
                phase2_seqno: 2,
                ..
            })
        ),
        "expected AssembleError::ConfigDrift(1 -> 2), got: {err_phase:#}"
    );
    assert_eq!(
        std::fs::read(&corrupt_cfg2).unwrap(),
        forensic_bytes2,
        "LocalCorrupt host config.img must remain untouched when phase drift aborts import"
    );
}
