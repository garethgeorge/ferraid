use super::*;
use crate::admin::member_plan::{PlannedMemberLayout, align_member_usable_bytes};
use crate::test_support::{make_disk, stamp_xfs_magic, tempdir, write_test_gpt_p1};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_datapath::disk::device::open_inspect_backing;
use ferraid_datapath::disk::gpt::{DEFAULT_INTENT_PARTITION_BYTES, DEFAULT_META_PARTITION_BYTES};
use ferraid_datapath::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, host_config_path, pool_intent_path,
    read_verified_config_img,
};
use ferraid_datapath::disk::member_format::{
    find_member_gpt_layout, open_parity_intent, plan_gpt_member,
};
use ferraid_datapath::disk::planner::ensure_partition_leaf_allowed;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use xxhash_rust::xxh3::xxh3_128;

fn file_digest(path: &Path) -> u128 {
    let bytes = std::fs::read(path).unwrap();
    xxh3_128(&bytes)
}

// 20 MiB equal-sized disks: P1 = 18 MiB on both data & parity, P2 = 1 MiB.
const DISK_LEN: u64 = 20 << 20;
const REGION: u64 = 64 << 10;

fn setup(dir: &tempfile::TempDir) -> (Vec<PathBuf>, Vec<PathBuf>, CreateOptions) {
    let d0 = dir.path().join("data0.img");
    let d1 = dir.path().join("data1.img");
    let p0 = dir.path().join("parity0.img");
    for p in [&d0, &d1, &p0] {
        make_disk(p, DISK_LEN);
    }
    let opts = CreateOptions {
        host_config_dir: Some(dir.path().join("pools")),
        ..Default::default()
    };
    (vec![d0, d1], vec![p0], opts)
}

#[test]
fn on_disk_placement_symmetric_create_and_reopen_via_data_p2_configs() {
    let dir = tempdir();
    let (data, parity, opts) = setup(&dir);
    let pools_dir = opts.host_config_dir.clone().unwrap();

    let rep = format_pool_with_options("tank", &data, &parity, REGION, &opts).unwrap();
    assert_eq!(rep.config_placement, ConfigPlacement::OnDisk);
    assert_eq!(rep.intent_placement, IntentPlacement::OnDisk);
    assert_eq!(rep.config_redundancy_warning, None);
    assert_eq!(rep.disks.len(), 3);
    assert_eq!(rep.disks[0].label, "data-0");
    assert_eq!(rep.disks[1].label, "data-1");
    assert_eq!(rep.disks[2].label, "parity-0");
    assert_eq!(rep.disks[0].meta_bytes, DEFAULT_META_PARTITION_BYTES);
    assert_eq!(rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES);
    assert_eq!(rep.disks[2].meta_bytes, DEFAULT_META_PARTITION_BYTES);
    assert_eq!(rep.disks[0].intent_bytes, 0);
    assert_eq!(rep.disks[1].intent_bytes, 0);
    assert_eq!(rep.disks[2].intent_bytes, DEFAULT_INTENT_PARTITION_BYTES);
    assert_eq!(
        rep.disks[0].usable_bytes, rep.disks[2].usable_bytes,
        "equal-sized symmetric GPT data & parity P1 must match to the byte"
    );
    // 20 MiB - (2 MiB GPT alignment + 1 MiB P2 + 8 MiB symmetric P3/slack) = 9 MiB.
    assert_eq!(rep.disks[0].usable_bytes, 9 << 20);
    assert_eq!(rep.parity_cover, 9 << 20);
    assert_eq!(rep.regions_to_sync, (9 << 20) / REGION);

    // Data members carry P1 + 1 MiB P2 (with 8 MiB slack); parity carries P1 + 1 MiB P2 + 8 MiB P3.
    let mut p2_devs = Vec::new();
    for (i, path) in data.iter().chain(parity.iter()).enumerate() {
        let layout = find_member_gpt_layout(path).unwrap().expect("member GPT");
        let is_parity = i >= 2;
        assert_eq!(layout.partition_count, if is_parity { 3 } else { 2 });
        assert_eq!(layout.payload_len, rep.disks[i].usable_bytes);
        assert_eq!(layout.payload_is_ferraid_parity, is_parity);
        assert_eq!(layout.payload_part_uuid.as_guid(), rep.disks[i].guid);
        assert_eq!(layout.meta_len, Some(DEFAULT_META_PARTITION_BYTES));
        if is_parity {
            assert_eq!(layout.intent_len, Some(DEFAULT_INTENT_PARTITION_BYTES));
            assert!(layout.intent_part_uuid.is_some());
        } else {
            assert_eq!(layout.intent_len, None);
            assert!(layout.intent_part_uuid.is_none());
        }
        let fdev = FileDev::open(path, false).unwrap();
        let p2_slice = fdev
            .slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
            .unwrap();
        let meta_pu = layout.meta_part_uuid.unwrap();
        p2_devs.push((p2_slice, ReplicaId::Disk(meta_pu)));
    }

    // Assemble strictly from the two DATA disks alone (simulating lost parity + wiped host dir!).
    let data_only: Vec<_> = p2_devs.drain(..2).collect();
    let (mirror, report) = smol::block_on(ConfigMirror::assemble(data_only, None)).unwrap();
    assert_eq!(report.adopted_seqno, 1);
    assert!(!report.torn_adopted);
    let meta = mirror.current();
    assert_eq!(meta.format_version, ARRAY_META_FORMAT_VERSION);
    assert_eq!(meta.config_placement, ConfigPlacement::OnDisk);
    assert_eq!(meta.intent_placement(), IntentPlacement::OnDisk);
    assert_eq!(meta.members.len(), 3);
    assert!(meta.members.iter().all(|m| m.has_config()));
    let p0_meta = meta
        .members
        .iter()
        .find(|m| m.role() == MemberRole::Parity)
        .unwrap();
    let p0_layout = find_member_gpt_layout(&parity[0]).unwrap().unwrap();
    assert_eq!(p0_meta.intent_part_uuid(), p0_layout.intent_part_uuid);

    // Verify parity same-disk GPT Partition 3 carries ALL-DIRTY epoch-0 intent log
    // AND zero host intent_*.img files were created!
    let p0_guid = rep.disks[2].guid;
    let p0_ipath = pool_intent_path(&pools_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
    assert!(
        !p0_ipath.exists(),
        "OnDisk intent pool must not create host intent file {}",
        p0_ipath.display()
    );
    let p0_fdev = FileDev::open(&parity[0], false).unwrap();
    let p0_idev = p0_fdev
        .slice(
            p0_layout.intent_start.unwrap(),
            p0_layout.intent_len.unwrap(),
        )
        .unwrap();
    let intent = smol::block_on(open_parity_intent(
        p0_idev,
        *rep.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .expect("valid same-disk parity intent log");
    assert_eq!(intent.params().parity_epoch(), 0);
    assert!(!intent.was_clean_shutdown());
    assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

    // Host config.img exists and verifies.
    let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
    let env = read_verified_config_img(&cfg_path).expect("valid host config.img");
    assert_eq!(env.seqno, 1);
    assert_eq!(env.meta.config_placement, ConfigPlacement::OnDisk);

    // Boots cleanly through coordinator!
    let mut devs = data;
    devs.extend(parity);
    let attached = crate::test_support::AttachedSet::new(&devs);
    let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("tank");
    start_opts.host_config_dir = Some(pools_dir.clone());
    start_opts.scan = attached.scan();
    let boot = ferraid_datapath::coordinator::spawn_with_options(start_opts).unwrap();
    let outcome = boot.waiter.wait().unwrap();
    assert!(!outcome.was_clean);
    assert_eq!(outcome.recovered_regions, rep.regions_to_sync);
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();

    // Confirm zero host intent_*.img files exist even after boot, recovery, and settle!
    let host_intents: Vec<_> = std::fs::read_dir(pools_dir.join(rep.array_guid.to_hex()))
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
        })
        .collect();
    assert!(
        host_intents.is_empty(),
        "OnDisk intent pool must never create host intent_*.img files: {host_intents:?}"
    );
}

#[test]
fn gpt_keep_existing_data_is_strictly_zero_touch_under_on_disk() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    // d0 = 24 MiB with existing 4 MiB Partition 1 + XFS magic.
    let d0_len = 24u64 << 20;
    let p0_len = 24u64 << 20;
    make_disk(&d0, d0_len);
    make_disk(&p0, p0_len);

    let xfs_uuid: [u8; 16] = [
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x47, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0,
        0x01,
    ];
    let p1_first_lba = (1u64 << 20) / 512;
    let p1_last_lba = ((5u64 << 20) / 512) - 1;
    let p1_start = p1_first_lba * 512;
    let p1_len = (p1_last_lba - p1_first_lba + 1) * 512;
    let (orig_disk_guid, orig_p1_uuid, p1_entry_before) = write_test_gpt_p1(
        &d0,
        d0_len,
        p1_first_lba,
        p1_last_lba,
        0x0000_0000_0000_0001,
        "existing-xfs",
    );
    stamp_xfs_magic(&d0, p1_start, &xfs_uuid);
    {
        let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
        f.write_all_at(b"USERDATA-VERBATIM", p1_start + 4096)
            .unwrap();
        f.sync_data().unwrap();
    }
    let d0_digest_before = file_digest(&d0);

    // Undersized parity (4 MiB -> P1 = 1 MiB < d0 P1 = 4 MiB) MUST fail BEFORE modifying d0!
    let small_p0 = dir.path().join("small_p0.img");
    make_disk(&small_p0, 4 << 20);
    let err = format_pool_with_options(
        "adopted",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&small_p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("too small"), "got: {err:#}");
    assert_eq!(
        file_digest(&d0),
        d0_digest_before,
        "undersized parity refusal must leave d0 untouched"
    );

    // Properly sized parity (24 MiB -> P1 = 21 MiB >= 4 MiB) succeeds with ZERO writes to d0!
    let rep = format_pool_with_options(
        "adopted",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.disks[0].usable_bytes, p1_len);
    assert_eq!(
        rep.disks[0].meta_bytes, 0,
        "Option 3B: adopted data disk must be strictly zero-touch (no Partition 2)"
    );
    assert_eq!(
        rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES,
        "fresh parity disk under OnDisk still carries Partition 2"
    );
    assert_eq!(
        file_digest(&d0),
        d0_digest_before,
        "adopted data disk must remain byte-for-byte identical after create"
    );

    // Verify DiskGUID and Partition 1 entry remain completely untouched.
    let df = File::open(&d0).unwrap();
    let layout = find_member_gpt_layout(&d0).unwrap().unwrap();
    assert_eq!(layout.disk_guid, orig_disk_guid);
    assert_eq!(layout.partition_count, 1);
    assert_eq!(layout.meta_part_uuid, None);
    assert_eq!(layout.payload_part_uuid.to_string(), orig_p1_uuid);
    assert_eq!(layout.payload_start, p1_start);
    assert_eq!(layout.payload_len, p1_len);
    let mut p1_entry_after = [0u8; 128];
    df.read_exact_at(&mut p1_entry_after, 1024).unwrap();
    assert_eq!(p1_entry_after, p1_entry_before);

    // Verify Partition 1 UUID recorded with meta_part_uuid = None in host config.img.
    let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
    let env = read_verified_config_img(&cfg_path).unwrap();
    assert_eq!(env.meta.members[0].part_uuid.to_string(), orig_p1_uuid);
    assert_eq!(env.meta.members[0].meta_part_uuid, None);
    assert!(env.meta.members[1].meta_part_uuid.is_some());
}

#[test]
fn gpt_keep_existing_data_refuses_mbr_or_raw_disk() {
    let dir = tempdir();
    let d0 = dir.path().join("mbr_d0.img");
    let p0 = dir.path().join("p0.img");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);
    {
        let f = OpenOptions::new().write(true).open(&d0).unwrap();
        f.write_all_at(&[0x55, 0xAA], 510).unwrap();
        f.sync_data().unwrap();
    }
    let err = format_pool_with_options(
        "mbr",
        &[d0],
        &[p0],
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(dir.path().join("pools")),
            ..Default::default()
        },
    )
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("legacy MBR") && msg.contains("refusing adoption"),
        "got: {msg}"
    );
}

#[test]
fn gpt_supports_external_intent_log_dir() {
    // 1. `--intent-log-dir <dir>` selects `IntentPlacement::Host` with P1 + 1 MiB P2 (no P3)
    //    and creates host `intent_*.img` in the custom directory.
    let dir = tempdir();
    let (data, parity, mut opts) = setup(&dir);
    let intent_dir = dir.path().join("nvme_intents");
    opts.intent_log_dir = Some(intent_dir.clone());

    let rep = format_pool_with_options("extint", &data, &parity, REGION, &opts).unwrap();
    assert_eq!(rep.config_placement, ConfigPlacement::OnDisk);
    assert_eq!(rep.intent_placement, IntentPlacement::Host);
    assert_eq!(rep.disks[0].usable_bytes, 17 << 20);
    assert_eq!(rep.disks[2].usable_bytes, 17 << 20);
    assert_eq!(rep.disks[2].intent_bytes, 0);
    let p0_layout = find_member_gpt_layout(&parity[0]).unwrap().unwrap();
    assert_eq!(p0_layout.partition_count, 2);
    assert_eq!(p0_layout.intent_len, None);
    assert_eq!(p0_layout.intent_part_uuid, None);
    let p0_guid = rep.disks[2].guid;
    let ipath = pool_intent_path(&intent_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
    assert!(ipath.is_file(), "external intent file must be created");
    let idev = FileDev::open(&ipath, false).unwrap();
    let intent = smol::block_on(open_parity_intent(idev, *rep.array_guid.as_bytes(), None))
        .unwrap()
        .expect("valid external intent log");
    assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

    // 2. `--host-only-intent` (without `--intent-log-dir`) also selects `IntentPlacement::Host`,
    //    formats P1 + 1 MiB P2 (no P3), and creates host `intent_*.img` inside `host_config_dir`.
    let dir2 = tempdir();
    let (data2, parity2, mut opts2) = setup(&dir2);
    let pools_dir2 = opts2.host_config_dir.clone().unwrap();
    opts2.host_only_intent = true;

    let rep2 = format_pool_with_options("hostint", &data2, &parity2, REGION, &opts2).unwrap();
    assert_eq!(rep2.config_placement, ConfigPlacement::OnDisk);
    assert_eq!(rep2.intent_placement, IntentPlacement::Host);
    assert_eq!(rep2.disks[0].usable_bytes, 17 << 20);
    assert_eq!(rep2.disks[2].usable_bytes, 17 << 20);
    assert_eq!(rep2.disks[2].intent_bytes, 0);
    let p0_layout2 = find_member_gpt_layout(&parity2[0]).unwrap().unwrap();
    assert_eq!(p0_layout2.partition_count, 2);
    assert_eq!(p0_layout2.intent_len, None);
    let ipath2 = pool_intent_path(
        &pools_dir2,
        &rep2.array_guid.to_hex(),
        &rep2.disks[2].guid.to_hex(),
    );
    assert!(
        ipath2.is_file(),
        "host intent file must be created in pools dir"
    );
    let intent2 = smol::block_on(open_parity_intent(
        FileDev::open(&ipath2, false).unwrap(),
        *rep2.array_guid.as_bytes(),
        None,
    ))
    .unwrap()
    .expect("valid host-only intent log");
    assert_eq!(intent2.dirty_regions().len() as u64, rep2.regions_to_sync);
}

#[test]
fn partition_leaf_targets_require_host_only_config_and_effective_intent_placement_rules() {
    // Effective intent placement matrix.
    assert_eq!(
        CreateOptions::default().effective_intent_placement(),
        IntentPlacement::OnDisk
    );
    assert_eq!(
        CreateOptions {
            host_only_intent: true,
            ..Default::default()
        }
        .effective_intent_placement(),
        IntentPlacement::Host
    );
    assert_eq!(
        CreateOptions {
            intent_log_dir: Some(PathBuf::from("/tmp/intents")),
            ..Default::default()
        }
        .effective_intent_placement(),
        IntentPlacement::Host
    );
    assert_eq!(
        CreateOptions {
            config_placement: ConfigPlacement::Host,
            ..Default::default()
        }
        .effective_intent_placement(),
        IntentPlacement::Host
    );

    // Partition-leaf guard rejects OnDisk (regardless of role/data_init) and allows Host.
    let part = Path::new("/dev/sda2");
    let err = ensure_partition_leaf_allowed(part, "data-0", ConfigPlacement::OnDisk, true, false)
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("kernel partition node") && msg.contains("--host-only-config"),
        "unexpected partition-leaf refusal message: {msg}"
    );
    ensure_partition_leaf_allowed(part, "data-0", ConfigPlacement::Host, false, false).unwrap();
}

#[test]
fn host_config_placement_is_zero_touch_and_emits_single_copy_warning() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let custom_meta = dir.path().join("custom_meta");

    // ConfigPlacement::Host + Adopt on existing GPT data disk: zero writes on data disk,
    // no Partition 2 on parity disk, and SingleConfigCopy warning.
    let d0 = dir.path().join("host_d0.img");
    let p0 = dir.path().join("host_p0.img");
    let disk_len = 8u64 << 20;
    make_disk(&d0, disk_len);
    make_disk(&p0, disk_len);
    let first_lba = (1 << 20) / 512;
    let last_lba = (5 << 20) / 512 - 1;
    write_test_gpt_p1(&d0, disk_len, first_lba, last_lba, 0, "host-d0");
    let d0_before = file_digest(&d0);

    let rep = format_pool_with_options(
        "host1",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            intent_log_dir: Some(custom_meta.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.config_placement, ConfigPlacement::Host);
    assert_eq!(
        file_digest(&d0),
        d0_before,
        "Host + Adopt must leave existing GPT data disk untouched bit-for-bit"
    );
    assert_eq!(
        find_member_gpt_layout(&p0)
            .unwrap()
            .unwrap()
            .partition_count,
        1,
        "Host placement must not allocate Partition 2 on parity disk"
    );
    assert!(
        rep.config_redundancy_warning
            .as_deref()
            .is_some_and(|w| w.contains("SingleConfigCopy")),
        "expected SingleConfigCopy warning, got {:?}",
        rep.config_redundancy_warning
    );

    let p0_guid = rep
        .disks
        .iter()
        .find(|d| d.label == "parity-0")
        .unwrap()
        .guid;
    let ipath = pool_intent_path(&custom_meta, &rep.array_guid.to_hex(), &p0_guid.to_hex());
    assert!(ipath.is_file());
    let idev = FileDev::open(&ipath, false).unwrap();
    let intent = smol::block_on(open_parity_intent(idev, *rep.array_guid.as_bytes(), None))
        .unwrap()
        .expect("valid host intent log");
    assert_eq!(intent.params().parity_epoch(), 0);
    assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

    let host_cfg = pools_dir
        .join(rep.array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    assert_eq!(
        FileDev::open(&host_cfg, false).unwrap().len_bytes(),
        CONFIG_MIN_BYTES
    );
    assert!(read_verified_config_img(&host_cfg).is_some());
}

#[test]
fn create_rejects_missing_tiny_duplicate_locked_and_existing_ferraid() {
    let dir = tempdir();
    let (data, parity, opts) = setup(&dir);

    // Missing disk
    let mut missing = data.clone();
    missing[0] = dir.path().join("nope.img");
    assert!(format_pool_with_options("t", &missing, &parity, REGION, &opts).is_err());

    // Tiny data disk (< 3 MiB usable + overhead)
    let tiny = dir.path().join("tiny.img");
    make_disk(&tiny, 2 << 20);
    assert!(format_pool_with_options("t", &[tiny], &parity, REGION, &opts).is_err());

    // Undersized parity (19 MiB -> P1 = 17 MiB < 18 MiB)
    let small_p = dir.path().join("small_p.img");
    make_disk(&small_p, 19 << 20);
    let err = format_pool_with_options("t", &data, &[small_p], REGION, &opts).unwrap_err();
    assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

    // Duplicate devices (via symlink)
    let link = dir.path().join("d0_link.img");
    std::os::unix::fs::symlink(&data[0], &link).unwrap();
    let err = format_pool_with_options("dup", &[data[0].clone(), link], &parity, REGION, &opts)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("duplicate device"),
        "got: {err:#}"
    );

    // Flocked device
    {
        let _held = FileDev::open_locked(&data[0]).unwrap();
        let err = format_pool_with_options("lck", &data, &parity, REGION, &opts).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<ferraid_datapath::disk::device::BackingOpenError>(),
                Some(ferraid_datapath::disk::device::BackingOpenError::FlockContention { .. })
            ),
            "expected FlockContention, got: {err:#}"
        );
        assert!(
            format!("{err:#}").contains("locked by another running ferraid process"),
            "got: {err:#}"
        );
    }

    // Format once, then refuse existing Ferraid metadata on BOTH data and parity!
    format_pool_with_options("first", &data, &parity, REGION, &opts).unwrap();
    let fresh_d = dir.path().join("fresh_d.img");
    let fresh_p = dir.path().join("fresh_p.img");
    make_disk(&fresh_d, DISK_LEN);
    make_disk(&fresh_p, DISK_LEN);

    let err = format_pool_with_options(
        "re-d",
        &[fresh_d.clone(), data[0].clone()],
        std::slice::from_ref(&fresh_p),
        REGION,
        &opts,
    )
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("existing Ferraid member metadata"),
        "got: {err:#}"
    );

    let err = format_pool_with_options(
        "re-p",
        &[fresh_d],
        std::slice::from_ref(&parity[0]),
        REGION,
        &opts,
    )
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("existing Ferraid member metadata"),
        "got: {err:#}"
    );
}

#[test]
fn format_pool_rejects_more_than_three_parity_disks_and_assigns_dense_slots() {
    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let parity: Vec<PathBuf> = (0..4)
        .map(|j| dir.path().join(format!("p{j}.img")))
        .collect();
    for p in [&d0, &d1].into_iter().chain(parity.iter()) {
        make_disk(p, DISK_LEN);
    }
    let opts = CreateOptions {
        host_config_dir: Some(dir.path().join("pools")),
        ..Default::default()
    };
    let err = format_pool_with_options(
        "too-many-p",
        &[d0.clone(), d1.clone()],
        &parity,
        REGION,
        &opts,
    )
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("too many parity disks (4 > max 3)"),
        "got: {err:#}"
    );

    let rep = format_pool_with_options("p3-ok", &[d0, d1], &parity[..3], REGION, &opts).unwrap();
    let cfg_path = host_config_path(&dir.path().join("pools").join(rep.array_guid.to_hex()));
    let cfg = read_verified_config_img(&cfg_path).unwrap();
    let d_slots: Vec<u8> = cfg
        .meta
        .members_of(MemberRole::Data)
        .map(|m| m.slot())
        .collect();
    let p_slots: Vec<u8> = cfg
        .meta
        .members_of(MemberRole::Parity)
        .map(|m| m.slot())
        .collect();
    assert_eq!(d_slots, vec![0, 1]);
    assert_eq!(p_slots, vec![0, 1, 2]);
}

#[test]
fn host_only_create_and_adopt_io_align_defaults_and_zero_touch_alignment() {
    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let host_a = dir.path().join("host-a");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);

    // Fresh default: io_align == 4096.
    let fresh_opts = CreateOptions {
        config_placement: ConfigPlacement::Host,
        data_init: DataInitMode::Fresh,
        host_config_dir: Some(host_a.clone()),
        ..Default::default()
    };
    let fresh_rep = format_pool_with_options(
        "host-one",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        REGION,
        &fresh_opts,
    )
    .unwrap();
    let fresh_cfg = read_verified_config_img(&host_config_path(
        &host_a.join(fresh_rep.array_guid.to_hex()),
    ))
    .unwrap();
    assert_eq!(fresh_cfg.meta.io_align, 4096);

    // Adopt default on 512 B-logical backing files: io_align defaults to 512.
    let ad0 = dir.path().join("ad0.img");
    let ap0 = dir.path().join("ap0.img");
    make_disk(&ad0, DISK_LEN);
    make_disk(&ap0, DISK_LEN);
    let first_lba = (1 << 20) / 512;
    let last_lba = (5 << 20) / 512 - 1;
    write_test_gpt_p1(&ad0, DISK_LEN, first_lba, last_lba, 0, "adopt-d0");
    let adopt_host = dir.path().join("host-adopt");
    let adopt_opts = CreateOptions {
        config_placement: ConfigPlacement::Host,
        data_init: DataInitMode::Adopt,
        host_config_dir: Some(adopt_host.clone()),
        ..Default::default()
    };
    let adopt_rep = format_pool_with_options(
        "adopt-512",
        std::slice::from_ref(&ad0),
        std::slice::from_ref(&ap0),
        REGION,
        &adopt_opts,
    )
    .unwrap();
    let adopt_cfg = read_verified_config_img(&host_config_path(
        &adopt_host.join(adopt_rep.array_guid.to_hex()),
    ))
    .unwrap();
    assert_eq!(adopt_cfg.meta.io_align, 512);

    // ZeroTouch + explicit io_align > 4096: adopted Data keeps its exact
    // partition length (4 MiB + 4096 B, zero tail truncation!), while
    // parity_cover rounds up to 64 KiB (4 MiB + 64 KiB) and ZeroTouch
    // Parity rounds down to 64 KiB (4 MiB).
    let hd0 = dir.path().join("hi_align_d0.img");
    let hp0 = dir.path().join("hi_align_p0.img");
    make_disk(&hd0, DISK_LEN);
    make_disk(&hp0, DISK_LEN);
    let hi_first_lba = (1 << 20) / 512;
    let hi_last_lba = ((5 << 20) + 4096) / 512 - 1;
    write_test_gpt_p1(&hd0, DISK_LEN, hi_first_lba, hi_last_lba, 0, "hi-align-d0");
    let hi_host = dir.path().join("host-hi-align");
    let hi_rep = format_pool_with_options(
        "adopt-64k",
        std::slice::from_ref(&hd0),
        std::slice::from_ref(&hp0),
        REGION,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(hi_host.clone()),
            io_align: 65536,
            ..Default::default()
        },
    )
    .unwrap();
    let expected_data_len = (4 << 20) + 4096;
    let expected_pcover = (4 << 20) + (64 << 10);
    assert_eq!(hi_rep.disks[0].usable_bytes, expected_data_len);
    assert_eq!(hi_rep.parity_cover, expected_pcover);
    let hi_cfg =
        read_verified_config_img(&host_config_path(&hi_host.join(hi_rep.array_guid.to_hex())))
            .unwrap();
    assert_eq!(hi_cfg.meta.io_align, 65536);
    assert_eq!(hi_cfg.meta.members[0].usable_bytes, expected_data_len);
    assert_eq!(
        align_member_usable_bytes(expected_data_len, MemberRole::Data, 65536).unwrap(),
        expected_data_len
    );
    assert_eq!(
        align_member_usable_bytes(expected_data_len, MemberRole::Parity, 65536).unwrap(),
        4 << 20
    );
}

#[test]
fn unwritable_host_or_intent_dir_leaves_disks_untouched_and_rejects_dup_name() {
    let dir = tempdir();
    let (data, parity, mut opts) = setup(&dir);
    let before: Vec<Vec<u8>> = data
        .iter()
        .chain(parity.iter())
        .map(|p| std::fs::read(p).unwrap())
        .collect();

    // 1. Blocking regular file as `host_config_dir` fails before any GPT write (works even as root).
    let blocked_host = dir.path().join("blocked_host");
    std::fs::write(&blocked_host, b"not-a-dir").unwrap();
    opts.host_config_dir = Some(blocked_host);
    let host_err =
        format_pool_with_options("unwritable-host", &data, &parity, REGION, &opts).unwrap_err();
    assert!(
        host_err
            .chain()
            .any(|c| c.downcast_ref::<std::io::Error>().is_some()),
        "expected io::Error cause for blocked host_config_dir, got: {host_err:#}"
    );
    for (p, orig) in data.iter().chain(parity.iter()).zip(before.iter()) {
        assert_eq!(
            &std::fs::read(p).unwrap(),
            orig,
            "disk {} must remain untouched",
            p.display()
        );
    }

    // 2. Blocking regular file as `intent_log_dir` fails before any GPT write.
    let blocked_intent = dir.path().join("blocked_intent");
    std::fs::write(&blocked_intent, b"not-a-dir").unwrap();
    let good_host = dir.path().join("good_host");
    opts.host_config_dir = Some(good_host.clone());
    opts.intent_log_dir = Some(blocked_intent);
    let intent_err =
        format_pool_with_options("unwritable-intent", &data, &parity, REGION, &opts).unwrap_err();
    assert!(
        intent_err
            .chain()
            .any(|c| c.downcast_ref::<std::io::Error>().is_some()),
        "expected io::Error cause for blocked intent_log_dir, got: {intent_err:#}"
    );
    for (p, orig) in data.iter().chain(parity.iter()).zip(before.iter()) {
        assert_eq!(
            &std::fs::read(p).unwrap(),
            orig,
            "disk {} must remain untouched",
            p.display()
        );
    }

    // 3. Invalid pool name and duplicate local pool name rejected before writes.
    opts.intent_log_dir = None;
    let bad_name_err =
        format_pool_with_options("../bad", &data, &parity, REGION, &opts).unwrap_err();
    assert!(
        format!("{bad_name_err:#}").contains("invalid pool name"),
        "expected invalid pool name error, got: {bad_name_err:#}"
    );
    format_pool_with_options("dupname", &data, &parity, REGION, &opts).unwrap();

    let (data2, parity2, mut opts2) = setup(&dir);
    opts2.host_config_dir = Some(good_host);
    let err = format_pool_with_options("dupname", &data2, &parity2, REGION, &opts2)
        .expect_err("duplicate local pool name must fail");
    assert!(
        format!("{err:#}").contains("already exists"),
        "got: {err:#}"
    );
}

#[test]
fn host_file_staging_rolls_back_post_create_failure_and_keeps_preexisting_files() {
    let dir = tempdir();

    // 1. Post-`create_new` failure (`preallocate(u64::MAX)` -> exceeds off_t::MAX)
    //    inside `stage_host_intent` leaks neither the file nor newly created dirs.
    let doomed_dir = dir.path().join("doomed_base/pool_sub");
    let doomed_intent = doomed_dir.join("intent_p0.img");
    {
        let mut session = ClaimSession::new(());
        let err = session
            .stage_host_intent(&doomed_intent, u64::MAX)
            .err()
            .expect("oversized preallocate must fail");
        assert!(format!("{err:#}").contains("preallocate"), "got: {err:#}");
    }
    assert!(
        !doomed_intent.exists(),
        "post-create_new failure must not leak intent file"
    );
    assert!(
        !doomed_dir.exists() && !dir.path().join("doomed_base").exists(),
        "post-create_new failure must not leak newly created ancestor dirs"
    );

    // 2. Armed rollback removes newly created files/dirs while preserving a
    //    pre-existing file (e.g. concurrently created before `O_CREAT|O_EXCL`).
    let pre_dir = dir.path().join("existing_pool");
    let pre_cfg = host_config_path(&pre_dir);
    create_or_ensure_config_img(&pre_cfg).unwrap();
    let sentinel = vec![0xA5u8; CONFIG_MIN_BYTES as usize];
    std::fs::write(&pre_cfg, &sentinel).unwrap();

    let fresh_dir = dir.path().join("fresh_pool/sub");
    let fresh_cfg = host_config_path(&fresh_dir);
    {
        let mut session = ClaimSession::new(());
        let _pre_dev = session.stage_host_config(&pre_cfg).unwrap();
        let _fresh_dev = session.stage_host_config(&fresh_cfg).unwrap();
        assert!(fresh_cfg.exists());
        // Drop armed session without disarming (simulates downstream failure).
    }
    assert!(
        !fresh_cfg.exists() && !fresh_dir.exists() && !dir.path().join("fresh_pool").exists(),
        "armed staging drop must remove newly created config.img and dirs"
    );
    assert!(
        pre_cfg.exists(),
        "pre-existing config.img must NEVER be unlinked on staging rollback"
    );
    assert_eq!(std::fs::read(&pre_cfg).unwrap(), sentinel);
}

#[test]
fn pool_create_unflagged_preview_preserves_adopt_preview_with_inner_gpt_fstype() {
    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let host_dir = dir.path().join("pools");
    make_disk(&d0, DISK_LEN);
    make_disk(&p0, DISK_LEN);
    let first_lba = (1 << 20) / 512;
    let last_lba = (5 << 20) / 512 - 1;
    write_test_gpt_p1(&d0, DISK_LEN, first_lba, last_lba, 0, "existing-xfs");
    stamp_xfs_magic(&d0, first_lba * 512, &[0x9A; 16]);

    let opts = CreateOptions {
        host_config_dir: Some(host_dir),
        ..Default::default()
    };
    let plan = CreatePoolOp {
        name: "adoptprev",
        data: std::slice::from_ref(&d0),
        parity: std::slice::from_ref(&p0),
        region_size: REGION,
        opts: &opts,
    }
    .preview()
    .unwrap();
    assert!(plan.required_confirmations.adopt);
    assert!(!plan.required_confirmations.force);
    assert!(!plan.required_confirmations.allow_parity_invalidation);
    assert!(
        plan.impacts.iter().any(|i| matches!(
            i,
            PlanImpact::AdoptsExistingData {
                device,
                fstype: Some(fs)
            } if device == &d0.display().to_string() && fs == "xfs"
        )),
        "pool create unflagged preview must preserve AdoptsExistingData with inner GPT xfs: {:?}",
        plan.impacts
    );
    assert!(
        !plan.impacts.iter().any(|i| matches!(
            i,
            PlanImpact::DestroysData { device, .. } if device == &d0.display().to_string()
        )),
        "pool create adopt preview must not emit DestroysData on adoptable data disk: {:?}",
        plan.impacts
    );
}

#[test]
fn usable_bytes_rejects_sub_io_align_capacity_for_zero_touch_and_gpt_layouts() {
    let dir = tempdir();

    // ZeroTouch parity capacity smaller than io_align rounds down to 0 and fails.
    let err_zt_parity = align_member_usable_bytes(4096, MemberRole::Parity, 65536).unwrap_err();
    assert!(
        format!("{err_zt_parity:#}").contains("smaller than pool io_align"),
        "unexpected zero_touch parity error: {err_zt_parity:#}"
    );
    // ZeroTouch zero-byte data capacity fails.
    let err_zt_data = align_member_usable_bytes(0, MemberRole::Data, 4096).unwrap_err();
    assert!(
        format!("{err_zt_data:#}").contains("smaller than pool io_align"),
        "unexpected zero_touch data error: {err_zt_data:#}"
    );

    // GptFormat parity usable_bytes (1 MiB on a 4 MiB disk) smaller than io_align (2 MiB) fails.
    let disk = dir.path().join("small_gpt.img");
    make_disk(&disk, 4 << 20);
    let inspect = open_inspect_backing(&disk).unwrap();
    let gpt_plan = plan_gpt_member(
        &disk,
        inspect.as_backing_ref(),
        MemberRole::Parity,
        true,
        false,
        "tinyalign",
    )
    .unwrap();
    assert_eq!(gpt_plan.usable_bytes, 1 << 20);
    let layout = PlannedMemberLayout::GptFormat(gpt_plan);
    let err_gpt = layout
        .usable_bytes_aligned(MemberRole::Parity, 2 << 20)
        .unwrap_err();
    assert!(
        format!("{err_gpt:#}").contains("smaller than pool io_align"),
        "unexpected gpt layout usable_bytes error: {err_gpt:#}"
    );
}

#[test]
fn create_preview_rejects_unplanned_adopt_targets_and_invalid_io_align() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let blank_d0 = dir.path().join("blank_d0.img");
    let mbr_d0 = dir.path().join("mbr_d0.img");
    let p0 = dir.path().join("p0.img");
    for p in [&blank_d0, &mbr_d0, &p0] {
        make_disk(p, DISK_LEN);
    }
    {
        let f = OpenOptions::new().write(true).open(&mbr_d0).unwrap();
        f.write_all_at(&[0x55, 0xAA], 510).unwrap();
        f.sync_data().unwrap();
    }

    // 1. Explicit `--keep-existing-data` preview on an unadoptable disk
    //    (legacy MBR or existing Ferraid member) fails policy assessment,
    //    skips layout planning (`None`), and fails fast via
    //    `reject_unplanned_outcomes`.
    let existing_d0 = dir.path().join("existing_d0.img");
    let existing_p0 = dir.path().join("existing_p0.img");
    make_disk(&existing_d0, DISK_LEN);
    make_disk(&existing_p0, DISK_LEN);
    format_pool_with_options(
        "existingpool",
        std::slice::from_ref(&existing_d0),
        std::slice::from_ref(&existing_p0),
        REGION,
        &CreateOptions {
            host_config_dir: Some(dir.path().join("other_pools")),
            ..Default::default()
        },
    )
    .unwrap();

    let adopt_opts = CreateOptions {
        config_placement: ConfigPlacement::OnDisk,
        data_init: DataInitMode::Adopt,
        host_config_dir: Some(pools_dir.clone()),
        ..Default::default()
    };
    for target_d0 in [&mbr_d0, &existing_d0] {
        let err = CreatePoolOp {
            name: "badadopt",
            data: std::slice::from_ref(target_d0),
            parity: std::slice::from_ref(&p0),
            region_size: REGION,
            opts: &adopt_opts,
        }
        .preview()
        .expect_err("adopt preview on unadoptable disk must fail fast");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("pre-flight check failed for data disk data-0"),
            "expected reject_unplanned_outcomes context, got: {msg}"
        );
    }

    // 2. Invalid io_align values: non-power-of-two, above MAX_IO_ALIGN,
    //    larger than region_size, and overflowing u32.
    let invalid_cases = [
        (REGION, 3072u64, "non-power-of-two"),
        (REGION, u64::from(MAX_IO_ALIGN) * 2, "above MAX_IO_ALIGN"),
        (4096u64, 8192u64, "exceeds region_size"),
        (REGION, u64::from(u32::MAX) + 1, "exceeds u32::MAX"),
    ];
    for (region_size, io_align, label) in invalid_cases {
        let opts = CreateOptions {
            host_config_dir: Some(pools_dir.clone()),
            io_align,
            ..Default::default()
        };
        let err = CreatePoolOp {
            name: "badalign",
            data: std::slice::from_ref(&blank_d0),
            parity: std::slice::from_ref(&p0),
            region_size,
            opts: &opts,
        }
        .preview()
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("effective io_align") && msg.contains("must be a power of two"),
            "case {label} (region={region_size}, io_align={io_align}) gave unexpected error: {msg}"
        );
    }
}
