use super::gpt_member::read_member_gpt_table;
use super::*;
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::gpt::{
    self, DEFAULT_META_PARTITION_BYTES, FERRAID_INTENT_TYPE_GUID_BYTES,
    FERRAID_META_TYPE_GUID_BYTES, generate_gpt_uuid, try_read_gpt_any_lbs, write_gpt_layout,
};
use crate::disk::preflight::{PreflightOpts, TargetRole, preflight_and_lock};
use crate::disk::preflight::{VerifiedTarget, probe_sealed_config_or_intent};
use crate::test_support::temp_disk;
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberState, PartUuid, PoolGuid, PoolName,
};
use ferraid_core::meta::{MemberRole, MetaPartUuid, PayloadPartUuid};
use ferraid_core::parity::{DataSlot, ParityKind};
use std::collections::BTreeSet;
use std::os::unix::fs::FileExt;

const REGION: u64 = 16384;

#[test]
fn format_marks_all_dirty_and_reopens() {
    let uuid = [7u8; 16];
    let p_uuid = [0xA1u8; 16];
    let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
    let disk = temp_disk(iparams.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();

    let log = smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();
    assert_eq!(log.dirty_regions().len(), 64);
    drop(log);

    let reopened = smol::block_on(open_parity_intent(dev, uuid, Some(&iparams)))
        .unwrap()
        .expect("valid log");
    assert_eq!(reopened.dirty_regions().len(), 64);
}

#[test]
fn stale_geometry_reads_as_no_valid_log() {
    let uuid = [7u8; 16];
    let p_uuid = [0xA2u8; 16];
    let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
    let disk = temp_disk(iparams.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();
    smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

    let expected = intent_params(uuid, p_uuid, REGION / 2, 64 * REGION);
    let got = smol::block_on(open_parity_intent(dev, uuid, Some(&expected))).unwrap();
    assert!(got.is_none(), "stale geometry must filter to None");
}

#[test]
fn mismatched_parity_part_uuid_reads_as_no_valid_log() {
    let uuid = [7u8; 16];
    let p_uuid = [0xA3u8; 16];
    let other_p_uuid = [0xB4u8; 16];
    let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
    let disk = temp_disk(iparams.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();
    smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

    let expected = intent_params(uuid, other_p_uuid, REGION, 64 * REGION);
    let got = smol::block_on(open_parity_intent(dev, uuid, Some(&expected))).unwrap();
    assert!(
        got.is_none(),
        "mismatched parity_part_uuid must filter to None"
    );
}

#[test]
fn unformatted_window_opens_as_none() {
    let disk = temp_disk(DEFAULT_META_PARTITION_BYTES);
    let dev = FileDev::open(disk.path(), true).unwrap();
    let got = smol::block_on(open_parity_intent(dev, [0u8; 16], None)).unwrap();
    assert!(got.is_none(), "blank window must read as no-valid-log");
}

#[test]
fn open_parity_intent_rejects_foreign_array_uuid() {
    let uuid = [7u8; 16];
    let other_uuid = [8u8; 16];
    let p_uuid = [0xA9u8; 16];
    let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
    let disk = temp_disk(iparams.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();
    smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

    let err = smol::block_on(open_parity_intent(dev, other_uuid, Some(&iparams)))
        .err()
        .expect("foreign array UUID must fail");
    assert!(
        format!("{err:#}").contains("belongs to array"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn stale_parity_epoch_reads_as_no_valid_log() {
    let uuid = [9u8; 16];
    let p_uuid = [0xA4u8; 16];
    let epoch0 = intent_params_with_epoch(uuid, p_uuid, REGION, 64 * REGION, 0);
    let disk = temp_disk(epoch0.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();

    let log = smol::block_on(format_parity_intent(dev.clone(), &epoch0)).unwrap();
    let all_regions: Vec<u64> = (0..epoch0.region_count()).collect();
    smol::block_on(log.clear_dirty(&all_regions)).unwrap();
    smol::block_on(log.set_clean_shutdown()).unwrap();
    assert_eq!(log.dirty_regions().len(), 0);
    drop(log);

    let reopened = smol::block_on(open_parity_intent(dev.clone(), uuid, Some(&epoch0)))
        .unwrap()
        .expect("matching epoch must open");
    assert_eq!(reopened.params().parity_epoch(), 0);
    assert_eq!(reopened.dirty_regions().len(), 0);
    drop(reopened);

    let epoch1 = intent_params_with_epoch(uuid, p_uuid, REGION, 64 * REGION, 1);
    let fenced = smol::block_on(open_parity_intent(dev, uuid, Some(&epoch1))).unwrap();
    assert!(
        fenced.is_none(),
        "mismatched parity_epoch must filter to None"
    );
}

#[test]
fn format_find_and_wipe_gpt_member_roundtrip() {
    let disk_len = 64 << 20;
    let disk = temp_disk(disk_len);
    let array_guid = generate_guid().unwrap();

    let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
    let plan = plan_gpt_member(
        disk.path(),
        lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        true,
        "tank",
    )
    .unwrap();
    let res = commit_gpt_member(disk.path(), &lock, &plan).unwrap();
    drop(lock);
    assert!(res.has_config);
    assert!(res.intent_part_uuid.is_some());
    assert_eq!(res.intent_len, Some(DEFAULT_INTENT_PARTITION_BYTES));
    assert!(res.intent_slice.is_some());
    let meta_pu = res.meta_part_uuid.expect("metadata partition UUID");

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("tank").unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::from_bytes([0x02; 16]).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                res.usable_bytes,
                None,
            ),
            MemberMeta::new_parity(
                res.part_uuid,
                ParityKind::P,
                MemberState::Ok,
                res.usable_bytes,
                0,
                Some(meta_pu),
                None,
            ),
        ],
    };
    let array_guid = meta.array_guid.as_guid();
    let meta_slice = res.meta_slice.as_ref().unwrap().clone();
    smol::block_on(ConfigMirror::format(
        vec![(meta_slice, ReplicaId::Disk(meta_pu))],
        meta,
    ))
    .unwrap();

    let layout = find_member_gpt_layout(disk.path())
        .unwrap()
        .expect("GPT layout present");
    assert_eq!(layout.partition_count, 3);
    assert!(layout.payload_is_ferraid_parity);
    assert_eq!(layout.payload_part_uuid, res.part_uuid);
    assert_eq!(layout.meta_start, res.meta_start);
    assert_eq!(layout.meta_len, res.meta_len);
    assert_eq!(layout.meta_part_uuid, Some(meta_pu));
    assert_eq!(layout.intent_start, res.intent_start);
    assert_eq!(layout.intent_len, Some(DEFAULT_INTENT_PARTITION_BYTES));
    assert_eq!(layout.intent_part_uuid, res.intent_part_uuid);
    drop(res);

    let wipe_scope = WipeScope {
        array_guid,
        target_part_uuids: BTreeSet::from([meta_pu.into()]),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: false,
    };
    let wipe_lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
    assert!(wipe_member_slices_locked(&wipe_lock, &wipe_scope).unwrap());
    let fdev = FileDev::open(disk.path(), false).unwrap();
    let slice = fdev
        .slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
        .unwrap();
    assert!(smol::block_on(read_best(&slice, None)).unwrap().is_none());
    assert!(!wipe_member_slices_locked(&wipe_lock, &wipe_scope).unwrap());
}

#[test]
fn adopt_selects_unique_non_firmware_payload_regardless_of_slot() {
    use crate::disk::gpt::{
        EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        LINUX_SWAP_TYPE_GUID_BYTES,
    };

    let dev_len = 16u64 << 20;
    let lbs = 512u64;

    // (a) ESP in slot 1 + Linux data in slot 3 -> adopts slot 3 (NOT ESP).
    {
        let disk = temp_disk(dev_len);
        let esp_uuid = generate_gpt_uuid().unwrap();
        let data_uuid = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: esp_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "esp".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_uuid,
                first_lba: (2 << 20) / lbs,
                last_lba: (10 << 20) / lbs - 1,
                attributes: 0,
                name: "linux-data".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();
        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let probed = probe_zero_touch_member(disk.path(), lock.as_backing_ref()).unwrap();
        assert_eq!(
            probed.part_uuid.as_guid(),
            gpt::gpt_bytes_to_guid(&data_uuid)
        );
        assert_eq!(probed.payload_len, 8 << 20);
    }

    // (b) ESP in slot 1 + 2 Linux data partitions -> errors listing BOTH part_uuids.
    {
        let disk = temp_disk(dev_len);
        let data_a = generate_gpt_uuid().unwrap();
        let data_b = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "esp".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_a,
                first_lba: (2 << 20) / lbs,
                last_lba: (6 << 20) / lbs - 1,
                attributes: 0,
                name: "data-a".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_b,
                first_lba: (6 << 20) / lbs,
                last_lba: (10 << 20) / lbs - 1,
                attributes: 0,
                name: "data-b".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();
        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let err = probe_zero_touch_member(disk.path(), lock.as_backing_ref()).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains(&gpt::format_gpt_guid(&data_a))
                && msg.contains(&gpt::format_gpt_guid(&data_b)),
            "ambiguity error must list both candidate part_uuids: {msg}"
        );
    }

    // (c) FERRAID_META_TYPE_GUID in slot 1 + data in slot 2 -> adopts slot 2.
    {
        let disk = temp_disk(dev_len);
        let data_uuid = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "meta".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_uuid,
                first_lba: (2 << 20) / lbs,
                last_lba: (10 << 20) / lbs - 1,
                attributes: 0,
                name: "data".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();
        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let probed = probe_zero_touch_member(disk.path(), lock.as_backing_ref()).unwrap();
        assert_eq!(
            probed.part_uuid.as_guid(),
            gpt::gpt_bytes_to_guid(&data_uuid)
        );
    }

    // (d) Linux Swap in slot 1 + data in slot 2 -> adopts slot 2 (NOT swap).
    {
        let disk = temp_disk(dev_len);
        let data_uuid = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_SWAP_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "swap".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_uuid,
                first_lba: (2 << 20) / lbs,
                last_lba: (10 << 20) / lbs - 1,
                attributes: 0,
                name: "data".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();
        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let probed = probe_zero_touch_member(disk.path(), lock.as_backing_ref()).unwrap();
        assert_eq!(
            probed.part_uuid.as_guid(),
            gpt::gpt_bytes_to_guid(&data_uuid)
        );
    }
}

#[test]
fn prepare_spare_disk_resume_in_gpt_slot_3_reuses_without_reformat() {
    use crate::disk::gpt::{
        EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
    };

    let dev_len = 16u64 << 20;
    let lbs = 512u64;
    let disk = temp_disk(dev_len);

    let dummy_slot1_uuid = generate_gpt_uuid().unwrap();
    let resumed_payload_raw = generate_gpt_uuid().unwrap();
    let resumed_meta_raw = generate_gpt_uuid().unwrap();
    let resumed_payload_uuid =
        PartUuid::try_new(gpt::gpt_bytes_to_guid(&resumed_payload_raw)).unwrap();
    let resumed_meta_uuid = PartUuid::try_new(gpt::gpt_bytes_to_guid(&resumed_meta_raw)).unwrap();

    let payload_start = 4u64 << 20;
    let payload_len = 8u64 << 20;
    let meta_start = 12u64 << 20;
    let meta_len = 1u64 << 20;

    let specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
            part_uuid: dummy_slot1_uuid,
            first_lba: (1 << 20) / lbs,
            last_lba: (2 << 20) / lbs - 1,
            attributes: 0,
            name: "dummy-slot-1".into(),
        },
        GptPartition {
            part_num: 3,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: resumed_payload_raw,
            first_lba: payload_start / lbs,
            last_lba: (payload_start + payload_len) / lbs - 1,
            attributes: 0,
            name: "resumed-spare-slot-3".into(),
        },
        GptPartition {
            part_num: 4,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: resumed_meta_raw,
            first_lba: meta_start / lbs,
            last_lba: (meta_start + meta_len) / lbs - 1,
            attributes: 0,
            name: "resumed-meta-slot-4".into(),
        },
    ];
    write_gpt_layout(
        disk.as_file(),
        dev_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &specs,
    )
    .unwrap();

    // Populate bytes 0..start_bytes (first 64 KiB of slot 3 payload)
    // with a recognizable sentinel pattern and snapshot primary GPT bytes.
    let sentinel = vec![0x5Au8; 64 << 10];
    disk.as_file()
        .write_all_at(&sentinel, payload_start)
        .unwrap();
    let mut gpt_head_before = vec![0u8; (34 * lbs) as usize];
    disk.as_file()
        .read_exact_at(&mut gpt_head_before, 0)
        .unwrap();

    let spec = SparePrepSpec {
        role: MemberRole::Data,
        required_len: payload_len,
        required_intent_len: 0,
        config_placement: ConfigPlacement::OnDisk,
        has_config: true,
        has_disk_intent: false,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: Some(
            PayloadPartUuid::from_guid(resumed_payload_uuid.as_guid()).unwrap(),
        ),
        expected_meta_uuid: Some(MetaPartUuid::from_guid(resumed_meta_uuid.as_guid()).unwrap()),
        expected_intent_uuid: None,
        array_name: "resumepool".into(),
    };
    let target = VerifiedTarget::for_existing_member(
        disk.path().to_path_buf(),
        open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
    )
    .unwrap();

    let layout = prepare_spare_disk(&target, &spec).expect("resume in slot 3 must succeed");
    match layout {
        PreparedSpareLayout::WholeDisk {
            reused_existing,
            part_uuid,
            meta_part_uuid,
            payload_start: got_start,
            payload_len: got_len,
            meta_range,
            ..
        } => {
            assert!(reused_existing, "resumed spare must reuse existing GPT");
            assert_eq!(part_uuid.as_guid(), resumed_payload_uuid.as_guid());
            assert_eq!(
                meta_part_uuid.map(MetaPartUuid::as_guid),
                Some(resumed_meta_uuid.as_guid())
            );
            assert_eq!(got_start, payload_start);
            assert_eq!(got_len, payload_len);
            assert_eq!(meta_range, Some((meta_start, meta_len)));
        }
        PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
    }

    // Primary GPT sectors and bytes 0..start_bytes must be byte-for-byte untouched!
    let mut gpt_head_after = vec![0u8; gpt_head_before.len()];
    disk.as_file()
        .read_exact_at(&mut gpt_head_after, 0)
        .unwrap();
    assert_eq!(gpt_head_after, gpt_head_before, "GPT must not be rewritten");

    let mut got_sentinel = vec![0u8; sentinel.len()];
    disk.as_file()
        .read_exact_at(&mut got_sentinel, payload_start)
        .unwrap();
    assert_eq!(
        got_sentinel, sentinel,
        "bytes 0..start_bytes must stay untouched"
    );

    // Resuming with a non-matching expected_payload_uuid MUST fail without reformatting!
    let bad_spec = SparePrepSpec {
        expected_payload_uuid: Some(PayloadPartUuid::from_bytes([0x99; 16]).unwrap()),
        ..spec
    };
    let err = prepare_spare_disk(&target, &bad_spec)
        .err()
        .expect("mismatched resume UUID must fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("refusing to reformat mid-rebuild"),
        "unexpected error: {msg}"
    );
    disk.as_file()
        .read_exact_at(&mut gpt_head_after, 0)
        .unwrap();
    assert_eq!(
        gpt_head_after, gpt_head_before,
        "failed resume must not mutate GPT"
    );
}

#[test]
fn prepare_spare_disk_resuming_without_expected_uuid_refuses_reformat() {
    let disk = temp_disk(16 << 20);
    let mut head_before = [0u8; 4096];
    disk.as_file().read_exact_at(&mut head_before, 0).unwrap();

    let target = VerifiedTarget::for_existing_member(
        disk.path().to_path_buf(),
        open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
    )
    .unwrap();
    let spec = SparePrepSpec {
        role: MemberRole::Data,
        array_name: "resumeguard".into(),
        config_placement: ConfigPlacement::OnDisk,
        has_config: true,
        has_disk_intent: false,
        required_len: 1 << 20,
        required_intent_len: 0,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: None,
        expected_meta_uuid: None,
        expected_intent_uuid: None,
    };
    let err = prepare_spare_disk(&target, &spec)
        .err()
        .expect("resuming without expected UUID must refuse to reformat");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("refusing to reformat mid-rebuild"),
        "unexpected error: {msg}"
    );
    let mut head_after = [0u8; 4096];
    disk.as_file().read_exact_at(&mut head_after, 0).unwrap();
    assert_eq!(head_after, head_before);
}

#[test]
fn single_exclusive_rw_token_flows_from_preflight_through_plan_and_commit() {
    let disk = temp_disk(16 << 20);
    let target =
        preflight_and_lock::<ReadWrite>(disk.path(), TargetRole::DataAdd, PreflightOpts::default())
            .unwrap();

    // Exclusive lock stays continuously held from preflight through plan + commit.
    assert!(
        open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
        "lock must stay held immediately after preflight_and_lock"
    );

    let plan = plan_gpt_member(
        target.path(),
        target.backing().as_backing_ref(),
        MemberRole::Data,
        true,
        false,
        "singleopen",
    )
    .unwrap();
    assert!(
        open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
        "lock must stay held across plan_gpt_member"
    );

    let fmt = commit_gpt_member(target.path(), target.backing(), &plan).unwrap();
    assert!(
        open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
        "lock must stay held across commit_gpt_member"
    );
    assert_eq!(fmt.part_uuid, plan.payload_part_uuid);
    assert!(fmt.meta_part_uuid.is_some());

    // Verify the GPT was written directly to the held descriptor.
    let tbl = try_read_gpt_any_lbs(
        target.backing().as_file(),
        target.backing().len_bytes(),
        u64::from(target.backing().logical_bs()),
        target.backing().is_block(),
    )
    .expect("committed GPT readable through held fd");
    assert!(tbl.find_by_part_uuid(fmt.part_uuid).is_some());

    drop(fmt);
    drop(target);
    // Once dropped, lock is released.
    assert!(open_exclusive_backing::<ReadWrite>(disk.path()).is_ok());
}

#[test]
fn prepare_spare_disk_formats_strictly_through_held_fd_immune_to_path_swap() {
    use crate::test_support::tempdir;

    let dir = tempdir();
    let spare_path = dir.path().join("spare.img");
    let decoy_path = dir.path().join("decoy.img");
    let dev_len = 16u64 << 20;

    {
        let f = std::fs::File::create(&spare_path).unwrap();
        f.set_len(dev_len).unwrap();
        let d = std::fs::File::create(&decoy_path).unwrap();
        d.set_len(dev_len).unwrap();
    }

    // Single-open preflight locks the original `spare.img` inode.
    let target = preflight_and_lock::<ReadWrite>(
        &spare_path,
        TargetRole::DataReplace,
        PreflightOpts::default(),
    )
    .unwrap();

    // Simulate a TOCTOU path swap: replace `spare.img` with `decoy.img` on disk!
    std::fs::rename(&decoy_path, &spare_path).unwrap();

    let spec = SparePrepSpec {
        role: MemberRole::Data,
        required_len: 8 << 20,
        required_intent_len: 0,
        config_placement: ConfigPlacement::OnDisk,
        has_config: true,
        has_disk_intent: false,
        self_replace: false,
        resuming: false,
        expected_payload_uuid: None,
        expected_meta_uuid: None,
        expected_intent_uuid: None,
        array_name: "p05pool".into(),
    };
    let layout = prepare_spare_disk(&target, &spec).expect("prepare_spare_disk must succeed");
    let payload_pu = match layout {
        PreparedSpareLayout::WholeDisk {
            reused_existing,
            part_uuid,
            ..
        } => {
            assert!(!reused_existing);
            part_uuid
        }
        PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
    };

    // The held fd received the formatted GPT...
    let held_gpt = try_read_gpt_any_lbs(
        target.backing().as_file(),
        target.backing().len_bytes(),
        u64::from(target.backing().logical_bs()),
        target.backing().is_block(),
    )
    .expect("held fd must carry freshly written GPT");
    assert!(held_gpt.find_by_part_uuid(payload_pu).is_some());

    // ...while the swapped-in decoy file at `spare_path` stayed completely untouched!
    let decoy_gpt = read_member_gpt_table(&spare_path).unwrap();
    assert!(
        decoy_gpt.is_none(),
        "prepare_spare_disk must NEVER open or write to the swapped path"
    );
}

#[test]
fn wipe_member_slices_locked_isolates_shared_disk_siblings_and_clears_unowned_pool_headers() {
    use crate::disk::gpt::{GptPartition, gpt_bytes_to_guid};

    let dev_len = 16u64 << 20;
    let lbs = 512u64;
    let disk = temp_disk(dev_len);

    let pool_a = PoolGuid::from_bytes([0xA1; 16]).unwrap();
    let pool_b = PoolGuid::from_bytes([0xB2; 16]).unwrap();

    let target_meta_raw = generate_gpt_uuid().unwrap();
    let active_intent_raw = generate_gpt_uuid().unwrap();
    let foreign_intent_raw = generate_gpt_uuid().unwrap();
    let stale_unowned_raw = generate_gpt_uuid().unwrap();

    let target_meta_pu = PartUuid::try_from(gpt_bytes_to_guid(&target_meta_raw)).unwrap();
    let active_intent_pu = PartUuid::try_from(gpt_bytes_to_guid(&active_intent_raw)).unwrap();
    let foreign_intent_pu = PartUuid::try_from(gpt_bytes_to_guid(&foreign_intent_raw)).unwrap();
    let stale_unowned_pu = PartUuid::try_from(gpt_bytes_to_guid(&stale_unowned_raw)).unwrap();

    let specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: target_meta_raw,
            first_lba: (1 << 20) / lbs,
            last_lba: (2 << 20) / lbs - 1,
            attributes: 0,
            name: "target-meta".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: active_intent_raw,
            first_lba: (2 << 20) / lbs,
            last_lba: (3 << 20) / lbs - 1,
            attributes: 0,
            name: "active-intent".into(),
        },
        GptPartition {
            part_num: 3,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: foreign_intent_raw,
            first_lba: (3 << 20) / lbs,
            last_lba: (4 << 20) / lbs - 1,
            attributes: 0,
            name: "foreign-intent".into(),
        },
        GptPartition {
            part_num: 4,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: stale_unowned_raw,
            first_lba: (4 << 20) / lbs,
            last_lba: (5 << 20) / lbs - 1,
            attributes: 0,
            name: "stale-unowned".into(),
        },
    ];
    write_gpt_layout(
        disk.as_file(),
        dev_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &specs,
    )
    .unwrap();

    let sample_doc = |pool: PoolGuid, meta_pu: PartUuid| ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool,
        array_name: PoolName::new("shared").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4 << 20,
                Some(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                4 << 20,
                0,
                None,
                None,
            ),
        ],
    };

    let backing = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
    let fdev = backing.clone_file_dev().unwrap();
    // Stamp all 4 partitions with real Ferraid headers.
    smol::block_on(ConfigMirror::format(
        vec![(
            fdev.slice(1 << 20, 1 << 20).unwrap(),
            ReplicaId::Disk(MetaPartUuid::from_guid(target_meta_pu.as_guid()).unwrap()),
        )],
        sample_doc(pool_a, target_meta_pu),
    ))
    .unwrap();
    smol::block_on(format_parity_intent(
        fdev.slice(2 << 20, 1 << 20).unwrap(),
        &intent_params(
            *pool_a.as_bytes(),
            active_intent_pu.as_guid().0,
            REGION,
            64 * REGION,
        ),
    ))
    .unwrap();
    smol::block_on(format_parity_intent(
        fdev.slice(3 << 20, 1 << 20).unwrap(),
        &intent_params(
            *pool_b.as_bytes(),
            foreign_intent_pu.as_guid().0,
            REGION,
            64 * REGION,
        ),
    ))
    .unwrap();
    smol::block_on(ConfigMirror::format(
        vec![(
            fdev.slice(4 << 20, 1 << 20).unwrap(),
            ReplicaId::Disk(MetaPartUuid::from_guid(stale_unowned_pu.as_guid()).unwrap()),
        )],
        sample_doc(pool_a, stale_unowned_pu),
    ))
    .unwrap();

    // 1. Shared backing (`allow_unowned_pool_headers = false`): wipes ONLY `target_meta_pu`.
    let shared_scope = WipeScope {
        array_guid: pool_a.as_guid(),
        target_part_uuids: BTreeSet::from([target_meta_pu]),
        keep_part_uuids: BTreeSet::from([active_intent_pu]),
        allow_unowned_pool_headers: false,
    };
    assert!(wipe_member_slices_locked(&backing, &shared_scope).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 1 << 20, 1 << 20)
            .unwrap()
            .is_none(),
        "target_meta_pu must be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20)
            .unwrap()
            .is_some(),
        "active sibling intent on shared disk must NOT be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20)
            .unwrap()
            .is_some(),
        "foreign pool intent on shared disk must NOT be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20)
            .unwrap()
            .is_some(),
        "unowned header on shared disk must NOT be wiped when allow_unowned_pool_headers=false"
    );

    // 2. Unshared backing (`allow_unowned_pool_headers = true`): wipes ONLY unowned `pool_a`
    //    header (slot 4), preserving BOTH kept `active_intent_pu` (slot 2) and foreign `pool_b` (slot 3).
    let unshared_scope = WipeScope {
        array_guid: pool_a.as_guid(),
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::from([active_intent_pu]),
        allow_unowned_pool_headers: true,
    };
    assert!(wipe_member_slices_locked(&backing, &unshared_scope).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20)
            .unwrap()
            .is_none(),
        "stale unowned pool_a header must be wiped when allow_unowned_pool_headers=true"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20)
            .unwrap()
            .is_some(),
        "kept active_intent_pu must NEVER be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20)
            .unwrap()
            .is_some(),
        "foreign pool_b header must NEVER be wiped"
    );
}

#[test]
fn commit_gpt_member_rejects_mismatched_backing_device_key_or_length() {
    let disk_a = temp_disk(16 << 20);
    let disk_b = temp_disk(16 << 20);
    let lock_a = open_exclusive_backing::<ReadWrite>(disk_a.path()).unwrap();
    let lock_b = open_exclusive_backing::<ReadWrite>(disk_b.path()).unwrap();

    let plan = plan_gpt_member(
        disk_a.path(),
        lock_a.as_backing_ref(),
        MemberRole::Data,
        true,
        false,
        "bindpool",
    )
    .unwrap();

    let key_err = commit_gpt_member(disk_b.path(), &lock_b, &plan)
        .err()
        .expect("commit with mismatched DeviceKey must fail");
    assert!(
        format!("{key_err:#}").contains("does not match planned device"),
        "unexpected error: {key_err:#}"
    );
    drop(lock_b);
    assert!(
        read_member_gpt_table(disk_b.path()).unwrap().is_none(),
        "mismatched backing disk_b must stay untouched"
    );

    // Growing disk_a after planning must also be rejected before any write.
    lock_a.as_file().set_len(20 << 20).unwrap();
    drop(lock_a);
    let lock_a_grown = open_exclusive_backing::<ReadWrite>(disk_a.path()).unwrap();
    let len_err = commit_gpt_member(disk_a.path(), &lock_a_grown, &plan)
        .err()
        .expect("commit with changed backing length must fail");
    assert!(
        format!("{len_err:#}").contains("length changed since planning"),
        "unexpected error: {len_err:#}"
    );
    drop(lock_a_grown);
    assert!(
        read_member_gpt_table(disk_a.path()).unwrap().is_none(),
        "resized disk_a must stay untouched"
    );
}

#[test]
fn wipe_member_slices_raw_container_respects_allow_unowned_pool_headers() {
    let raw = temp_disk(2 << 20);
    let pool_a = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let meta_pu = PartUuid::try_from(generate_guid().unwrap()).unwrap();
    let doc = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_a,
        array_name: PoolName::new("rawwipe").unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4 << 20,
                Some(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                4 << 20,
                0,
                None,
                None,
            ),
        ],
    };

    let backing = open_exclusive_backing::<ReadWrite>(raw.path()).unwrap();
    let fdev = backing.clone_file_dev().unwrap();
    let lbs = u64::from(backing.logical_bs());
    smol::block_on(ConfigMirror::format(
        vec![(
            fdev.slice(0, 1 << 20).unwrap(),
            ReplicaId::Disk(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
        )],
        doc,
    ))
    .unwrap();

    let disallowed_scope = WipeScope {
        array_guid: pool_a.as_guid(),
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: false,
    };
    assert!(!wipe_member_slices_locked(&backing, &disallowed_scope).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20)
            .unwrap()
            .is_some(),
        "raw container must stay untouched when allow_unowned_pool_headers=false"
    );

    let allowed_scope = WipeScope {
        allow_unowned_pool_headers: true,
        ..disallowed_scope
    };
    assert!(wipe_member_slices_locked(&backing, &allowed_scope).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20)
            .unwrap()
            .is_none(),
        "raw container matching array_guid must be wiped when allow_unowned_pool_headers=true"
    );
}

#[test]
fn wipe_member_slices_propagates_eio_and_slice_errors_on_target_and_unowned_paths() {
    use super::wipe::{has_nonzero_ab_header_pages, wipe_member_slices_with};
    use crate::disk::gpt::{GptPartition, gpt_bytes_to_guid};
    use std::fs::OpenOptions;
    use std::io;

    let dev_len = 8u64 << 20;
    let lbs = 512u64;
    let disk = temp_disk(dev_len);
    let pool_guid = PoolGuid::from_bytes([0xC1; 16]).unwrap();

    let target_meta_raw = generate_gpt_uuid().unwrap();
    let target_meta_pu = PartUuid::try_from(gpt_bytes_to_guid(&target_meta_raw)).unwrap();
    let specs = vec![GptPartition {
        part_num: 1,
        type_guid: FERRAID_META_TYPE_GUID_BYTES,
        part_uuid: target_meta_raw,
        first_lba: (4 << 20) / lbs,
        last_lba: (5 << 20) / lbs - 1,
        attributes: 0,
        name: "meta-part".into(),
    }];
    write_gpt_layout(
        disk.as_file(),
        dev_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &specs,
    )
    .unwrap();

    let backing = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
    let target_scope = WipeScope {
        array_guid: pool_guid.as_guid(),
        target_part_uuids: BTreeSet::from([target_meta_pu]),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: false,
    };
    let unowned_scope = WipeScope {
        array_guid: pool_guid.as_guid(),
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: true,
    };

    // 1. Injected EIO on `is_target` GPT header read returns Err (NOT Ok(false)).
    let err_target_eio = wipe_member_slices_with(
        &backing,
        &target_scope,
        |_, _, _, _, _| Err(io::Error::from_raw_os_error(libc::EIO).into()),
        probe_sealed_config_or_intent,
    )
    .unwrap_err();
    assert_eq!(
        err_target_eio
            .downcast_ref::<io::Error>()
            .and_then(io::Error::raw_os_error),
        Some(libc::EIO),
        "expected EIO in error chain: {err_target_eio:#}"
    );

    // 2. Injected EIO on `allow_unowned_pool_headers` GPT header probe returns Err (NOT Ok(false)).
    let err_unowned_eio = wipe_member_slices_with(
        &backing,
        &unowned_scope,
        has_nonzero_ab_header_pages,
        |_, _, _, _, _| Err(io::Error::from_raw_os_error(libc::EIO).into()),
    )
    .unwrap_err();
    assert_eq!(
        err_unowned_eio
            .downcast_ref::<io::Error>()
            .and_then(io::Error::raw_os_error),
        Some(libc::EIO),
        "expected EIO in error chain: {err_unowned_eio:#}"
    );

    // 3. Injected EIO on raw container probe returns Err (NOT Ok(false)).
    let raw = temp_disk(64 << 10);
    let raw_backing = open_exclusive_backing::<ReadWrite>(raw.path()).unwrap();
    let err_raw_eio = wipe_member_slices_with(
        &raw_backing,
        &unowned_scope,
        has_nonzero_ab_header_pages,
        |_, _, _, _, _| Err(io::Error::from_raw_os_error(libc::EIO).into()),
    )
    .unwrap_err();
    assert_eq!(
        err_raw_eio
            .downcast_ref::<io::Error>()
            .and_then(io::Error::raw_os_error),
        Some(libc::EIO),
        "expected EIO in raw container error chain: {err_raw_eio:#}"
    );
    drop(raw_backing);

    // 4. Direct helper read error (`O_WRONLY` -> EBADF on pread) propagates from `has_nonzero_ab_header_pages`.
    let wronly = OpenOptions::new().write(true).open(raw.path()).unwrap();
    assert!(
        has_nonzero_ab_header_pages(
            &wronly,
            512,
            0,
            16384,
            ferraid_core::format::sealed::PAGE_SIZE as u64
        )
        .is_err()
    );

    // 5. Real `wipe_member_slices_locked` against a post-open-truncated backing (primary GPT intact,
    //    partition at 4 MiB past EOF) returns Err on BOTH `is_target` and `allow_unowned_pool_headers`.
    backing.as_file().set_len(2 << 20).unwrap();
    assert!(
        wipe_member_slices_locked(&backing, &target_scope).is_err(),
        "unreadable target partition header must return Err, not Ok(false)"
    );
    assert!(
        wipe_member_slices_locked(&backing, &unowned_scope).is_err(),
        "unreadable/out-of-bounds unowned partition header must return Err, not Ok(false)"
    );
}

#[test]
fn prepare_spare_disk_rejects_unrelated_meta_partition_when_expected_meta_uuid_is_none() {
    use crate::disk::gpt::{GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, gpt_bytes_to_guid};

    let dev_len = 16u64 << 20;
    let lbs = 512u64;
    let disk = temp_disk(dev_len);

    let payload_raw = generate_gpt_uuid().unwrap();
    let unrelated_meta_raw = generate_gpt_uuid().unwrap();
    let payload_uuid = PayloadPartUuid::from_guid(gpt_bytes_to_guid(&payload_raw)).unwrap();
    let unrelated_meta_uuid =
        MetaPartUuid::from_guid(gpt_bytes_to_guid(&unrelated_meta_raw)).unwrap();

    let payload_start = 1u64 << 20;
    let payload_len = 8u64 << 20;
    let meta_start = 10u64 << 20;
    let meta_len = 1u64 << 20;
    let specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: payload_raw,
            first_lba: payload_start / lbs,
            last_lba: (payload_start + payload_len) / lbs - 1,
            attributes: 0,
            name: "existing-payload".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: unrelated_meta_raw,
            first_lba: meta_start / lbs,
            last_lba: (meta_start + meta_len) / lbs - 1,
            attributes: 0,
            name: "unrelated-blank-meta".into(),
        },
    ];
    write_gpt_layout(
        disk.as_file(),
        dev_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &specs,
    )
    .unwrap();

    let mut gpt_head_before = vec![0u8; (34 * lbs) as usize];
    disk.as_file()
        .read_exact_at(&mut gpt_head_before, 0)
        .unwrap();

    let target = VerifiedTarget::for_existing_member(
        disk.path().to_path_buf(),
        open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
    )
    .unwrap();

    // 1. `resuming = true` with `has_config = true` and `expected_meta_uuid = None` MUST bail
    //    without adopting the unrelated blank `FERRAID_META_TYPE_GUID` partition or touching GPT.
    let resume_spec = SparePrepSpec {
        role: MemberRole::Data,
        required_len: payload_len,
        required_intent_len: 0,
        config_placement: ConfigPlacement::OnDisk,
        has_config: true,
        has_disk_intent: false,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: Some(payload_uuid),
        expected_meta_uuid: None,
        expected_intent_uuid: None,
        array_name: "nometaalias".into(),
    };
    let err = prepare_spare_disk(&target, &resume_spec)
        .err()
        .expect("resuming with expected_meta_uuid=None must bail");
    assert!(
        format!("{err:#}").contains("refusing to reformat mid-rebuild"),
        "unexpected resume error: {err:#}"
    );
    let mut gpt_head_after = vec![0u8; gpt_head_before.len()];
    disk.as_file()
        .read_exact_at(&mut gpt_head_after, 0)
        .unwrap();
    assert_eq!(
        gpt_head_after, gpt_head_before,
        "failed resume must not mutate GPT"
    );

    // 2. `self_replace = true` with `has_config = true` and `expected_meta_uuid = None` MUST
    //    reformat fresh rather than adopting the unrelated blank `FERRAID_META_TYPE_GUID` partition.
    let self_replace_spec = SparePrepSpec {
        self_replace: true,
        resuming: false,
        ..resume_spec
    };
    let layout =
        prepare_spare_disk(&target, &self_replace_spec).expect("self_replace must reformat fresh");
    match layout {
        PreparedSpareLayout::WholeDisk {
            reused_existing,
            part_uuid,
            meta_part_uuid,
            ..
        } => {
            assert!(
                !reused_existing,
                "self_replace with expected_meta_uuid=None must reformat fresh, not reuse"
            );
            assert_ne!(part_uuid, payload_uuid);
            let new_meta_uuid = meta_part_uuid.expect("freshly formatted meta UUID");
            assert_ne!(
                new_meta_uuid, unrelated_meta_uuid,
                "must not adopt unrelated FERRAID_META_TYPE_GUID partition"
            );
        }
        PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
    }
}

#[test]
fn partition_spare_refuses_ondisk_config_or_intent_even_on_self_replace() {
    let p = std::path::Path::new("/dev/nvme0n1p3");
    assert!(
        super::spare::validate_partition_spare_spec(p, ConfigPlacement::Host, false, false).is_ok()
    );
    for (placement, has_cfg, has_intent) in [
        (ConfigPlacement::OnDisk, true, false),
        (ConfigPlacement::OnDisk, false, false),
        (ConfigPlacement::OnDisk, true, true),
        (ConfigPlacement::Host, false, true),
    ] {
        let err = super::spare::validate_partition_spare_spec(p, placement, has_cfg, has_intent)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("kernel partition node"), "unexpected: {msg}");
        assert!(msg.contains("--host-only-config"), "unexpected: {msg}");
    }
}

#[test]
fn prepare_spare_disk_rejects_parity_type_guid_for_data_role_and_reuses_for_parity() {
    use crate::disk::gpt::{
        FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        gpt_bytes_to_guid,
    };

    let dev_len = 16u64 << 20;
    let lbs = 512u64;
    let disk = temp_disk(dev_len);

    let parity_raw = generate_gpt_uuid().unwrap();
    let meta_raw = generate_gpt_uuid().unwrap();
    let intent_raw = generate_gpt_uuid().unwrap();
    let parity_pu = PayloadPartUuid::from_guid(gpt_bytes_to_guid(&parity_raw)).unwrap();
    let meta_pu = PayloadPartUuid::from_guid(gpt_bytes_to_guid(&meta_raw)).unwrap();
    let intent_pu = PayloadPartUuid::from_guid(gpt_bytes_to_guid(&intent_raw)).unwrap();

    let specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: parity_raw,
            first_lba: (1 << 20) / lbs,
            last_lba: (9 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-parity".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: meta_raw,
            first_lba: (9 << 20) / lbs,
            last_lba: (10 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-meta".into(),
        },
        GptPartition {
            part_num: 3,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: intent_raw,
            first_lba: (10 << 20) / lbs,
            last_lba: (11 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-intent".into(),
        },
    ];
    write_gpt_layout(
        disk.as_file(),
        dev_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &specs,
    )
    .unwrap();

    let target = VerifiedTarget::for_existing_member(
        disk.path().to_path_buf(),
        open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
    )
    .unwrap();

    // 1. Parity role reuses its FERRAID_PARITY_TYPE_GUID partition cleanly on resume.
    let parity_resume = SparePrepSpec {
        role: MemberRole::Parity,
        required_len: 8 << 20,
        required_intent_len: 0,
        config_placement: ConfigPlacement::Host,
        has_config: false,
        has_disk_intent: false,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: Some(parity_pu),
        expected_meta_uuid: None,
        expected_intent_uuid: None,
        array_name: "roleguard".into(),
    };
    match prepare_spare_disk(&target, &parity_resume).unwrap() {
        PreparedSpareLayout::WholeDisk {
            reused_existing,
            part_uuid,
            ..
        } => {
            assert!(reused_existing);
            assert_eq!(part_uuid, parity_pu);
        }
        PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
    }

    // 2. Data role MUST reject reusing a FERRAID_PARITY_TYPE_GUID partition on resume.
    let data_resume = SparePrepSpec {
        role: MemberRole::Data,
        ..parity_resume.clone()
    };
    let err = prepare_spare_disk(&target, &data_resume)
        .err()
        .expect("data role must reject FERRAID_PARITY_TYPE_GUID payload on resume");
    assert!(
        format!("{err:#}").contains("refusing to reformat mid-rebuild"),
        "unexpected error: {err:#}"
    );

    // 3. Both roles reject FERRAID_META_TYPE_GUID and FERRAID_INTENT_TYPE_GUID as payload.
    for role in [MemberRole::Data, MemberRole::Parity] {
        for bad_pu in [meta_pu, intent_pu] {
            let bad_spec = SparePrepSpec {
                role,
                required_len: 512 << 10,
                required_intent_len: 0,
                config_placement: ConfigPlacement::Host,
                has_config: false,
                has_disk_intent: false,
                self_replace: false,
                resuming: true,
                expected_payload_uuid: Some(bad_pu),
                expected_meta_uuid: None,
                expected_intent_uuid: None,
                array_name: "roleguard".into(),
            };
            assert!(
                prepare_spare_disk(&target, &bad_spec).is_err(),
                "{role:?} must reject meta/intent partition as payload"
            );
        }
    }

    // 4. Data self_replace does NOT reuse FERRAID_PARITY_TYPE_GUID; it reformats as Linux FS.
    let data_self_replace = SparePrepSpec {
        role: MemberRole::Data,
        self_replace: true,
        resuming: false,
        ..parity_resume
    };
    match prepare_spare_disk(&target, &data_self_replace).unwrap() {
        PreparedSpareLayout::WholeDisk {
            reused_existing,
            part_uuid,
            ..
        } => {
            assert!(!reused_existing);
            assert_ne!(part_uuid, parity_pu);
            let tbl = try_read_gpt_any_lbs(
                target.backing().as_file(),
                target.backing().len_bytes(),
                lbs,
                false,
            )
            .unwrap();
            let entry = tbl.find_by_part_uuid(part_uuid).unwrap();
            assert_eq!(entry.type_guid, LINUX_FILESYSTEM_TYPE_GUID_BYTES);
        }
        PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
    }
}

#[test]
fn wipe_member_slices_raw_container_preserves_foreign_pool_and_respects_disallowed_intent() {
    let raw = temp_disk(2 << 20);
    let pool_a = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let pool_b = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let p_uuid = [0xC3u8; 16];
    let iparams = intent_params(*pool_a.as_bytes(), p_uuid, REGION, 32 * REGION);

    let backing = open_exclusive_backing::<ReadWrite>(raw.path()).unwrap();
    let fdev = backing.clone_file_dev().unwrap();
    let lbs = u64::from(backing.logical_bs());
    smol::block_on(format_parity_intent(fdev.clone(), &iparams)).unwrap();

    // 1. Disallowed unowned headers (`allow_unowned_pool_headers = false`) leaves raw intent intact.
    let disallowed = WipeScope {
        array_guid: pool_a.as_guid(),
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: false,
    };
    assert!(!wipe_member_slices_locked(&backing, &disallowed).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 2 << 20)
            .unwrap()
            .is_some()
    );

    // 2. Foreign pool GUID with `allow_unowned_pool_headers = true` leaves pool_a intent intact.
    let foreign = WipeScope {
        array_guid: pool_b.as_guid(),
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: true,
    };
    assert!(!wipe_member_slices_locked(&backing, &foreign).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 2 << 20)
            .unwrap()
            .is_some()
    );

    // 3. Matching pool_a with `allow_unowned_pool_headers = true` wipes raw intent container.
    let allowed = WipeScope {
        allow_unowned_pool_headers: true,
        ..disallowed
    };
    assert!(wipe_member_slices_locked(&backing, &allowed).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 2 << 20)
            .unwrap()
            .is_none()
    );
}

#[test]
fn open_parity_intent_filters_region_count_mismatch_and_propagates_io_error() {
    use ferraid_core::blockdev::DevError;
    use ferraid_core::intent::IntentError;

    let uuid = [0x5Au8; 16];
    let p_uuid = [0xB1u8; 16];
    let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
    let disk = temp_disk(iparams.device_len_required());
    let dev = FileDev::open(disk.path(), true).unwrap();
    smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

    // Same region_size, different region_count (parity_cover doubled) -> Ok(None).
    let larger_cover = intent_params(uuid, p_uuid, REGION, 128 * REGION);
    let got = smol::block_on(open_parity_intent(dev, uuid, Some(&larger_cover))).unwrap();
    assert!(got.is_none(), "region_count mismatch must filter to None");

    // Non-NoValidHeader error from IntentLog::open (O_WRONLY FileDev yields EBADF
    // on pread -> IntentError::Dev) must propagate as Err with "open intent log" context.
    let wronly = std::fs::OpenOptions::new()
        .write(true)
        .open(disk.path())
        .unwrap();
    let wronly_dev = FileDev::from_file(wronly).unwrap();
    let err = smol::block_on(open_parity_intent(wronly_dev, uuid, Some(&iparams)))
        .err()
        .expect("unreadable intent window must propagate IntentError::Dev");
    assert!(
        format!("{err:#}").contains("open intent log"),
        "expected context message, got: {err:#}"
    );
    assert!(
        matches!(
            err.downcast_ref::<IntentError>(),
            Some(IntentError::Dev(DevError::Io {
                errno: libc::EBADF,
                ..
            }))
        ),
        "expected IntentError::Dev(EBADF) in error chain, got: {err:#}"
    );
}

#[test]
fn kernel_partition_leaf_validation_helpers_enforce_size_gpt_type_and_resume_uuid() {
    use crate::disk::device::KernelPartitionIdentity;
    use crate::disk::gpt::{
        FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID, LINUX_FILESYSTEM_TYPE_GUID,
    };

    let path = std::path::Path::new("/dev/loop0p1");
    let pu = PartUuid::try_from(generate_guid().unwrap()).unwrap();
    let other_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let mk_id = |ty: &str| KernelPartitionIdentity {
        part_uuid: pu,
        gpt_type_guid: ty.into(),
        disk_guid: generate_guid().unwrap().to_string(),
        len_bytes: 8 << 20,
    };

    // 1. Undersized partition (< 4096 B) rejected.
    let err = super::gpt_member::validate_kernel_partition_leaf(
        path,
        2048,
        Some(&mk_id(LINUX_FILESYSTEM_TYPE_GUID)),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("smaller than"), "got: {err:#}");

    // 2. Missing verified GPT parent entry (MBR / stale table) rejected.
    let err = super::gpt_member::validate_kernel_partition_leaf(path, 8 << 20, None).unwrap_err();
    assert!(
        format!("{err:#}").contains("no verified GPT parent"),
        "got: {err:#}"
    );

    // 3. Disallowed Ferraid meta/intent GPT types rejected.
    for bad_ty in [FERRAID_META_TYPE_GUID, FERRAID_INTENT_TYPE_GUID] {
        let err =
            super::gpt_member::validate_kernel_partition_leaf(path, 8 << 20, Some(&mk_id(bad_ty)))
                .unwrap_err();
        assert!(
            format!("{err:#}").contains("cannot be used as a payload partition"),
            "got: {err:#}"
        );
    }

    // 4. Valid Linux filesystem partition aligns usable_bytes down to 4096 B.
    let probed = super::gpt_member::validate_kernel_partition_leaf(
        path,
        (8 << 20) + 512,
        Some(&mk_id(LINUX_FILESYSTEM_TYPE_GUID)),
    )
    .unwrap();
    assert_eq!(probed.usable_bytes, 8 << 20);
    assert_eq!(probed.payload_len, (8 << 20) + 512);
    assert_eq!(probed.part_uuid.as_guid(), pu.as_guid());

    // 5. `validate_partition_spare_probed`: resume UUID mismatch rejected.
    let base_spec = SparePrepSpec {
        role: MemberRole::Data,
        required_len: 8 << 20,
        required_intent_len: 0,
        config_placement: ConfigPlacement::Host,
        has_config: false,
        has_disk_intent: false,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: Some(other_pu),
        expected_meta_uuid: None,
        expected_intent_uuid: None,
        array_name: "leafpool".into(),
    };
    let err = super::spare::validate_partition_spare_probed(path, &probed, &base_spec)
        .err()
        .expect("mismatched resumed partition UUID must fail");
    assert!(format!("{err:#}").contains("!= expected"), "got: {err:#}");

    // 6. Undersized partition relative to `required_len` rejected.
    let small_spec = SparePrepSpec {
        expected_payload_uuid: Some(probed.part_uuid),
        required_len: 16 << 20,
        ..base_spec.clone()
    };
    let err = super::spare::validate_partition_spare_probed(path, &probed, &small_spec)
        .err()
        .expect("partition smaller than required_len must fail");
    assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

    // 7. Matching UUID and sufficient size returns PartitionNode.
    let ok_spec = SparePrepSpec {
        expected_payload_uuid: Some(probed.part_uuid),
        required_len: 8 << 20,
        ..base_spec
    };
    match super::spare::validate_partition_spare_probed(path, &probed, &ok_spec).unwrap() {
        PreparedSpareLayout::PartitionNode {
            part_uuid,
            payload_len,
        } => {
            assert_eq!(part_uuid, probed.part_uuid);
            assert_eq!(payload_len, 8 << 20);
        }
        PreparedSpareLayout::WholeDisk { .. } => panic!("expected PartitionNode"),
    }
}

// ---- Deterministic ChaCha8Rng adopt & prepare_spare_disk fuzzer ----------

const MEMBER_FUZZ_DEFAULT_SEED: u64 = 0x6D65_6D66_F022_2026;
/// Microsoft Basic Data GUID (`EBD0A0A2-B9E5-4433-87C0-68B6B72699C7`) in UEFI mixed-endian bytes.
const MS_BASIC_DATA_TYPE_GUID_BYTES: [u8; 16] = [
    0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
];

fn member_fuzz_seed() -> u64 {
    ferraid_core::test_seed::env_seed("FERRAID_TEST_SEED").unwrap_or(MEMBER_FUZZ_DEFAULT_SEED)
}

fn rand_member_gpt_uuid(rng: &mut rand_chacha::ChaCha8Rng) -> [u8; 16] {
    use rand::RngCore;

    let mut raw = [0u8; 16];
    rng.fill_bytes(&mut raw);
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    raw
}

fn rand_unique_member_uuid(
    rng: &mut rand_chacha::ChaCha8Rng,
    used: &mut BTreeSet<[u8; 16]>,
) -> [u8; 16] {
    loop {
        let u = rand_member_gpt_uuid(rng);
        if used.insert(u) {
            return u;
        }
    }
}

#[derive(Clone, Copy)]
enum MemberGapProfile {
    Standard,
    TightTail,
    OddAlign,
    Packed,
}

const ALL_MEMBER_PROFILES: [MemberGapProfile; 4] = [
    MemberGapProfile::Standard,
    MemberGapProfile::TightTail,
    MemberGapProfile::OddAlign,
    MemberGapProfile::Packed,
];

impl MemberGapProfile {
    fn head_gap(
        self,
        rng: &mut rand_chacha::ChaCha8Rng,
        first_usable: u64,
        lbs: u64,
        max_room: u64,
    ) -> u64 {
        use rand::Rng;

        let mib = (1u64 << 20) / lbs;
        match self {
            Self::Standard if first_usable < mib && mib - first_usable <= max_room / 2 => {
                mib - first_usable
            }
            Self::Standard => rng.random_range(0..=(max_room / 4).min(64)),
            Self::TightTail => match rng.random_range(0..3u8) {
                0 => 0,
                1 if first_usable < mib && mib - first_usable <= max_room => mib - first_usable,
                _ => rng.random_range(0..=max_room.min(64)),
            },
            Self::OddAlign => rng.random_range(0..=max_room.min(23)),
            Self::Packed => {
                if lbs == 512 {
                    rng.random_range(0..=max_room.min(7))
                } else {
                    0
                }
            }
        }
    }

    fn tail_gap(self, rng: &mut rand_chacha::ChaCha8Rng, lbs: u64, max_room: u64) -> u64 {
        use rand::Rng;

        let mib = (1u64 << 20) / lbs;
        match self {
            Self::Standard if max_room >= mib + 8 => {
                mib + rng.random_range(0..=(max_room - mib).min(128))
            }
            Self::Standard => rng.random_range(0..=max_room),
            Self::TightTail => {
                let cands: &[u64] = if lbs == 512 {
                    &[0, 1, 7, 15, 16, 20, 32]
                } else {
                    &[0, 1, 2, 3, 4]
                };
                cands[rng.random_range(0..cands.len())].min(max_room)
            }
            Self::OddAlign => rng.random_range(0..=max_room.min(if lbs == 512 { 25 } else { 4 })),
            Self::Packed => rng.random_range(0..=max_room.min(if lbs == 512 { 15 } else { 1 })),
        }
    }

    fn inner_gap(self, rng: &mut rand_chacha::ChaCha8Rng, lbs: u64, room: u64) -> u64 {
        use rand::Rng;

        match self {
            Self::Packed => {
                if lbs == 512 {
                    rng.random_range(0..=room.min(7))
                } else {
                    0
                }
            }
            Self::OddAlign => rng.random_range(0..=room.min(if lbs == 512 { 25 } else { 3 })),
            Self::TightTail => rng.random_range(0..=room.min(if lbs == 512 { 32 } else { 5 })),
            Self::Standard if rng.random_bool(0.5) => 0,
            Self::Standard => rng.random_range(0..=room.min(((1u64 << 20) / lbs) / 2 + 8)),
        }
    }
}

struct MemberSpecCfg {
    lbs: u64,
    n_parts: usize,
    profile: MemberGapProfile,
    adoptable: usize,
    metas: usize,
    tiny_adoptable: bool,
    tiny_meta: bool,
}

fn gen_member_gpt_specs(
    rng: &mut rand_chacha::ChaCha8Rng,
    first_usable: u64,
    last_usable: u64,
    cfg: &MemberSpecCfg,
) -> Vec<gpt::GptPartition> {
    use rand::Rng;

    const NON_ADOPT_OTHER: &[[u8; 16]] = &[
        gpt::EFI_SYSTEM_TYPE_GUID_BYTES,
        gpt::BIOS_BOOT_TYPE_GUID_BYTES,
        gpt::MICROSOFT_RESERVED_TYPE_GUID_BYTES,
        gpt::LINUX_SWAP_TYPE_GUID_BYTES,
        gpt::FERRAID_PARITY_TYPE_GUID_BYTES,
        gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
    ];

    if cfg.n_parts == 0 {
        return Vec::new();
    }
    let n_u64 = cfg.n_parts as u64;
    let max_head = (last_usable - first_usable + 1) - n_u64;
    let span_start = first_usable + cfg.profile.head_gap(rng, first_usable, cfg.lbs, max_head);
    let max_tail = (last_usable - span_start + 1) - n_u64;
    let span_end = last_usable - cfg.profile.tail_gap(rng, cfg.lbs, max_tail);

    let mut types = Vec::with_capacity(cfg.n_parts);
    let actual_adoptable = cfg.adoptable.min(cfg.n_parts);
    let actual_meta = cfg.metas.min(cfg.n_parts - actual_adoptable);
    for _ in 0..actual_adoptable {
        types.push(if rng.random_bool(0.75) {
            gpt::LINUX_FILESYSTEM_TYPE_GUID_BYTES
        } else {
            MS_BASIC_DATA_TYPE_GUID_BYTES
        });
    }
    types.extend(std::iter::repeat_n(
        FERRAID_META_TYPE_GUID_BYTES,
        actual_meta,
    ));
    while types.len() < cfg.n_parts {
        types.push(NON_ADOPT_OTHER[rng.random_range(0..NON_ADOPT_OTHER.len())]);
    }
    for i in (1..types.len()).rev() {
        let j = rng.random_range(0..=i);
        types.swap(i, j);
    }

    let mut slot_set = BTreeSet::new();
    let mut slots = Vec::with_capacity(cfg.n_parts);
    while slots.len() < cfg.n_parts {
        let s = rng.random_range(1..=128u32);
        if slot_set.insert(s) {
            slots.push(s);
        }
    }

    let mut used_uuids = BTreeSet::new();
    let mut parts = Vec::with_capacity(cfg.n_parts);
    let mut cur = span_start;

    for i in 0..cfg.n_parts {
        let rem_after = (cfg.n_parts - 1 - i) as u64;
        let max_len = (span_end - cur + 1) - rem_after;
        let ty = types[i];
        let is_adopt = !gpt::is_non_adoptable_gpt_type(&ty);
        let is_meta = ty == FERRAID_META_TYPE_GUID_BYTES;

        let len_lbas = if is_adopt && cfg.tiny_adoptable && cfg.lbs == 512 {
            rng.random_range(1..=max_len.min(7))
        } else if is_meta && cfg.tiny_meta {
            rng.random_range(1..=max_len.min(if cfg.lbs == 512 { 15 } else { 1 }))
        } else if i == cfg.n_parts - 1 && !matches!(cfg.profile, MemberGapProfile::Standard) {
            max_len
        } else {
            let min_lbas = if is_meta && !cfg.tiny_meta {
                (8192 / cfg.lbs).min(max_len).max(1)
            } else if is_adopt && !cfg.tiny_adoptable {
                (4096 / cfg.lbs).min(max_len).max(1)
            } else {
                1
            };
            let fair = (max_len / (rem_after + 1)).max(min_lbas);
            rng.random_range(min_lbas..=max_len.min(fair.saturating_mul(2).max(min_lbas)))
        };

        let p_last = cur + len_lbas - 1;
        parts.push(gpt::GptPartition {
            part_num: slots[i],
            type_guid: ty,
            part_uuid: rand_unique_member_uuid(rng, &mut used_uuids),
            first_lba: cur,
            last_lba: p_last,
            attributes: if rng.random_bool(0.5) {
                rng.random::<u64>()
            } else {
                0
            },
            name: format!("m-{i}-slot-{}", slots[i]),
        });
        if i + 1 < cfg.n_parts {
            let after = p_last + 1;
            let room = (span_end - after + 1) - rem_after;
            cur = after + cfg.profile.inner_gap(rng, cfg.lbs, room);
        }
    }
    parts
}

fn stamp_disk_payloads(
    file: &std::fs::File,
    table: Option<&gpt::GptTable>,
    rng: &mut rand_chacha::ChaCha8Rng,
) {
    use rand::RngCore;

    if let Some(tbl) = table {
        let lbs = tbl.logical_bs;
        for p in &tbl.partitions {
            let start = p.start_bytes(lbs);
            let len = p.len_bytes(lbs);
            let head_len = (len as usize).min(4096);
            let mut buf = vec![0u8; head_len];
            rng.fill_bytes(&mut buf);
            buf[0] |= 0x01;
            file.write_all_at(&buf, start).unwrap();
            if len > 4096 {
                let tail_len = ((len - 4096) as usize).min(4096);
                let mut tbuf = vec![0u8; tail_len];
                rng.fill_bytes(&mut tbuf);
                tbuf[tail_len - 1] |= 0x80;
                file.write_all_at(&tbuf, start + len - tail_len as u64)
                    .unwrap();
            }
        }
    } else {
        let mut buf = [0u8; 4096];
        rng.fill_bytes(&mut buf);
        buf[0] |= 0x5A;
        let _ = file.write_all_at(&buf, 4096);
    }
}

fn read_all_disk_bytes(file: &std::fs::File, len: u64) -> Vec<u8> {
    let mut buf = vec![0u8; len as usize];
    file.read_exact_at(&mut buf, 0).unwrap();
    buf
}

struct FreshSpareExpect {
    payload_start: u64,
    payload_len: u64,
    meta_range: Option<(u64, u64)>,
}

fn oracle_fresh_spare_plan(
    dev_len: u64,
    logical_bs: u64,
    has_config: bool,
    required_len: u64,
) -> Option<FreshSpareExpect> {
    const ALIGN_1M: u64 = 1 << 20;

    let (_, last_usable) = gpt::usable_lba_bounds(dev_len, logical_bs).ok()?;
    let tail_bytes = if has_config {
        DEFAULT_META_PARTITION_BYTES
    } else {
        0
    };
    let usable_end = (last_usable + 1) * logical_bs;
    let tail_end = usable_end - (usable_end % ALIGN_1M);
    let payload_end = tail_end.checked_sub(tail_bytes)?;
    if payload_end <= ALIGN_1M {
        return None;
    }
    let payload_len = payload_end - ALIGN_1M;
    if payload_len < required_len {
        return None;
    }
    Some(FreshSpareExpect {
        payload_start: ALIGN_1M,
        payload_len,
        meta_range: has_config.then_some((payload_end, tail_bytes)),
    })
}

fn fuzz_adopt_member(seed: u64, rng: &mut rand_chacha::ChaCha8Rng) {
    use ferraid_core::blockdev::BLOCK_ALIGN;
    use ferraid_core::layout::align_down;
    use rand::Rng;

    let mut adopt_zero_touch_ok = [0usize; 2];
    let mut adopt_rejected_ambiguous = [0usize; 2];
    let mut adopt_rejected_none = [0usize; 2];
    let mut adopt_rejected_tiny_payload = 0usize;
    let mut adopt_rejected_no_gpt = [0usize; 2];

    // Orthogonal 2 (lbs) x 4 (profile) x 8 (regime) = 64 cells, run twice (128 iterations).
    for iter in 0..128usize {
        let lbs_idx = iter & 1;
        let lbs = if lbs_idx == 0 { 512u64 } else { 4096u64 };
        let profile = ALL_MEMBER_PROFILES[(iter >> 1) & 3];
        let regime = (iter >> 3) & 7;

        let dev_len = match rng.random_range(0..4u8) {
            0 => {
                let min_lbas = 2 + (16384 / lbs) * 2 + 2;
                (min_lbas + rng.random_range(32..=220u64)) * lbs
            }
            1 => (rng.random_range(2..=4u64) << 20) + rng.random_range(1..=63u64) * lbs,
            _ => rng.random_range(2..=5u64) << 20,
        };
        let disk = temp_disk(dev_len);

        let initial_table = if regime == 0 {
            if rng.random_bool(0.5) {
                let mut mbr = vec![0u8; 512];
                mbr[510] = 0x55;
                mbr[511] = 0xAA;
                disk.as_file().write_all_at(&mbr, 0).unwrap();
            }
            stamp_disk_payloads(disk.as_file(), None, rng);
            None
        } else {
            let (first_u, last_u) = gpt::usable_lba_bounds(dev_len, lbs).unwrap();
            let (n_parts, adoptable, metas, tiny_adoptable) = match regime {
                1 => (
                    if iter < 64 {
                        0
                    } else {
                        rng.random_range(1..16usize)
                    },
                    0,
                    usize::from(rng.random_bool(0.3)),
                    false,
                ),
                2 => {
                    let n = rng.random_range(2..16usize);
                    (n, rng.random_range(2..=n.min(4)), 0, false)
                }
                3 => (rng.random_range(2..16usize), 1, 1, false),
                4 => (rng.random_range(1..16usize), 1, 0, lbs == 512),
                _ => (rng.random_range(1..16usize), 1, 0, false),
            };
            let cfg = MemberSpecCfg {
                lbs,
                n_parts,
                profile,
                adoptable,
                metas,
                tiny_adoptable,
                tiny_meta: false,
            };
            let specs = gen_member_gpt_specs(rng, first_u, last_u, &cfg);
            let tbl = write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                rand_member_gpt_uuid(rng),
                &specs,
            )
            .unwrap();
            stamp_disk_payloads(disk.as_file(), Some(&tbl), rng);
            Some(tbl)
        };

        let disk_before = read_all_disk_bytes(disk.as_file(), dev_len);
        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();

        let adoptable: Vec<&gpt::GptPartition> = initial_table
            .as_ref()
            .map(|t| {
                t.partitions
                    .iter()
                    .filter(|p| !gpt::is_non_adoptable_gpt_type(&p.type_guid))
                    .collect()
            })
            .unwrap_or_default();
        let unique_adopt = (adoptable.len() == 1).then(|| adoptable[0]);
        let usable_ok =
            unique_adopt.is_some_and(|p| align_down(p.len_bytes(lbs), BLOCK_ALIGN as u64) > 0);
        let probe_res = probe_zero_touch_member(disk.path(), lock.as_backing_ref());

        if !(initial_table.is_some() && usable_ok) {
            let err = probe_res.expect_err("probe_zero_touch_member must fail closed");
            let msg = format!("{err:#}");
            if initial_table.is_none() {
                assert!(msg.contains("has no valid UEFI GPT"), "got: {msg}");
                adopt_rejected_no_gpt[lbs_idx] += 1;
            } else if adoptable.is_empty() {
                assert!(
                    msg.contains("has no adoptable data partition"),
                    "got: {msg}"
                );
                adopt_rejected_none[lbs_idx] += 1;
            } else if adoptable.len() >= 2 {
                assert!(msg.contains("adoptable data partitions"), "got: {msg}");
                for cand in &adoptable {
                    assert!(
                        msg.contains(&cand.part_uuid_str()),
                        "seed={seed:#x} iter={iter}: ambiguity error missing {}: {msg}",
                        cand.part_uuid_str()
                    );
                }
                adopt_rejected_ambiguous[lbs_idx] += 1;
            } else {
                assert!(msg.contains("smaller than"), "got: {msg}");
                adopt_rejected_tiny_payload += 1;
            }
            assert_eq!(
                read_all_disk_bytes(lock.as_file(), dev_len),
                disk_before,
                "seed={seed:#x} iter={iter}: failed adopt mutated disk"
            );
            continue;
        }

        let target_part = unique_adopt.unwrap();
        let probed = probe_res.unwrap_or_else(|e| {
            panic!("seed={seed:#x} iter={iter}: expected probe_zero_touch_member Ok: {e:#}")
        });
        assert_eq!(
            probed.part_uuid.as_guid(),
            gpt::gpt_bytes_to_guid(&target_part.part_uuid)
        );
        assert_eq!(probed.payload_len, target_part.len_bytes(lbs));
        assert_eq!(
            probed.usable_bytes,
            align_down(target_part.len_bytes(lbs), BLOCK_ALIGN as u64)
        );
        // Zero-touch adoption (Option 3B) leaves the ENTIRE disk byte-for-byte untouched.
        assert_eq!(
            read_all_disk_bytes(lock.as_file(), dev_len),
            disk_before,
            "seed={seed:#x} iter={iter}: zero-touch adopt mutated disk"
        );
        adopt_zero_touch_ok[lbs_idx] += 1;
    }

    for i in 0..2 {
        assert!(adopt_zero_touch_ok[i] > 0);
        assert!(adopt_rejected_ambiguous[i] > 0 && adopt_rejected_none[i] > 0);
        assert!(adopt_rejected_no_gpt[i] > 0);
    }
    assert!(adopt_rejected_tiny_payload > 0);
}

fn fuzz_prepare_spare_disk(seed: u64, rng: &mut rand_chacha::ChaCha8Rng) {
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    use rand::Rng;

    let mut spare_reuse_ok = [0usize; 2];
    let mut spare_resume_reuse_ok = [0usize; 2];
    let mut spare_resume_rejected = [0usize; 2];
    let mut spare_resume_no_gpt_rejected = [0usize; 2];
    let mut spare_fresh_ok = [0usize; 2];
    let mut spare_fresh_rejected = [0usize; 2];

    // Orthogonal 2 (lbs) x 4 (mode) x 8 (scenario) = 64 cells, run twice (128 iterations).
    for iter in 0..128usize {
        let lbs_idx = iter & 1;
        let lbs = if lbs_idx == 0 { 512u64 } else { 4096u64 };
        let mode = (iter >> 1) & 3;
        let scenario = (iter >> 3) & 7;
        let (self_replace, resuming) = match mode {
            0 => (false, true),
            1 => (true, false),
            2 => (true, true),
            _ => (false, false),
        };

        let dev_len = match scenario {
            1 => rng.random_range(4..=6u64) << 20,
            2 if mode == 3 => 1u64 << 20, // too small for fresh format
            _ => match rng.random_range(0..5u8) {
                0 => 1u64 << 20,
                1 => (2 << 20) + rng.random_range(0..=40u64) * 512,
                2 => (3 << 20) + rng.random_range(0..=40u64) * 512,
                _ => rng.random_range(4..=6u64) << 20,
            },
        };
        let disk = temp_disk(dev_len);

        let initial_table = if scenario == 0 {
            stamp_disk_payloads(disk.as_file(), None, rng);
            None
        } else {
            let (first_u, last_u) = gpt::usable_lba_bounds(dev_len, lbs).unwrap();
            let profile = ALL_MEMBER_PROFILES[rng.random_range(0..4usize)];
            let (n_parts, adoptable, metas, tiny_meta) = match scenario {
                1 => (rng.random_range(2..16usize), 1, 1, false),
                2 => (rng.random_range(3..16usize), 1, 2, false), // ambiguous meta
                3 => (rng.random_range(2..16usize), 1, 1, true),  // < 8 KiB meta
                _ => {
                    let n = rng.random_range(0..16usize);
                    let a = if n == 0 {
                        0
                    } else {
                        rng.random_range(0..=n.min(3))
                    };
                    let m = rng.random_range(0..=(n - a).min(2));
                    (n, a, m, m > 0 && rng.random_bool(0.25))
                }
            };
            let cfg = MemberSpecCfg {
                lbs,
                n_parts,
                profile,
                adoptable,
                metas,
                tiny_adoptable: false,
                tiny_meta,
            };
            let specs = gen_member_gpt_specs(rng, first_u, last_u, &cfg);
            let tbl = write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                rand_member_gpt_uuid(rng),
                &specs,
            )
            .unwrap();
            stamp_disk_payloads(disk.as_file(), Some(&tbl), rng);
            Some(tbl)
        };

        let disk_before = read_all_disk_bytes(disk.as_file(), dev_len);
        let role = if rng.random_bool(0.5) {
            MemberRole::Data
        } else {
            MemberRole::Parity
        };
        let has_config = match scenario {
            2 | 3 => true,
            _ => rng.random_bool(0.6),
        };

        let expected_payload_uuid =
            match initial_table.as_ref().filter(|t| !t.partitions.is_empty()) {
                Some(tbl) => {
                    let pick = if matches!(scenario, 1..=3) {
                        2
                    } else {
                        rng.random_range(0..6u8)
                    };
                    match pick {
                        0 => None,
                        1 => Some(PayloadPartUuid::from_bytes(rand_member_gpt_uuid(rng)).unwrap()),
                        _ => {
                            let valid_payloads: Vec<&gpt::GptPartition> = tbl
                                .partitions
                                .iter()
                                .filter(|p| {
                                    p.type_guid != FERRAID_META_TYPE_GUID_BYTES
                                        && p.type_guid != FERRAID_INTENT_TYPE_GUID_BYTES
                                        && !(role == MemberRole::Data
                                            && p.type_guid == gpt::FERRAID_PARITY_TYPE_GUID_BYTES)
                                })
                                .collect();
                            let chosen = if !valid_payloads.is_empty()
                                && (matches!(scenario, 1..=3) || rng.random_bool(0.75))
                            {
                                valid_payloads[rng.random_range(0..valid_payloads.len())]
                            } else {
                                &tbl.partitions[rng.random_range(0..tbl.partitions.len())]
                            };
                            Some(PayloadPartUuid::from_guid(chosen.part_uuid_guid()).unwrap())
                        }
                    }
                }
                None => {
                    if iter < 64 {
                        None
                    } else {
                        Some(PayloadPartUuid::from_bytes(rand_member_gpt_uuid(rng)).unwrap())
                    }
                }
            };

        let expected_meta_uuid = match initial_table.as_ref().filter(|t| !t.partitions.is_empty()) {
            Some(tbl) => {
                let metas = tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES);
                match scenario {
                    1 | 3 if !metas.is_empty() => {
                        let m = metas[rng.random_range(0..metas.len())];
                        Some(MetaPartUuid::from_guid(m.part_uuid_guid()).unwrap())
                    }
                    2 => None, // exercises ambiguous multi-meta rejection
                    _ => match rng.random_range(0..5u8) {
                        0 => None,
                        1 => Some(MetaPartUuid::from_bytes(rand_member_gpt_uuid(rng)).unwrap()),
                        2 if !metas.is_empty() => {
                            let m = metas[rng.random_range(0..metas.len())];
                            Some(MetaPartUuid::from_guid(m.part_uuid_guid()).unwrap())
                        }
                        3 => {
                            let any = &tbl.partitions[rng.random_range(0..tbl.partitions.len())];
                            Some(MetaPartUuid::from_guid(any.part_uuid_guid()).unwrap())
                        }
                        _ => metas
                            .first()
                            .map(|m| MetaPartUuid::from_guid(m.part_uuid_guid()).unwrap()),
                    },
                }
            }
            None => None,
        };

        let matched_payload_len = initial_table
            .as_ref()
            .and_then(|t| expected_payload_uuid.and_then(|pu| t.find_by_part_uuid(pu)))
            .map(|p| p.len_bytes(lbs));
        let required_len = match scenario {
            1 if mode == 3 => 1 << 20,
            1..=3 => matched_payload_len.unwrap_or(1 << 20),
            _ => match (matched_payload_len, rng.random_range(0..5u8)) {
                (Some(plen), 0 | 1) => plen,
                (Some(plen), 2) => plen.saturating_sub(lbs).max(4096).min(plen),
                (Some(plen), 3) => plen.saturating_add(4096),
                (_, 4) => dev_len + (1 << 20),
                _ => 1 << 20,
            },
        };
        let spec = SparePrepSpec {
            role,
            required_len,
            required_intent_len: 0,
            config_placement: if has_config {
                ConfigPlacement::OnDisk
            } else {
                ConfigPlacement::Host
            },
            has_config,
            has_disk_intent: false,
            self_replace,
            resuming,
            expected_payload_uuid,
            expected_meta_uuid,
            expected_intent_uuid: None,
            array_name: "fuzzspare".into(),
        };

        let reuse_oracle = if self_replace || resuming {
            expected_payload_uuid.and_then(|exp_pu| {
                let tbl = initial_table.as_ref()?;
                let p = tbl.find_by_part_uuid(exp_pu)?;
                if p.type_guid == FERRAID_META_TYPE_GUID_BYTES
                    || p.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
                    || (role == MemberRole::Data
                        && p.type_guid == gpt::FERRAID_PARITY_TYPE_GUID_BYTES)
                    || p.len_bytes(lbs) < required_len
                {
                    return None;
                }
                if !has_config {
                    return Some((p, None));
                }
                let mu = expected_meta_uuid?;
                let m = tbl
                    .find_by_part_uuid(mu)
                    .filter(|mp| mp.type_guid == FERRAID_META_TYPE_GUID_BYTES)?;
                (m.len_bytes(lbs) >= CONFIG_MIN_BYTES).then_some((p, Some(m)))
            })
        } else {
            None
        };

        let target = VerifiedTarget::for_existing_member(
            disk.path().to_path_buf(),
            open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
        )
        .unwrap();
        let backing_lbs = u64::from(target.backing().logical_bs()).max(512);
        let res = prepare_spare_disk(&target, &spec);

        if let Some((exp_p, exp_m)) = reuse_oracle {
            let layout = res.unwrap_or_else(|e| {
                panic!("seed={seed:#x} phase2 iter={iter}: expected reuse Ok: {e:#}")
            });
            match layout {
                PreparedSpareLayout::WholeDisk {
                    reused_existing,
                    part_uuid,
                    meta_part_uuid,
                    payload_start,
                    payload_len,
                    meta_range,
                    ..
                } => {
                    assert!(reused_existing);
                    assert_eq!(part_uuid.as_guid(), exp_p.part_uuid_guid());
                    assert_eq!(payload_start, exp_p.start_bytes(lbs));
                    assert_eq!(payload_len, exp_p.len_bytes(lbs));
                    assert_eq!(
                        meta_part_uuid.map(MetaPartUuid::as_guid),
                        exp_m.map(gpt::GptPartition::part_uuid_guid)
                    );
                    assert_eq!(
                        meta_range,
                        exp_m.map(|m| (m.start_bytes(lbs), m.len_bytes(lbs)))
                    );
                }
                PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
            }
            assert_eq!(
                read_all_disk_bytes(target.backing().as_file(), dev_len),
                disk_before,
                "seed={seed:#x} phase2 iter={iter}: reused spare mutated disk"
            );
            spare_reuse_ok[lbs_idx] += 1;
            if resuming {
                spare_resume_reuse_ok[lbs_idx] += 1;
            }
        } else if resuming {
            let Err(err) = res else {
                panic!("seed={seed:#x} phase2 iter={iter}: non-matching resume must fail closed");
            };
            assert!(
                format!("{err:#}").contains("refusing to reformat mid-rebuild"),
                "seed={seed:#x} phase2 iter={iter}: unexpected resume error: {err:#}"
            );
            assert_eq!(
                read_all_disk_bytes(target.backing().as_file(), dev_len),
                disk_before,
                "seed={seed:#x} phase2 iter={iter}: failed resume mutated disk"
            );
            spare_resume_rejected[lbs_idx] += 1;
            if initial_table.is_none() {
                spare_resume_no_gpt_rejected[lbs_idx] += 1;
            }
        } else if let Some(exp) =
            oracle_fresh_spare_plan(dev_len, backing_lbs, has_config, required_len)
        {
            let layout = res.unwrap_or_else(|e| {
                panic!("seed={seed:#x} phase2 iter={iter}: expected fresh format Ok: {e:#}")
            });
            match layout {
                PreparedSpareLayout::WholeDisk {
                    reused_existing,
                    part_uuid,
                    meta_part_uuid,
                    payload_start,
                    payload_len,
                    meta_range,
                    ..
                } => {
                    assert!(!reused_existing);
                    assert_eq!(payload_start, exp.payload_start);
                    assert_eq!(payload_len, exp.payload_len);
                    assert!(payload_len >= required_len);
                    assert_eq!(meta_range, exp.meta_range);
                    assert_eq!(meta_part_uuid.is_some(), has_config);

                    let fresh_tbl = gpt::read_gpt(target.backing().as_file(), dev_len, backing_lbs)
                        .unwrap()
                        .expect("freshly formatted GPT readable");
                    let p_entry = fresh_tbl
                        .find_by_part_uuid(part_uuid)
                        .expect("payload entry present");
                    let expected_type = match role {
                        MemberRole::Data => gpt::LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                        MemberRole::Parity => gpt::FERRAID_PARITY_TYPE_GUID_BYTES,
                    };
                    assert_eq!(p_entry.type_guid, expected_type);
                    if let Some(mu) = meta_part_uuid {
                        let m_entry = fresh_tbl.find_by_part_uuid(mu).expect("meta entry present");
                        assert_eq!(m_entry.type_guid, FERRAID_META_TYPE_GUID_BYTES);
                    }
                }
                PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
            }
            spare_fresh_ok[lbs_idx] += 1;
        } else {
            let Err(err) = res else {
                panic!(
                    "seed={seed:#x} phase2 iter={iter}: impossible fresh spare plan must fail closed"
                );
            };
            let msg = format!("{err:#}");
            assert!(
                msg.contains("too small"),
                "seed={seed:#x} phase2 iter={iter}: unexpected fresh-spare error: {msg}"
            );
            assert_eq!(
                read_all_disk_bytes(target.backing().as_file(), dev_len),
                disk_before,
                "seed={seed:#x} phase2 iter={iter}: failed fresh spare mutated disk"
            );
            spare_fresh_rejected[lbs_idx] += 1;
        }
    }

    for i in 0..2 {
        assert!(spare_reuse_ok[i] > 0 && spare_resume_reuse_ok[i] > 0);
        assert!(spare_resume_rejected[i] > 0 && spare_resume_no_gpt_rejected[i] > 0);
        assert!(spare_fresh_ok[i] > 0 && spare_fresh_rejected[i] > 0);
    }
}

#[test]
fn sim_member_format_adopt_and_prepare_spare() {
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    let seed = member_fuzz_seed();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    fuzz_adopt_member(seed, &mut rng);
    fuzz_prepare_spare_disk(seed, &mut rng);
}
