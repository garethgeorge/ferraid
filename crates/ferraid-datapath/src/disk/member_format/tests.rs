use super::gpt_member::read_member_gpt_table;
use super::*;
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::gpt::{
    self, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, generate_gpt_uuid,
    try_read_gpt_any_lbs, write_gpt_layout,
};
use crate::disk::preflight::{PreflightOpts, TargetRole, preflight_and_lock};
use crate::disk::preflight::{VerifiedTarget, probe_sealed_config_or_intent};
use crate::test_support::temp_disk;
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, MemberMeta, MemberState, PartUuid,
    PoolGuid, PoolName,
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
        &lock,
        MemberRole::Parity,
        false,
        true,
        DEFAULT_META_PARTITION_BYTES,
        "tank",
    )
    .unwrap();
    let res = commit_gpt_member(disk.path(), &lock, &plan).unwrap();
    drop(lock);
    assert!(res.has_config);
    let meta_pu = res.meta_part_uuid.expect("metadata partition UUID");

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("tank").unwrap(),
        granule_size: 4096,
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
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
        lineage: Vec::new(),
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
    assert_eq!(layout.partition_count, 2);
    assert!(layout.payload_is_ferraid_parity);
    assert_eq!(layout.payload_part_uuid, res.part_uuid);
    assert_eq!(layout.meta_start, res.meta_start);
    assert_eq!(layout.meta_len, res.meta_len);
    assert_eq!(layout.meta_part_uuid, Some(meta_pu));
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
        let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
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
        let err = probe_zero_touch_member(disk.path(), &lock).unwrap_err();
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
        let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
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
        let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
        assert_eq!(
            probed.part_uuid.as_guid(),
            gpt::gpt_bytes_to_guid(&data_uuid)
        );
    }
}

#[test]
fn plan_and_commit_adopt_data_in_slot_3_appends_meta_with_exact_guids() {
    use crate::disk::gpt::{
        BIOS_BOOT_TYPE_GUID_BYTES, EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition,
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
    };

    let dev_len = 16u64 << 20;
    let lbs = 512u64;

    // Case 1: slots 1 & 2 occupied by ESP + BIOS Boot, data in slot 3 -> meta appended into slot 4.
    // Case 2: slots 1 & 2 free, data in slot 3 -> meta appended into free slot 1.
    for occupy_1_2 in [true, false] {
        let disk = temp_disk(dev_len);
        let data_uuid = generate_gpt_uuid().unwrap();
        let data_part_uuid = PartUuid::try_new(gpt::gpt_bytes_to_guid(&data_uuid)).unwrap();
        let mut specs = Vec::new();
        if occupy_1_2 {
            specs.push(GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "esp".into(),
            });
            specs.push(GptPartition {
                part_num: 2,
                type_guid: BIOS_BOOT_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (2 << 20) / lbs,
                last_lba: (3 << 20) / lbs - 1,
                attributes: 0,
                name: "bios".into(),
            });
        }
        specs.push(GptPartition {
            part_num: 3,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: data_uuid,
            first_lba: (3 << 20) / lbs,
            last_lba: (11 << 20) / lbs - 1,
            attributes: 0,
            name: "data-slot3".into(),
        });
        let orig_disk_guid = generate_gpt_uuid().unwrap();
        write_gpt_layout(disk.as_file(), dev_len, lbs, orig_disk_guid, &specs).unwrap();

        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let plan = plan_gpt_member(
            disk.path(),
            &lock,
            MemberRole::Data,
            true,
            true,
            0,
            "adoptpool",
        )
        .unwrap();
        assert_eq!(plan.payload_part_uuid.as_guid(), data_part_uuid.as_guid());
        let planned_meta_uuid = plan.meta_part_uuid.expect("planned meta UUID");

        let fmt = commit_gpt_member(disk.path(), &lock, &plan).unwrap();
        drop(lock);
        assert_eq!(fmt.part_uuid.as_guid(), data_part_uuid.as_guid());
        assert_eq!(fmt.meta_part_uuid, Some(planned_meta_uuid));
        assert_eq!(fmt.payload_start, 3 << 20);
        assert_eq!(fmt.payload_len, 8 << 20);
        assert!(fmt.meta_slice.is_some());

        // Verify on-disk GPT carries exact GUIDs and preserved slot 3 + expected meta slot.
        let tbl = read_member_gpt_table(disk.path()).unwrap().unwrap();
        assert_eq!(tbl.disk_guid, orig_disk_guid);
        let on_disk_payload = tbl.find_by_part_uuid(data_part_uuid).unwrap();
        assert_eq!(on_disk_payload.part_num, 3);
        let on_disk_meta = tbl.find_by_part_uuid(planned_meta_uuid).unwrap();
        assert_eq!(on_disk_meta.part_num, if occupy_1_2 { 4 } else { 1 });

        // Write ArrayMeta referencing exact GUIDs into the meta slice and verify readback.
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(generate_guid().unwrap()).unwrap(),
            array_name: PoolName::new("adoptpool").unwrap(),
            granule_size: 4096,
            region_size: REGION,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    fmt.part_uuid,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    fmt.usable_bytes,
                    fmt.meta_part_uuid,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::from_bytes([0x55; 16]).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    fmt.usable_bytes,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        smol::block_on(ConfigMirror::format(
            vec![(fmt.meta_slice.unwrap(), ReplicaId::Disk(planned_meta_uuid))],
            meta,
        ))
        .unwrap();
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

    // Populate granules 0..start_granule (first 64 KiB of slot 3 payload)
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
        has_config: true,
        reserve_tail_bytes: DEFAULT_META_PARTITION_BYTES,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: Some(
            PayloadPartUuid::from_guid(resumed_payload_uuid.as_guid()).unwrap(),
        ),
        expected_meta_uuid: Some(MetaPartUuid::from_guid(resumed_meta_uuid.as_guid()).unwrap()),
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

    // Primary GPT sectors and granules 0..start_granule must be byte-for-byte untouched!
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
        "granules 0..start_granule must stay untouched"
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
        has_config: true,
        required_len: 1 << 20,
        reserve_tail_bytes: 0,
        self_replace: false,
        resuming: true,
        expected_payload_uuid: None,
        expected_meta_uuid: None,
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
        target.backing(),
        MemberRole::Data,
        false,
        true,
        DEFAULT_META_PARTITION_BYTES,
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
        has_config: true,
        reserve_tail_bytes: DEFAULT_META_PARTITION_BYTES,
        self_replace: false,
        resuming: false,
        expected_payload_uuid: None,
        expected_meta_uuid: None,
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
fn f1_wipe_member_slices_locked_isolates_shared_disk_siblings_and_clears_unowned_pool_headers() {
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
        config_placement: ConfigPlacement::All,
        array_guid: pool,
        array_name: PoolName::new("shared").unwrap(),
        granule_size: 4096,
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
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
        lineage: Vec::new(),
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
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 1 << 20, 1 << 20).is_none(),
        "target_meta_pu must be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20).is_some(),
        "active sibling intent on shared disk must NOT be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20).is_some(),
        "foreign pool intent on shared disk must NOT be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20).is_some(),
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
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20).is_none(),
        "stale unowned pool_a header must be wiped when allow_unowned_pool_headers=true"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20).is_some(),
        "kept active_intent_pu must NEVER be wiped"
    );
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20).is_some(),
        "foreign pool_b header must NEVER be wiped"
    );
}

#[test]
fn f27_commit_gpt_member_rejects_mismatched_backing_device_key_or_length() {
    let disk_a = temp_disk(16 << 20);
    let disk_b = temp_disk(16 << 20);
    let lock_a = open_exclusive_backing::<ReadWrite>(disk_a.path()).unwrap();
    let lock_b = open_exclusive_backing::<ReadWrite>(disk_b.path()).unwrap();

    let plan = plan_gpt_member(
        disk_a.path(),
        &lock_a,
        MemberRole::Data,
        false,
        true,
        DEFAULT_META_PARTITION_BYTES,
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
        config_placement: ConfigPlacement::All,
        array_guid: pool_a,
        array_name: PoolName::new("rawwipe").unwrap(),
        granule_size: 4096,
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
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
        lineage: Vec::new(),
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
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20).is_some(),
        "raw container must stay untouched when allow_unowned_pool_headers=false"
    );

    let allowed_scope = WipeScope {
        allow_unowned_pool_headers: true,
        ..disallowed_scope
    };
    assert!(wipe_member_slices_locked(&backing, &allowed_scope).unwrap());
    assert!(
        probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20).is_none(),
        "raw container matching array_guid must be wiped when allow_unowned_pool_headers=true"
    );
}

#[test]
fn partition_spare_refuses_config_even_on_self_replace() {
    let p = std::path::Path::new("/dev/nvme0n1p3");
    assert!(super::spare::validate_partition_spare_spec(p, false).is_ok());
    let err = super::spare::validate_partition_spare_spec(p, true).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("kernel partition node"), "unexpected: {msg}");
    assert!(msg.contains("--config-placement host"), "unexpected: {msg}");
}
