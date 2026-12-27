use super::backing_store::{BackingStore, is_kernel_ebusy, is_lock_contention};
use super::phase1::check_phase_drift;
use super::resume::{ClaimedDeviceSet, collect_resume_candidates_with_claimed};
use super::*;
use crate::disk::device::{AccessMode, BackingOpenError, DeviceKey, device_key_for};
use crate::disk::gpt::{
    EFI_SYSTEM_TYPE_GUID_BYTES, FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID,
    FERRAID_META_TYPE_GUID_BYTES, gpt_bytes_to_guid,
};
use crate::disk::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
use crate::disk::host_config::host_config_path;
use crate::disk::host_config::{CONFIG_IMG_FILENAME, create_or_ensure_config_img};
use crate::disk::probe::{ProbeOptions, ProbedDisk, ProbedSlice, SliceOrigin};
use crate::io::uring_dev::UringReactor;
use crate::test_support::{make_sparse, tempdir};
use ferraid_core::config_store::{CommitPhase, ReplicaId};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName};
use ferraid_core::meta::{MemberRole, MemberState, MetaPartUuid, PartUuid, PoolGuid};
use ferraid_core::parity::{DataSlot, ParityKind};
use std::fs::OpenOptions;
use std::path::Path;
use std::rc::Rc;

fn guid(seed: u8) -> Guid {
    let mut b = [0u8; 16];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = seed.wrapping_mul(37).wrapping_add(i as u8);
    }
    Guid(b)
}

fn write_member_gpt(
    path: &Path,
    role: MemberRole,
    label: &str,
    pool_name: &str,
    has_cfg: bool,
) -> (Guid, Guid, u64, Option<(PathBuf, u64, u64)>) {
    let disk_len: u64 = 20 << 20;
    let lbs: u64 = 512;
    make_sparse(path, disk_len);
    let planned = plan_member_gpt(disk_len, lbs, role, label, pool_name, has_cfg, 0).unwrap();
    let pu = planned.payload.part_uuid_guid();
    let p1_len = planned.payload.len_bytes(lbs);
    let (mu, p2_coord) = match planned.meta {
        Some(ref meta) => (
            meta.part_uuid_guid(),
            Some((
                path.to_path_buf(),
                meta.start_bytes(lbs),
                meta.len_bytes(lbs),
            )),
        ),
        None => (Guid::ZERO, None),
    };
    let parts = planned.partitions();
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    write_gpt_layout(&f, disk_len, lbs, generate_gpt_uuid().unwrap(), &parts).unwrap();
    (pu, mu, p1_len, p2_coord)
}

fn format_gpt_pool_fixture(
    name: &str,
    data_paths: &[PathBuf],
    parity_path: &Path,
    host_dirs: &[PathBuf],
    placement: ConfigPlacement,
) -> (Guid, Vec<Guid>, Guid) {
    let pool_guid = guid(name.bytes().fold(1u8, |a, b| a.wrapping_add(b)));
    let p_has_cfg = placement != ConfigPlacement::Host;
    let d_has_cfg = placement == ConfigPlacement::All;

    let mut data_pus = Vec::new();
    let mut members = Vec::new();
    let mut p2_slices = Vec::new();

    for (i, path) in data_paths.iter().enumerate() {
        let label = format!("data-{i}");
        let (pu, mu, p1_len, p2) =
            write_member_gpt(path, MemberRole::Data, &label, name, d_has_cfg);
        data_pus.push(pu);
        if let Some(c) = p2 {
            p2_slices.push(c);
        }
        members.push(MemberMeta::new_data(
            PayloadPartUuid::try_from(pu).unwrap(),
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            align_down(p1_len, 4096),
            MetaPartUuid::try_new(mu),
        ));
    }

    let (p_pu, p_mu, p_len, p2) =
        write_member_gpt(parity_path, MemberRole::Parity, "parity-0", name, p_has_cfg);
    if let Some(c) = p2 {
        p2_slices.push(c);
    }
    members.push(MemberMeta::new_parity(
        PayloadPartUuid::try_from(p_pu).unwrap(),
        ParityKind::P,
        MemberState::Ok,
        align_down(p_len, 4096),
        0,
        MetaPartUuid::try_new(p_mu),
        None,
    ));

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: placement,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        granule_size: 4096,
        region_size: 1 << 20,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members,
        lineage: Vec::new(),
    };

    let mut mirror_inputs = Vec::new();
    for (p, off, len) in p2_slices {
        let layout = crate::disk::member_format::find_member_gpt_layout(&p)
            .unwrap()
            .unwrap();
        let meta_uuid = layout.meta_part_uuid.unwrap();
        let dev = FileDev::open(&p, true).unwrap().slice(off, len).unwrap();
        mirror_inputs.push((dev, ReplicaId::Disk(meta_uuid)));
    }
    for (h_idx, dir) in host_dirs.iter().enumerate() {
        let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();
        mirror_inputs.push((FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(h_idx)));
    }
    smol::block_on(ConfigMirror::format(mirror_inputs, meta)).unwrap();

    (pool_guid, data_pus, p_pu)
}

#[test]
fn assemble_for_daemon_handles_absent_slots_and_equal_host_dirs() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let d1 = tmp.path().join("d1.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");
    let host_b = tmp.path().join("host-b");

    let (pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
        "tank",
        &[d0.clone(), d1.clone()],
        &p0,
        &[host_a.clone(), host_b.clone()],
        ConfigPlacement::All,
    );

    // Make host_a (index 0!) inaccessible by turning its path into a regular file.
    let bad_host = tmp.path().join("not-a-dir");
    std::fs::write(&bad_host, b"blocker").unwrap();

    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut opts = OpenPoolOptions::for_pool("tank");
    opts.host_config_dirs = vec![bad_host, host_b.clone()];
    opts.allow_degraded = true;

    // Omit d1: must assemble with d1 as dev: None, absent_ok: true,
    // and still succeed even though index-0 host dir failed!
    let asm = assemble_for_daemon(&[d0, p0], &opts, &reactor).unwrap();
    assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(asm.locality, PoolLocality::Local);
    assert!(asm.data[0].dev.is_some());
    assert!(asm.data[1].dev.is_none());
    assert!(asm.data[1].absent_ok);
    assert!(asm.parity[0].dev.is_some());
    assert_eq!(
        asm.host_paths,
        vec![host_config_path(&host_b.join(pool_guid.to_hex()))]
    );
    // Host ordinal must stay 1 (NOT renumbered to 0) when dir 0 was skipped.
    let host_ids: Vec<ReplicaId> = asm
        .mirror
        .replicas()
        .map(|(_, id)| id)
        .filter(|id| id.is_host())
        .collect();
    assert_eq!(host_ids, vec![ReplicaId::Host(1)]);
}

#[test]
fn host_config_symlink_alias_is_deduplicated_by_device_key() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_real = tmp.path().join("host-real");
    let host_alias = tmp.path().join("host-alias");
    let bad_host = tmp.path().join("not-a-dir");
    std::fs::write(&bad_host, b"blocker").unwrap();

    let (pool_guid, _, _) = format_gpt_pool_fixture(
        "alias-pool",
        std::slice::from_ref(&d0),
        &p0,
        std::slice::from_ref(&host_real),
        ConfigPlacement::Host,
    );
    std::os::unix::fs::symlink(&host_real, &host_alias).unwrap();

    let mut opts = OpenPoolOptions::for_pool("alias-pool");
    opts.host_config_dirs = vec![bad_host, host_real.clone(), host_alias];
    opts.auto_scan_when_empty = false;
    let off = open_offline_pool(&[d0, p0], &opts).unwrap();
    assert_eq!(off.meta.array_guid.as_guid(), pool_guid);
    let host_ids: Vec<ReplicaId> = off
        .mirror
        .replicas()
        .map(|(_, id)| id)
        .filter(|id| id.is_host())
        .collect();
    assert_eq!(host_ids, vec![ReplicaId::Host(1)]);
}

#[test]
fn open_offline_pool_separates_payload_and_meta_and_rejects_foreign() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");
    let host_empty = tmp.path().join("host-empty");

    let (pool_guid, data_pus, p_pu) = format_gpt_pool_fixture(
        "vault",
        std::slice::from_ref(&d0),
        &p0,
        std::slice::from_ref(&host_a),
        ConfigPlacement::Parity,
    );

    // Foreign rejection when host_empty has no config.img.
    let mut foreign_opts = OpenPoolOptions::for_pool("vault");
    foreign_opts.host_config_dirs = vec![host_empty];
    foreign_opts.allow_foreign = false;
    let foreign_err = open_offline_pool(&[d0.clone(), p0.clone()], &foreign_opts)
        .err()
        .expect("foreign pool must be rejected");
    assert!(matches!(
        foreign_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::ForeignPool { pool_guid: g, .. }) if *g == pool_guid
    ));
    assert_eq!(
        foreign_err
            .downcast_ref::<AssembleError>()
            .unwrap()
            .conflict_reason(),
        Some(ConflictReason::ForeignPoolNotImported { pool_guid })
    );

    // Offline open with allow_degraded works and separates payload/meta cleanly.
    let mut opts = OpenPoolOptions::for_pool("vault");
    opts.host_config_dirs = vec![host_a];
    opts.allow_degraded = true;
    opts.auto_scan_when_empty = false;
    let off = open_offline_pool(&[d0, p0], &opts).unwrap();
    assert_eq!(off.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(off.locality, PoolLocality::Local);
    let d_off = off.disks.get(&data_pus[0]).unwrap();
    assert!(d_off.dev.is_some());
    assert!(d_off.meta_dev.is_none());
    let p_off = off.disks.get(&p_pu).unwrap();
    assert!(p_off.dev.is_some());
    assert!(p_off.meta_dev.is_some());
}

#[test]
fn backing_store_refuses_upgrading_cached_ro_handle_to_rw() {
    let tmp = tempdir();
    let path = tmp.path().join("disk.img");
    let f = std::fs::File::create(&path).unwrap();
    f.set_len(16 * 1024).unwrap();
    let md = f.metadata().unwrap();
    drop(f);
    let (key, _, _) = device_key_for(&md).unwrap();

    let mut store = BackingStore::new();
    // First open cached as ReadOnly.
    let (_ro_dev, len) = store
        .open_file_dev(key, &path, AccessMode::ReadOnly, true)
        .unwrap();
    assert_eq!(len, 16 * 1024);

    // Second ReadOnly request reuses the cached handle cleanly with the same length.
    let (_ro_dev2, len2) = store
        .open_file_dev(key, &path, AccessMode::ReadOnly, true)
        .unwrap();
    assert_eq!(len2, 16 * 1024);

    // Requesting ReadWrite for the same cached ReadOnly key MUST fail with
    // AssembleError::InvalidMemberBacking rather than returning a read-only fd.
    let err = store
        .open_file_dev(key, &path, AccessMode::ReadWrite, true)
        .err()
        .expect("cached Ro handle must not satisfy Rw request");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::InvalidMemberBacking { detail }) if detail.contains("read-only")
        ),
        "unexpected error: {err:#}"
    );
}

#[test]
fn stale_locked_p2_spare_does_not_block_daemon_or_offline_assembly() {
    use crate::disk::device::{ReadWrite, open_exclusive_backing};

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let stale_d0 = tmp.path().join("stale_d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");
    let host_b = tmp.path().join("host-b");

    // Format initial pool with stale_d0 + p0 at seqno 1.
    let (pool_guid, stale_pus, p_pu) = format_gpt_pool_fixture(
        "twophase",
        std::slice::from_ref(&stale_d0),
        &p0,
        std::slice::from_ref(&host_a),
        ConfigPlacement::All,
    );
    // Format a replacement d0 disk and advance active replicas (d0, p0, host_a)
    // to seqno 2 so `stale_d0` carries a valid seqno-1 P2 for the same pool
    // that is no longer referenced in active `ArrayMeta`!
    let (d0_pu, d0_mu, d0_len, d0_p2) =
        write_member_gpt(&d0, MemberRole::Data, "data-0", "twophase", true);
    let (_, d0_p2_off, d0_p2_len) = d0_p2.unwrap();
    let p0_layout = crate::disk::member_format::find_member_gpt_layout(&p0)
        .unwrap()
        .unwrap();
    let p0_meta_pu = p0_layout.meta_part_uuid.unwrap();
    let d0_meta_pu = MetaPartUuid::try_from(d0_mu).unwrap();
    let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));

    let mut mirror = smol::block_on(ConfigMirror::read_agree(
        vec![
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p0_layout.meta_start.unwrap(), p0_layout.meta_len.unwrap())
                    .unwrap(),
                ReplicaId::Disk(p0_meta_pu),
            ),
            (FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0)),
        ],
        Some(&PoolGuid::try_from(pool_guid).unwrap()),
    ))
    .unwrap();
    mirror.push_replica(
        FileDev::open(&d0, true)
            .unwrap()
            .slice(d0_p2_off, d0_p2_len)
            .unwrap(),
        ReplicaId::Disk(d0_meta_pu),
    );
    smol::block_on(mirror.update(|m| {
        let dm = m
            .members
            .iter_mut()
            .find(|mm| mm.part_uuid.as_guid() == stale_pus[0])
            .unwrap();
        dm.part_uuid = PayloadPartUuid::try_from(d0_pu).unwrap();
        dm.meta_part_uuid = Some(d0_meta_pu);
        dm.usable_bytes = align_down(d0_len, 4096);
    }))
    .unwrap();
    let active_meta = mirror.current();
    let active_seqno = mirror.seqno();
    drop(mirror);

    // Hold an exclusive RW flock on `stale_d0` simulating another process!
    let held_stale_lock = open_exclusive_backing::<ReadWrite>(&stale_d0).unwrap();

    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut opts = OpenPoolOptions::for_pool("twophase");
    opts.host_config_dirs = vec![host_a.clone(), host_b.clone()];
    opts.auto_scan_when_empty = false;

    // Phase 1 read-only open MUST NOT create missing host_b/config.img!
    let mut ro_opts = opts.clone();
    ro_opts.read_only = true;
    let ro_off = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &ro_opts)
        .expect("read-only offline open must ignore locked stale P2 spare");
    assert_eq!(ro_off.seqno, active_seqno);
    assert!(
        !host_config_path(&host_b.join(pool_guid.to_hex())).exists(),
        "read-only assembly must never create missing host config.img"
    );
    drop(ro_off);

    // Daemon assembly succeeds even while stale_d0 is flock-locked!
    let asm = assemble_for_daemon(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts, &reactor)
        .expect("assemble_for_daemon must succeed while stale P2 spare is locked");
    assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(asm.data[0].member.part_uuid.as_guid(), d0_pu);
    assert_eq!(asm.parity[0].member.part_uuid.as_guid(), p_pu);
    // Phase 2 (RW) created host_b/config.img only after Phase 1 succeeded.
    assert!(host_config_path(&host_b.join(pool_guid.to_hex())).exists());
    drop(asm);

    // Offline RW open also succeeds while stale_d0 is locked...
    let off = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts)
        .expect("open_offline_pool must succeed while stale P2 spare is locked");
    assert_eq!(off.seqno, active_seqno);
    drop(off);

    // ...and even when stale_d0 is unlocked, open_offline_pool MUST NOT lock it!
    drop(held_stale_lock);
    let off2 = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts).unwrap();
    assert!(
        open_exclusive_backing::<ReadWrite>(&stale_d0).is_ok(),
        "stale/ejected spare must remain unlocked after open_offline_pool"
    );
    drop(off2);

    // Concurrent config drift between Phase 1 and Phase 2 is rejected.
    let drift_err =
        check_phase_drift(active_seqno, &active_meta, active_seqno + 1, &active_meta).unwrap_err();
    assert!(matches!(
        drift_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::ConfigDrift { .. })
    ));

    // Active member flock contention surfaces typed AssembleError::LockContention
    // with BackingOpenError::FlockContention preserved as source.
    let _active_lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
    let busy_err = open_offline_pool(&[d0, p0], &opts)
        .err()
        .expect("locked active member must fail with LockContention");
    assert!(matches!(
        busy_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::LockContention(
            BackingOpenError::FlockContention { .. }
        ))
    ));
    assert!(is_lock_contention(&busy_err));
    assert!(!is_kernel_ebusy(&busy_err));
}

#[test]
fn open_offline_pool_detects_real_concurrent_config_drift_between_phases() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");

    let (pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
        "drift2p",
        std::slice::from_ref(&d0),
        &p0,
        std::slice::from_ref(&host_a),
        ConfigPlacement::All,
    );
    let d0_layout = crate::disk::member_format::find_member_gpt_layout(&d0)
        .unwrap()
        .unwrap();
    let p0_layout = crate::disk::member_format::find_member_gpt_layout(&p0)
        .unwrap()
        .unwrap();
    let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));

    struct ClearHookGuard;
    impl Drop for ClearHookGuard {
        fn drop(&mut self) {
            PHASE1_AFTER_HOOK.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }
    let _guard = ClearHookGuard;

    let d0_hook = d0.clone();
    let p0_hook = p0.clone();
    let cfg_a_hook = cfg_a.clone();
    PHASE1_AFTER_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let mut mirror = smol::block_on(ConfigMirror::read_agree(
                vec![
                    (
                        FileDev::open(&d0_hook, true)
                            .unwrap()
                            .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
                            .unwrap(),
                        ReplicaId::Disk(d0_layout.meta_part_uuid.unwrap()),
                    ),
                    (
                        FileDev::open(&p0_hook, true)
                            .unwrap()
                            .slice(p0_layout.meta_start.unwrap(), p0_layout.meta_len.unwrap())
                            .unwrap(),
                        ReplicaId::Disk(p0_layout.meta_part_uuid.unwrap()),
                    ),
                    (
                        FileDev::open(&cfg_a_hook, true).unwrap(),
                        ReplicaId::Host(0),
                    ),
                ],
                Some(&PoolGuid::try_from(pool_guid).unwrap()),
            ))
            .unwrap();
            assert_eq!(mirror.seqno(), 1);
            smol::block_on(mirror.update(|m| {
                m.region_size = 2 << 20;
            }))
            .unwrap();
            assert_eq!(mirror.seqno(), 2);
        }));
    });

    let mut opts = OpenPoolOptions::for_pool("drift2p");
    opts.host_config_dirs = vec![host_a];
    opts.auto_scan_when_empty = false;

    let err = open_offline_pool(&[d0, p0], &opts)
        .err()
        .expect("concurrent seqno advance between Phase 1 and Phase 2 must fail");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::ConfigDrift {
                phase1_seqno: 1,
                phase2_seqno: 2,
                ..
            })
        ),
        "expected ConfigDrift(1 -> 2), got: {err:#}"
    );
}

#[test]
fn claimed_device_set_excludes_parent_whole_disk_of_active_partition_leaves() {
    let tmp = tempdir();
    let sysfs = tmp.path().join("sys");

    // Synthetic sysfs tree: sda (8:0) with children sda1 (8:1) & sda2 (8:2),
    // plus unrelated whole disk sdb (8:16).
    let sda = sysfs.join("devices/block/sda");
    let sda1 = sda.join("sda1");
    let sda2 = sda.join("sda2");
    let sdb = sysfs.join("devices/block/sdb");
    for dir in [&sda, &sda1, &sda2, &sdb] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(sda.join("dev"), "8:0\n").unwrap();
    std::fs::write(sda1.join("dev"), "8:1\n").unwrap();
    std::fs::write(sda1.join("partition"), "1\n").unwrap();
    std::fs::write(sda2.join("dev"), "8:2\n").unwrap();
    std::fs::write(sda2.join("partition"), "2\n").unwrap();
    std::fs::write(sdb.join("dev"), "8:16\n").unwrap();

    let dev_block = sysfs.join("dev/block");
    std::fs::create_dir_all(&dev_block).unwrap();
    std::os::unix::fs::symlink(&sda, dev_block.join("8:0")).unwrap();
    std::os::unix::fs::symlink(&sda1, dev_block.join("8:1")).unwrap();
    std::os::unix::fs::symlink(&sda2, dev_block.join("8:2")).unwrap();
    std::os::unix::fs::symlink(&sdb, dev_block.join("8:16")).unwrap();

    // Active partition-leaf member sda1 (8:1) + sibling meta leaf sda2 (8:2).
    let mut claimed = ClaimedDeviceSet::default();
    claimed.claim_device_key_in(&sysfs, DeviceKey::Block(8, 1));
    claimed.claim_device_key_in(&sysfs, DeviceKey::Block(8, 2));

    let sda1_pu = guid(0x11);
    let sdb1_pu = guid(0x22);
    let disks = vec![
        ProbedDisk {
            key: DeviceKey::Block(8, 0),
            path: PathBuf::from("/dev/sda"),
            dev_num: (8, 0),
            parent_dev_num: None,
            dev_len_bytes: 20 << 20,
            logical_bs: 512,
            is_block: true,
            is_partition: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
                origin: SliceOrigin::GptVirtual,
                path: PathBuf::from("/dev/sda"),
                slice_off: 1 << 20,
                slice_len: 16 << 20,
                part_uuid: Some(sda1_pu),
                gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                disk_guid: None,
            }],
            config_slices: Vec::new(),
        },
        ProbedDisk {
            key: DeviceKey::Block(8, 1),
            path: PathBuf::from("/dev/sda1"),
            dev_num: (8, 1),
            parent_dev_num: Some((8, 0)),
            dev_len_bytes: 16 << 20,
            logical_bs: 512,
            is_block: true,
            is_partition: true,
            disk_guid: None,
            slices: vec![ProbedSlice {
                origin: SliceOrigin::KernelPartitionLeaf,
                path: PathBuf::from("/dev/sda1"),
                slice_off: 0,
                slice_len: 16 << 20,
                part_uuid: Some(sda1_pu),
                gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                disk_guid: None,
            }],
            config_slices: Vec::new(),
        },
        ProbedDisk {
            key: DeviceKey::Block(8, 16),
            path: PathBuf::from("/dev/sdb"),
            dev_num: (8, 16),
            parent_dev_num: None,
            dev_len_bytes: 20 << 20,
            logical_bs: 512,
            is_block: true,
            is_partition: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
                origin: SliceOrigin::GptVirtual,
                path: PathBuf::from("/dev/sdb"),
                slice_off: 1 << 20,
                slice_len: 16 << 20,
                part_uuid: Some(sdb1_pu),
                gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                disk_guid: None,
            }],
            config_slices: Vec::new(),
        },
    ];

    let cands = collect_resume_candidates_with_claimed(&claimed, &disks);
    assert!(
        !cands.iter().any(|c| c.spare_path == Path::new("/dev/sda")),
        "parent whole disk /dev/sda MUST be excluded when /dev/sda1 & /dev/sda2 are active: {cands:?}"
    );
    assert!(
        !cands.iter().any(|c| c.spare_path == Path::new("/dev/sda1")),
        "active partition leaf /dev/sda1 must be excluded: {cands:?}"
    );
    assert_eq!(
        cands,
        vec![ResumeCandidate {
            spare_path: PathBuf::from("/dev/sdb"),
            part_uuid: Some(sdb1_pu),
            meta_part_uuid: None,
        }]
    );
}

#[test]
fn collect_resume_candidates_emits_slot2_payload_and_skips_esp() {
    use crate::disk::gpt::{GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES};
    use crate::disk::probe::probe_disks;

    let tmp = tempdir();
    let spare_a = tmp.path().join("spare_esp_slot1.img");
    let spare_b = tmp.path().join("spare_two_data.img");
    let dev_len = 20u64 << 20;
    let lbs = 512u64;
    make_sparse(&spare_a, dev_len);
    make_sparse(&spare_b, dev_len);

    // Spare A: ESP in slot 1 + resumed spare payload in slot 2 + meta in slot 3.
    let esp_raw = generate_gpt_uuid().unwrap();
    let resumed_raw = generate_gpt_uuid().unwrap();
    let meta_raw = generate_gpt_uuid().unwrap();
    let esp_guid = gpt_bytes_to_guid(&esp_raw);
    let resumed_guid = gpt_bytes_to_guid(&resumed_raw);
    let meta_guid = gpt_bytes_to_guid(&meta_raw);
    let specs_a = vec![
        GptPartition {
            part_num: 1,
            type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
            part_uuid: esp_raw,
            first_lba: (1 << 20) / lbs,
            last_lba: (2 << 20) / lbs - 1,
            attributes: 0,
            name: "esp".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: resumed_raw,
            first_lba: (2 << 20) / lbs,
            last_lba: (12 << 20) / lbs - 1,
            attributes: 0,
            name: "resumed-payload".into(),
        },
        GptPartition {
            part_num: 3,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: meta_raw,
            first_lba: (12 << 20) / lbs,
            last_lba: (13 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-meta".into(),
        },
    ];
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spare_a)
            .unwrap();
        write_gpt_layout(&f, dev_len, lbs, generate_gpt_uuid().unwrap(), &specs_a).unwrap();
    }

    // Spare B: two Linux data partitions (slot 1 and slot 2) -> both emitted.
    let data1_raw = generate_gpt_uuid().unwrap();
    let data2_raw = generate_gpt_uuid().unwrap();
    let data1_guid = gpt_bytes_to_guid(&data1_raw);
    let data2_guid = gpt_bytes_to_guid(&data2_raw);
    let specs_b = vec![
        GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: data1_raw,
            first_lba: (1 << 20) / lbs,
            last_lba: (6 << 20) / lbs - 1,
            attributes: 0,
            name: "other-data".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: data2_raw,
            first_lba: (6 << 20) / lbs,
            last_lba: (12 << 20) / lbs - 1,
            attributes: 0,
            name: "resumed-data-slot2".into(),
        },
    ];
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spare_b)
            .unwrap();
        write_gpt_layout(&f, dev_len, lbs, generate_gpt_uuid().unwrap(), &specs_b).unwrap();
    }

    let probed = probe_disks(
        &[spare_a.clone(), spare_b.clone()],
        &ProbeOptions::default(),
    )
    .unwrap();
    let cands = collect_resume_candidates_with_claimed(&ClaimedDeviceSet::default(), &probed);

    assert!(
        !cands.iter().any(|c| c.part_uuid == Some(esp_guid)),
        "ESP in slot 1 must NEVER be emitted as a resume candidate: {cands:?}"
    );
    assert!(
        cands.iter().any(|c| c.spare_path == spare_a
            && c.part_uuid == Some(resumed_guid)
            && c.meta_part_uuid == Some(meta_guid)),
        "resumed payload in slot 2 must be emitted with slot-3 meta UUID: {cands:?}"
    );
    assert!(
        cands
            .iter()
            .any(|c| c.spare_path == spare_b && c.part_uuid == Some(data1_guid)),
        "multi-slice spare must emit slot 1 payload: {cands:?}"
    );
    assert!(
        cands
            .iter()
            .any(|c| c.spare_path == spare_b && c.part_uuid == Some(data2_guid)),
        "multi-slice spare must emit slot 2 payload without .find() truncation: {cands:?}"
    );
}

#[test]
fn phase1_excludes_forked_stale_spare_and_preserves_torn_tentative_discard() {
    use crate::disk::gpt::DEFAULT_META_PARTITION_BYTES;
    use crate::disk::member_format::{
        commit_gpt_member, find_member_gpt_layout, placement_tail_policy, plan_gpt_member,
    };
    use ferraid_core::blockdev::AlignedBuf;
    use ferraid_core::format::config_page::ConfigPage;
    use ferraid_core::format::sealed::PAGE_SIZE;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    // Part A: A forked stale/ejected spare carrying the same `array_guid`
    // at seqno 2 with a conflicting document/lineage must NOT poison Phase 1
    // `read_agree` or block assembly of the active pool.
    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let stale = dir.path().join("stale_fork.img");
    let host_dir = dir.path().join("pools");
    std::fs::create_dir_all(&host_dir).unwrap();
    for p in [&d0, &p0, &stale] {
        let f = std::fs::File::create(p).unwrap();
        f.set_len(16 << 20).unwrap();
    }

    let format_disk = |path: &Path, role: MemberRole| {
        let b = crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(path)
            .unwrap();
        let (has_c, res) = placement_tail_policy(ConfigPlacement::All, role);
        let plan =
            plan_gpt_member(path, b.as_backing_ref(), role, false, has_c, res, "f3pool").unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = format_disk(&d0, MemberRole::Data);
    let fmt_p0 = format_disk(&p0, MemberRole::Parity);
    let fmt_stale = format_disk(&stale, MemberRole::Data);

    let array_guid = PoolGuid::from_bytes([0xF3; 16]).unwrap();
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let doc1 = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid,
        array_name: PoolName::new("f3pool").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                fmt_d0.part_uuid,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable,
                fmt_d0.meta_part_uuid,
            ),
            MemberMeta::new_parity(
                fmt_p0.part_uuid,
                ParityKind::P,
                MemberState::Ok,
                usable,
                0,
                fmt_p0.meta_part_uuid,
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    let cfg_path = host_dir.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_path).unwrap();

    let m_d0 = fmt_d0.meta_part_uuid.unwrap();
    let m_p0 = fmt_p0.meta_part_uuid.unwrap();
    let m_stale = fmt_stale.meta_part_uuid.unwrap();

    let mut mirror = smol::block_on(ConfigMirror::format(
        vec![
            (fmt_d0.meta_slice.unwrap(), ReplicaId::Disk(m_d0)),
            (fmt_p0.meta_slice.unwrap(), ReplicaId::Disk(m_p0)),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        doc1.clone(),
    ))
    .unwrap();
    // Advance active pool to seqno 2 (`live-v2`).
    smol::block_on(mirror.update(|m| {
        m.array_name = PoolName::new("f3pool-v2").unwrap();
    }))
    .unwrap();
    drop(mirror);

    // Stamp `stale_fork` with a FORKED seqno-2 config (different lineage & name)
    // for the SAME `array_guid` while NOT listed in `f3pool-v2`'s active members.
    let mut stale_doc = doc1.clone();
    stale_doc.members[0].part_uuid = fmt_stale.part_uuid;
    stale_doc.members[0].meta_part_uuid = Some(m_stale);
    let mut stale_mirror = smol::block_on(ConfigMirror::format(
        vec![(fmt_stale.meta_slice.unwrap(), ReplicaId::Disk(m_stale))],
        stale_doc,
    ))
    .unwrap();
    smol::block_on(stale_mirror.update(|m| {
        m.array_name = PoolName::new("f3pool-fork").unwrap();
    }))
    .unwrap();
    drop(stale_mirror);

    let mut opts = OpenPoolOptions::for_pool("f3pool-v2");
    opts.host_config_dirs = vec![host_dir.clone()];
    let opened = open_offline_pool(&[d0.clone(), p0.clone(), stale.clone()], &opts)
        .expect("forked stale spare must be excluded in Phase 1 and must not block assembly");
    assert_eq!(opened.seqno, 2);
    assert_eq!(opened.meta.array_name, "f3pool-v2");
    assert_eq!(opened.mirror.disk_count(), 2);
    drop(opened);

    // Part B: Torn prepare `Tentative(S+1)` marking `p0` Failed.
    // Exercise EVERY branch of `phase1_allowed_disk_meta_uuids` (`phase1.rs:56-93`):
    //   B1) Host-only `Committed(S)` union (`L73-92`) + wrong-`array_guid` host skip (`L82`),
    //       verified via `phase1_lockless_consensus` with a negative control;
    //   B2) End-to-end torn `Tentative(3)` discard via disk `Committed(2)` union (`L59-72`)
    //       when `host`'s sole valid slot is `Tentative(3)`;
    //   B3) End-to-end `d0` with `Committed(2)` corrupted so its sole valid slot is `Tentative(3)`,
    //       ensuring `select_pool` picks `Tentative(3)` and `phase1.rs:56-93` runs end-to-end.
    let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
    let p0_layout = find_member_gpt_layout(&p0).unwrap().unwrap();
    let stale_layout = find_member_gpt_layout(&stale).unwrap().unwrap();
    let d0_meta = FileDev::open(&d0, true)
        .unwrap()
        .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
        .unwrap();
    let (d0_best, active_slot) = smol::block_on(ferraid_core::config_store::read_best_with_slot(
        &d0_meta,
        Some(&array_guid),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(d0_best.seqno, 2);
    let inactive_slot = 1 - active_slot;
    let mut torn_meta = d0_best.meta.clone();
    torn_meta.members[1].state = MemberState::Failed;
    torn_meta.lineage.push(ferraid_core::meta::LineageEntry {
        seqno: d0_best.seqno,
        blob_hash: d0_best.payload_hash,
    });
    let page = ConfigPage::encode_page(
        &torn_meta,
        3,
        d0_best.epoch + 1,
        CommitPhase::Tentative,
        d0_best.payload_hash,
    )
    .unwrap();
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    buf.as_mut_slice().copy_from_slice(&page);
    smol::block_on(async {
        d0_meta
            .write_at(u64::from(inactive_slot) * PAGE_SIZE as u64, &buf)
            .await
            .unwrap();
        d0_meta.flush().await.unwrap();
    });
    let best_tentative = smol::block_on(ferraid_core::config_store::read_both_slots(
        &d0_meta,
        Some(&array_guid),
    ))
    .unwrap()[usize::from(inactive_slot)]
    .clone()
    .expect("tentative slot written on d0");
    assert_eq!(best_tentative.phase, CommitPhase::Tentative);
    assert_eq!(best_tentative.seqno, 3);

    // `inspect_pool_readonly` must work locklessly while another handle holds
    // exclusive locks on members + host config, discard torn `Tentative(3)`,
    // and reject foreign pools unless `allow_foreign` is set.
    let mut opts_torn = OpenPoolOptions::for_pool("f3pool-v2");
    opts_torn.host_config_dirs = vec![host_dir.clone()];
    let lock_d0 =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&d0).unwrap();
    let lock_p0 =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&p0).unwrap();
    let lock_cfg =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&cfg_path)
            .unwrap();
    let inspected = super::inspect_pool_readonly(&[d0.clone(), p0.clone()], &opts_torn)
        .expect("inspect_pool_readonly must succeed locklessly on torn Tentative(S+1)");
    assert_eq!(inspected.seqno, 2);
    assert_eq!(inspected.meta.members[1].state, MemberState::Ok);
    assert_eq!(inspected.locality, crate::disk::select::PoolLocality::Local);
    assert_eq!(inspected.host_config_dirs, vec![host_dir.clone()]);
    assert_eq!(inspected.present_members.len(), 2);
    drop((lock_d0, lock_p0, lock_cfg));

    let foreign_dir = dir.path().join("empty_pools");
    std::fs::create_dir_all(&foreign_dir).unwrap();
    let mut foreign_opts = OpenPoolOptions::for_pool("f3pool-v2");
    foreign_opts.host_config_dirs = vec![foreign_dir];
    let foreign_err = super::inspect_pool_readonly(&[d0.clone(), p0.clone()], &foreign_opts)
        .err()
        .unwrap();
    assert!(matches!(
        foreign_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::ForeignPool { .. })
    ));
    foreign_opts.allow_foreign = true;
    let foreign_ok = super::inspect_pool_readonly(&[d0.clone(), p0.clone()], &foreign_opts)
        .expect("allow_foreign must inspect foreign pool locklessly");
    assert_eq!(
        foreign_ok.locality,
        crate::disk::select::PoolLocality::Foreign
    );
    assert_eq!(foreign_ok.seqno, 2);

    // B1: Host-only `Committed(2)` union (`phase1.rs:73-92`) + wrong-`array_guid` skip (`L82`).
    // Put a valid `Committed(2)` page belonging to a DIFFERENT `array_guid` (naming `m_stale` as
    // an `Ok` member) into `wrong_host_cfg`. `stale` still holds the forked `Committed(2)` page
    // for `array_guid` from Part A, so if `L82` failed to skip `wrong_host_cfg`, `m_stale` would
    // be unioned into `allowed` and `read_agree` would fail with `Diverged`.
    let wrong_host_cfg = dir.path().join("wrong_host_config.img");
    create_or_ensure_config_img(&wrong_host_cfg).unwrap();
    {
        let mut wrong_doc = doc1.clone();
        wrong_doc.array_guid = PoolGuid::from_bytes([0x9E; 16]).unwrap();
        wrong_doc.members[0].part_uuid = fmt_stale.part_uuid;
        wrong_doc.members[0].meta_part_uuid = Some(m_stale);
        let mut wm = smol::block_on(ConfigMirror::format(
            vec![(
                FileDev::open(&wrong_host_cfg, true).unwrap(),
                ReplicaId::Host(0),
            )],
            wrong_doc,
        ))
        .unwrap();
        smol::block_on(wm.update(|m| {
            m.array_name = PoolName::new("wrong-guid-v2").unwrap();
        }))
        .unwrap();
    }
    let d0_slice = crate::disk::probe::ProbedConfigSlice {
        key: device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap().0,
        path: d0.clone(),
        slice_off: d0_layout.meta_start.unwrap(),
        slice_len: d0_layout.meta_len.unwrap(),
        dev_len_bytes: 16 << 20,
        part_uuid: Some(m_d0),
        disk_guid: None,
        decoded: Some(best_tentative.clone()),
    };
    let p0_slice_undecoded = crate::disk::probe::ProbedConfigSlice {
        key: device_key_for(&std::fs::metadata(&p0).unwrap()).unwrap().0,
        path: p0.clone(),
        slice_off: p0_layout.meta_start.unwrap(),
        slice_len: p0_layout.meta_len.unwrap(),
        dev_len_bytes: 16 << 20,
        part_uuid: Some(m_p0),
        disk_guid: None,
        // `None` ensures disk loop `L59-72` cannot add `m_p0`; only host `L73-92` can!
        decoded: None,
    };
    let stale_slice_undecoded = crate::disk::probe::ProbedConfigSlice {
        key: device_key_for(&std::fs::metadata(&stale).unwrap())
            .unwrap()
            .0,
        path: stale.clone(),
        slice_off: stale_layout.meta_start.unwrap(),
        slice_len: stale_layout.meta_len.unwrap(),
        dev_len_bytes: 16 << 20,
        part_uuid: Some(m_stale),
        disk_guid: None,
        decoded: None,
    };
    let missing_host_cfg = dir.path().join("does_not_exist_config.img");
    let (p1_meta_host_union, p1_seq_host_union) = super::phase1::phase1_lockless_consensus(
        array_guid.as_guid(),
        &best_tentative,
        &[
            d0_slice.clone(),
            p0_slice_undecoded.clone(),
            stale_slice_undecoded.clone(),
        ],
        &[missing_host_cfg, wrong_host_cfg.clone(), cfg_path.clone()],
        false,
    )
    .expect("host-only Committed(2) union must include p0 while skipping wrong-guid host");
    assert_eq!(
        p1_seq_host_union, 2,
        "host-only Committed(2) union must include p0 and discard torn Tentative(3)"
    );
    assert_eq!(p1_meta_host_union.members[1].state, MemberState::Ok);

    // Negative control: without `cfg_path`, neither `wrong_host_cfg` nor undecoded `p0_slice`
    // unions `m_p0`, so `Tentative(3)` rolls forward instead of discarding!
    let (p1_meta_no_host, p1_seq_no_host) = super::phase1::phase1_lockless_consensus(
        array_guid.as_guid(),
        &best_tentative,
        &[d0_slice, p0_slice_undecoded, stale_slice_undecoded],
        std::slice::from_ref(&wrong_host_cfg),
        false,
    )
    .expect("negative control without matching host config must roll forward Tentative(3)");
    assert_eq!(p1_seq_no_host, 3);
    assert_eq!(p1_meta_no_host.members[1].state, MemberState::Failed);

    // B2: Corrupt `host`'s `Committed(2)` slot and leave ONLY `Tentative(3)` on `host` while
    // `d0` and `p0` retain `Committed(2)`. `select_pool` chooses `host`'s `Tentative(3)` as
    // `best_page`; `phase1.rs:56-72` unions `m_p0` from `p0`'s `Committed(2)` disk slice so
    // torn `Tentative(3)` is cleanly discarded back to `Committed(2)`.
    {
        let host_dev = FileDev::open(&cfg_path, true).unwrap();
        let (_, host_active) = smol::block_on(ferraid_core::config_store::read_best_with_slot(
            &host_dev,
            Some(&array_guid),
        ))
        .unwrap()
        .unwrap();
        let host_inactive = 1 - host_active;
        let zeros = AlignedBuf::new(PAGE_SIZE);
        smol::block_on(async {
            host_dev
                .write_at(u64::from(host_inactive) * PAGE_SIZE as u64, &buf)
                .await
                .unwrap();
            host_dev
                .write_at(u64::from(host_active) * PAGE_SIZE as u64, &zeros)
                .await
                .unwrap();
            host_dev.flush().await.unwrap();
        });
        let host_sole = smol::block_on(ferraid_core::config_store::read_best(
            &host_dev,
            Some(&array_guid),
        ))
        .unwrap()
        .expect("host sole valid slot is Tentative(3)");
        assert_eq!(host_sole.phase, CommitPhase::Tentative);
        assert_eq!(host_sole.seqno, 3);
    }
    let recovered = open_offline_pool(&[d0.clone(), p0.clone()], &opts_torn).expect(
        "torn Tentative(3) sole slot on host must discard cleanly via disk Committed(2) union",
    );
    assert_eq!(recovered.seqno, 2);
    assert_eq!(recovered.meta.members[1].state, MemberState::Ok);
    assert_eq!(recovered.mirror.disk_count(), 2);
    drop(recovered);

    // B3: Now corrupt `d0`'s `Committed(2)` slot so `d0`'s SOLE valid slot is `Tentative(3)`
    // (marking `p0` Failed), while `p0` and `host` remain at `Committed(2)`.
    let zeros = AlignedBuf::new(PAGE_SIZE);
    smol::block_on(async {
        d0_meta
            .write_at(u64::from(inactive_slot) * PAGE_SIZE as u64, &buf)
            .await
            .unwrap();
        d0_meta
            .write_at(u64::from(active_slot) * PAGE_SIZE as u64, &zeros)
            .await
            .unwrap();
        d0_meta.flush().await.unwrap();
    });
    let d0_sole = smol::block_on(ferraid_core::config_store::read_best(
        &d0_meta,
        Some(&array_guid),
    ))
    .unwrap()
    .expect("d0 sole valid slot must be Tentative(3)");
    assert_eq!(d0_sole.phase, CommitPhase::Tentative);
    assert_eq!(d0_sole.seqno, 3);
    drop(d0_meta);

    // `select_pool` now picks `d0`'s `Tentative(3)` as `best_page`; `phase1.rs:56-93` runs
    // and unions `m_p0`, and because `d0` no longer carries `Committed(2)`, 2PC rolls forward
    // `Tentative(3)` cleanly without phase drift.
    let mut opts_rf = OpenPoolOptions::for_pool("f3pool-v2");
    opts_rf.host_config_dirs = vec![host_dir];
    let rolled = open_offline_pool(&[d0, p0], &opts_rf)
        .expect("sole Tentative(3) on d0 must exercise phase1 union and roll forward cleanly");
    assert_eq!(rolled.seqno, 3);
    assert_eq!(rolled.meta.members[1].state, MemberState::Failed);
    assert_eq!(rolled.mirror.disk_count(), 1);
    let _ = DEFAULT_META_PARTITION_BYTES;
}

#[test]
fn backing_store_catches_device_key_mismatch_and_gpt_layout_shift() {
    use crate::disk::gpt::DEFAULT_META_PARTITION_BYTES;
    use crate::disk::member_format::{commit_gpt_member, placement_tail_policy, plan_gpt_member};

    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    for p in [&d0, &d1] {
        let f = std::fs::File::create(p).unwrap();
        f.set_len(16 << 20).unwrap();
    }
    let mut fmt = {
        let b = crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&d0)
            .unwrap();
        let (has_c, res) = placement_tail_policy(ConfigPlacement::All, MemberRole::Data);
        let plan = plan_gpt_member(
            &d0,
            b.as_backing_ref(),
            MemberRole::Data,
            false,
            has_c,
            res,
            "f4pool",
        )
        .unwrap();
        commit_gpt_member(&d0, &b, &plan).unwrap()
    };
    drop(fmt.meta_slice.take());

    let (key0, _, _) = device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap();
    let (key1, _, _) = device_key_for(&std::fs::metadata(&d1).unwrap()).unwrap();
    assert_ne!(key0, key1);

    // F-2: claiming or inspecting `d0` under `key1` must fail with DeviceDrift.
    let mut store = BackingStore::new();
    let excl_err = store
        .open_file_dev(key1, &d0, AccessMode::ReadOnly, true)
        .err()
        .expect("exclusive open with mismatched DeviceKey must be rejected");
    assert!(matches!(
        excl_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("device identity changed")
    ));
    let insp_err = store
        .open_file_dev(key1, &d0, AccessMode::ReadOnly, false)
        .err()
        .expect("inspect open with mismatched DeviceKey must be rejected");
    assert!(matches!(
        insp_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("device identity changed")
    ));

    // Claim `d0` legitimately under `key0`.
    store
        .open_file_dev(key0, &d0, AccessMode::ReadOnly, true)
        .unwrap();
    let meta_pu = fmt.meta_part_uuid.unwrap();
    let meta_start = fmt.meta_start.unwrap();
    let meta_len = fmt.meta_len.unwrap();

    // F-4: exact probe coordinates pass.
    store
        .verify_claimed_slice(
            key0,
            &d0,
            fmt.part_uuid.into(),
            fmt.payload_start,
            fmt.payload_len,
            None,
            false,
        )
        .unwrap();
    store
        .verify_claimed_slice(
            key0,
            &d0,
            meta_pu.into(),
            meta_start,
            meta_len,
            Some(FERRAID_META_TYPE_GUID),
            false,
        )
        .unwrap();

    // F-4: shifted offset, shifted length, wrong GPT type, unknown PARTUUID, or
    // non-partition whole_container shrink all fail with AssembleError::DeviceDrift.
    let off_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            fmt.part_uuid.into(),
            fmt.payload_start + 4096,
            fmt.payload_len,
            None,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        off_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("layout shifted")
    ));
    let len_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            fmt.part_uuid.into(),
            fmt.payload_start,
            fmt.payload_len - 4096,
            None,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        len_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("layout shifted")
    ));
    let ty_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            meta_pu.into(),
            meta_start,
            meta_len,
            Some(FERRAID_INTENT_TYPE_GUID),
            false,
        )
        .unwrap_err();
    assert!(matches!(
        ty_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("GPT type changed")
    ));
    let bogus_pu = PartUuid::try_from(Guid([0x99; 16])).unwrap();
    let miss_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            bogus_pu,
            fmt.payload_start,
            fmt.payload_len,
            None,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        miss_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("no longer contains partition")
    ));
    let shrink_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            fmt.part_uuid.into(),
            0,
            (16 << 20) + 4096,
            None,
            true,
        )
        .unwrap_err();
    assert!(matches!(
        shrink_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains("shrank after probe")
    ));
    let _ = DEFAULT_META_PARTITION_BYTES;
}

#[test]
fn phase1_backing_store_and_resolve_edge_branches() {
    use super::backing_store::{BackingStore, SliceCoord, slice_uring};
    use super::phase1::{check_phase_drift, phase1_lockless_consensus};
    use crate::disk::device::{AccessMode, open_exclusive_backing};
    use crate::disk::member_format::{commit_gpt_member, placement_tail_policy, plan_gpt_member};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberState,
        PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let host_dir = dir.path().join("pools");
    std::fs::create_dir_all(&host_dir).unwrap();
    for p in [&d0, &p0] {
        let f = std::fs::File::create(p).unwrap();
        f.set_len(16 << 20).unwrap();
    }

    let fmt_one = |path: &Path, role: MemberRole| {
        let b = open_exclusive_backing::<crate::disk::device::ReadWrite>(path).unwrap();
        let (has_c, res) = placement_tail_policy(ConfigPlacement::All, role);
        let plan = plan_gpt_member(
            path,
            b.as_backing_ref(),
            role,
            false,
            has_c,
            res,
            "edgepool",
        )
        .unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = fmt_one(&d0, MemberRole::Data);
    let fmt_p0 = fmt_one(&p0, MemberRole::Parity);
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let array_guid = PoolGuid::from_bytes([0xE5; 16]).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid,
        array_name: PoolName::new("edgepool").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                fmt_d0.part_uuid,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable,
                fmt_d0.meta_part_uuid,
            ),
            MemberMeta::new_parity(
                fmt_p0.part_uuid,
                ParityKind::P,
                MemberState::Ok,
                usable,
                0,
                fmt_p0.meta_part_uuid,
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    let cfg_path = host_dir.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_path).unwrap();
    let m_d0 = fmt_d0.meta_part_uuid.unwrap();
    let m_p0 = fmt_p0.meta_part_uuid.unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (fmt_d0.meta_slice.unwrap(), ReplicaId::Disk(m_d0)),
            (fmt_p0.meta_slice.unwrap(), ReplicaId::Disk(m_p0)),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta.clone(),
    ))
    .unwrap();

    // 1. check_phase_drift detects same seqno with mutated metadata.
    let mut drifted = meta.clone();
    drifted.array_name = PoolName::new("mutated").unwrap();
    let err = check_phase_drift(1, &meta, 1, &drifted).unwrap_err();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::ConfigDrift { .. })
    ));

    // 2. phase1_lockless_consensus: empty replicas -> NoConfigReplicas.
    let decoded = smol::block_on(ferraid_core::config_store::read_best(
        &FileDev::open(&cfg_path, false).unwrap(),
        None,
    ))
    .unwrap()
    .unwrap();
    let err =
        phase1_lockless_consensus(array_guid.as_guid(), &decoded, &[], &[], false).unwrap_err();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::NoConfigReplicas { .. })
    ));

    // 3. phase1_lockless_consensus: disk replica with part_uuid == None errors
    //    when !allow_degraded and skips cleanly when allow_degraded.
    let bad_slice = crate::disk::probe::ProbedConfigSlice {
        key: crate::disk::device::device_key_for(&std::fs::metadata(&d0).unwrap())
            .unwrap()
            .0,
        path: d0.clone(),
        slice_off: 0,
        slice_len: 8192,
        dev_len_bytes: 16 << 20,
        part_uuid: None,
        disk_guid: None,
        decoded: Some(decoded.clone()),
    };
    let err = phase1_lockless_consensus(
        array_guid.as_guid(),
        &decoded,
        std::slice::from_ref(&bad_slice),
        std::slice::from_ref(&cfg_path),
        false,
    )
    .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { .. })
    ));
    let (ok_meta, ok_seq) = phase1_lockless_consensus(
        array_guid.as_guid(),
        &decoded,
        &[bad_slice],
        std::slice::from_ref(&cfg_path),
        true,
    )
    .unwrap();
    assert_eq!(ok_meta.array_guid, array_guid);
    assert_eq!(ok_seq, 1);

    // 4. BackingStore refuses upgrading cached inspect handle to exclusive, and
    //    verify_claimed_slice rejects missing exclusive key.
    let mut store = BackingStore::new();
    let key0 = crate::disk::device::device_key_for(&std::fs::metadata(&d0).unwrap())
        .unwrap()
        .0;
    store
        .open_file_dev(key0, &d0, AccessMode::ReadOnly, false)
        .unwrap();
    let upg_err = store
        .open_file_dev(key0, &d0, AccessMode::ReadWrite, true)
        .err()
        .expect("cached inspect handle must not upgrade to exclusive");
    assert!(matches!(
        upg_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { detail }) if detail.contains("non-exclusively")
    ));
    let not_held_err = store
        .verify_claimed_slice(
            key0,
            &d0,
            fmt_d0.part_uuid.into(),
            fmt_d0.payload_start,
            fmt_d0.payload_len,
            None,
            false,
        )
        .unwrap_err();
    assert!(
        format!("{not_held_err:#}").contains("not held exclusively during verification"),
        "unexpected error: {not_held_err:#}"
    );

    // 5. slice_uring reports missing key.
    let empty_uring = BTreeMap::new();
    let missing_uring_err = slice_uring(
        &empty_uring,
        SliceCoord {
            key: key0,
            off: 0,
            len: 4096,
        },
    )
    .err()
    .expect("missing UringDev key must error");
    assert!(
        format!("{missing_uring_err:#}").contains("missing UringDev for key"),
        "unexpected error: {missing_uring_err:#}"
    );

    // 6. assemble_for_daemon degraded matrix: missing data/parity require allow_degraded.
    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut opts = OpenPoolOptions::for_pool("edgepool");
    opts.host_config_dirs = vec![host_dir.clone()];
    opts.allow_degraded = false;
    let Err(err) = assemble_for_daemon(std::slice::from_ref(&d0), &opts, &reactor) else {
        panic!("expected missing parity error");
    };
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DegradedRequiresFlag { role: "parity", .. })
    ));
    let Err(err) = assemble_for_daemon(std::slice::from_ref(&p0), &opts, &reactor) else {
        panic!("expected missing data error");
    };
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::DegradedRequiresFlag { role: "data", .. })
    ));

    // Offline `allow_missing_payloads = true` opens P2-only disks (missing P1 payload),
    // populating `dev = None`, `meta_dev = Some`, `payload_len`, and dedicated GPT `intent_part`.
    {
        use crate::disk::gpt::{FERRAID_INTENT_TYPE_GUID_BYTES, GptPartition, guid_to_gpt_bytes};
        use crate::disk::member_format::{format_parity_intent, intent_params_with_epoch};
        use ferraid_core::array::IntentLocation;
        use ferraid_core::meta::IntentPartUuid;

        const LBS: u64 = 512;
        const P2_OFF: u64 = 1 << 20;
        const P2_LEN: u64 = 1 << 20;
        const P3_OFF: u64 = 2 << 20;
        const P3_LEN: u64 = 2 << 20;
        const IMG_LEN: u64 = 8 << 20;

        let p2_guid = PoolGuid::from_bytes([0xE6; 16]).unwrap();
        let d0_pu = PayloadPartUuid::try_from(guid(61)).unwrap();
        let d0_mu = MetaPartUuid::try_from(guid(62)).unwrap();
        let p0_pu = PayloadPartUuid::try_from(guid(63)).unwrap();
        let p0_mu = MetaPartUuid::try_from(guid(64)).unwrap();
        let p0_iu = IntentPartUuid::try_from(guid(65)).unwrap();
        let p2_usable: u64 = 4 << 20;

        let p2_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: p2_guid,
            array_name: PoolName::new("p2only").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 1,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    p2_usable,
                    Some(d0_mu),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Ok,
                    p2_usable,
                    0,
                    Some(p0_mu),
                    Some(p0_iu),
                ),
            ],
            lineage: Vec::new(),
        };

        let d0_p2_only = dir.path().join("d0_p2_only.img");
        let p0_p2_only = dir.path().join("p0_p2_only.img");
        make_sparse(&d0_p2_only, IMG_LEN);
        make_sparse(&p0_p2_only, IMG_LEN);

        // Data disk: GPT with ONLY Partition 2 (missing Partition 1 payload).
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&d0_p2_only)
                .unwrap();
            write_gpt_layout(
                &f,
                IMG_LEN,
                LBS,
                generate_gpt_uuid().unwrap(),
                &[GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(d0_mu.as_guid()),
                    first_lba: P2_OFF / LBS,
                    last_lba: (P2_OFF + P2_LEN) / LBS - 1,
                    attributes: 0,
                    name: "ferraid-meta".into(),
                }],
            )
            .unwrap();
        }
        // Parity disk: GPT with Partition 2 + dedicated Partition 3 intent (missing Partition 1 payload).
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p0_p2_only)
                .unwrap();
            write_gpt_layout(
                &f,
                IMG_LEN,
                LBS,
                generate_gpt_uuid().unwrap(),
                &[
                    GptPartition {
                        part_num: 2,
                        type_guid: FERRAID_META_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(p0_mu.as_guid()),
                        first_lba: P2_OFF / LBS,
                        last_lba: (P2_OFF + P2_LEN) / LBS - 1,
                        attributes: 0,
                        name: "ferraid-meta".into(),
                    },
                    GptPartition {
                        part_num: 3,
                        type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(p0_iu.as_guid()),
                        first_lba: P3_OFF / LBS,
                        last_lba: (P3_OFF + P3_LEN) / LBS - 1,
                        attributes: 0,
                        name: "ferraid-intent".into(),
                    },
                ],
            )
            .unwrap();
        }

        let p2_host_cfg = host_dir.join(p2_guid.to_hex()).join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&p2_host_cfg).unwrap();
        let d0_p2_slice = FileDev::open(&d0_p2_only, true)
            .unwrap()
            .slice(P2_OFF, P2_LEN)
            .unwrap();
        let p0_p2_slice = FileDev::open(&p0_p2_only, true)
            .unwrap()
            .slice(P2_OFF, P2_LEN)
            .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![
                (d0_p2_slice, ReplicaId::Disk(d0_mu)),
                (p0_p2_slice, ReplicaId::Disk(p0_mu)),
                (
                    FileDev::open(&p2_host_cfg, true).unwrap(),
                    ReplicaId::Host(0),
                ),
            ],
            p2_meta,
        ))
        .unwrap();

        let iparams =
            intent_params_with_epoch(*p2_guid.as_bytes(), *p0_pu.as_bytes(), 65536, p2_usable, 0);
        let p0_p3_slice = FileDev::open(&p0_p2_only, true)
            .unwrap()
            .slice(P3_OFF, P3_LEN)
            .unwrap();
        smol::block_on(format_parity_intent(p0_p3_slice, &iparams)).unwrap();

        let mut off_opts = OpenPoolOptions::for_pool("p2only");
        off_opts.host_config_dirs = vec![host_dir.clone()];
        off_opts.auto_scan_when_empty = false;
        off_opts.read_only = true;
        off_opts.allow_missing_payloads = true;
        let offline = open_offline_pool(&[d0_p2_only.clone(), p0_p2_only.clone()], &off_opts)
            .expect("P2-only disks must open cleanly with allow_missing_payloads = true");
        assert_eq!(offline.meta.array_guid, p2_guid);
        assert_eq!(offline.disks.len(), 2);

        let d0_disk = offline
            .disks
            .get(&d0_pu.as_guid())
            .expect("d0 P2-only disk resolved");
        assert!(d0_disk.dev.is_none());
        assert!(d0_disk.meta_dev.is_some());
        assert_eq!(d0_disk.payload_len, p2_usable);
        assert!(d0_disk.intent_part.is_none());

        let p0_disk = offline
            .disks
            .get(&p0_pu.as_guid())
            .expect("p0 P2-only disk resolved");
        assert!(p0_disk.dev.is_none());
        assert!(p0_disk.meta_dev.is_some());
        assert_eq!(p0_disk.payload_len, p2_usable);
        assert!(
            matches!(p0_disk.intent_part, Some((_, IntentLocation::OnDisk))),
            "expected OnDisk dedicated GPT intent partition on P2-only parity disk"
        );
        drop(offline);

        // Negative control: with `allow_missing_payloads = false`, P2-only disks are NOT populated.
        off_opts.allow_missing_payloads = false;
        let without_flag = open_offline_pool(&[d0_p2_only, p0_p2_only], &off_opts).unwrap();
        assert!(without_flag.disks.is_empty());
    }
    reactor.cancel_and_drain();
}

#[test]
fn inspect_pool_readonly_rejects_standalone_meta_leaf_before_bind_error_and_handles_p2_only() {
    use super::phase1::{
        finish_inspect_pool, phase1_inspect_pool, reject_standalone_meta_partition_leaf,
    };
    use crate::disk::device::open_exclusive_backing;
    use crate::disk::gpt::{FERRAID_META_TYPE_GUID_BYTES, read_gpt, write_gpt_layout};
    use crate::disk::member_format::{commit_gpt_member, placement_tail_policy, plan_gpt_member};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    let dir = tempdir();
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let d0_p2_only = dir.path().join("d0_p2_only.img");
    let host_dir = dir.path().join("pools");
    std::fs::create_dir_all(&host_dir).unwrap();
    for p in [&d0, &p0] {
        std::fs::File::create(p).unwrap().set_len(16 << 20).unwrap();
    }

    let fmt_one = |path: &Path, role: MemberRole| {
        let b = open_exclusive_backing::<crate::disk::device::ReadWrite>(path).unwrap();
        let (has_c, res) = placement_tail_policy(ConfigPlacement::All, role);
        let plan =
            plan_gpt_member(path, b.as_backing_ref(), role, false, has_c, res, "p2only").unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = fmt_one(&d0, MemberRole::Data);
    let fmt_p0 = fmt_one(&p0, MemberRole::Parity);
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let array_guid = PoolGuid::from_bytes([0xE9; 16]).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid,
        array_name: PoolName::new("p2only").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                fmt_d0.part_uuid,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable,
                fmt_d0.meta_part_uuid,
            ),
            MemberMeta::new_parity(
                fmt_p0.part_uuid,
                ParityKind::P,
                MemberState::Ok,
                usable,
                0,
                fmt_p0.meta_part_uuid,
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    let cfg_path = host_dir.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_path).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                fmt_d0.meta_slice.unwrap(),
                ReplicaId::Disk(fmt_d0.meta_part_uuid.unwrap()),
            ),
            (
                fmt_p0.meta_slice.unwrap(),
                ReplicaId::Disk(fmt_p0.meta_part_uuid.unwrap()),
            ),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    // Build a P2-only copy of d0 (valid GPT containing only FERRAID_META_TYPE_GUID).
    std::fs::copy(&d0, &d0_p2_only).unwrap();
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&d0_p2_only)
        .unwrap();
    let tbl = read_gpt(&f, 16 << 20, 512).unwrap().unwrap();
    let p2_only: Vec<_> = tbl
        .partitions
        .into_iter()
        .filter(|p| p.type_guid == FERRAID_META_TYPE_GUID_BYTES)
        .collect();
    assert_eq!(p2_only.len(), 1);
    write_gpt_layout(&f, 16 << 20, 512, tbl.disk_guid, &p2_only).unwrap();
    drop(f);

    let mut opts = OpenPoolOptions::for_pool("p2only");
    opts.host_config_dirs = vec![host_dir];
    opts.auto_scan_when_empty = false;
    opts.allow_missing_payloads = false;
    let without_p2 =
        super::inspect_pool_readonly(&[d0_p2_only.clone(), p0.clone()], &opts).unwrap();
    assert!(
        !without_p2
            .present_members
            .contains_key(&fmt_d0.part_uuid.as_guid())
    );
    assert!(
        without_p2
            .present_members
            .contains_key(&fmt_p0.part_uuid.as_guid())
    );

    opts.allow_missing_payloads = true;
    let with_p2 = super::inspect_pool_readonly(&[d0_p2_only.clone(), p0.clone()], &opts).unwrap();
    assert_eq!(
        with_p2.present_members.get(&fmt_d0.part_uuid.as_guid()),
        Some(&d0_p2_only)
    );
    assert!(
        with_p2
            .present_members
            .contains_key(&fmt_p0.part_uuid.as_guid())
    );

    // Direct helper check + precedence: InvalidMemberBacking must beat IdentityBindFailed.
    let mut snap = phase1_inspect_pool(&[d0_p2_only, p0], &opts).unwrap();
    let rep = snap.selected.disk_config_slices[0].clone();
    assert!(reject_standalone_meta_partition_leaf(&snap.selected.disks, &rep).is_ok());
    let disk = snap
        .selected
        .disks
        .iter_mut()
        .find(|d| d.key == rep.key)
        .unwrap();
    disk.is_partition = true;
    assert!(matches!(
        reject_standalone_meta_partition_leaf(&snap.selected.disks, &rep)
            .unwrap_err()
            .downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { .. })
    ));
    snap.bind_res
        .errors
        .push(crate::disk::identity_bind::BindError::AmbiguousMember {
            member_guid: fmt_d0.part_uuid.as_guid(),
            member_label: "data-0".into(),
            candidates: Vec::new(),
        });
    opts.allow_bind_errors = false;
    let err = finish_inspect_pool(snap, false, &opts).err().unwrap();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { .. })
    ));
}

// ---- Live daemon assembly & resume-candidate two-phase property fuzzer ------

fn assemble_fuzz_seed() -> u64 {
    ferraid_core::test_seed::env_seed("FERRAID_TEST_SEED").unwrap_or(0xA55E_F022_2026)
}

fn rand_nonzero_guid(rng: &mut rand_chacha::ChaCha8Rng) -> Guid {
    use rand::Rng;
    let mut b = [0u8; 16];
    rng.fill(&mut b);
    b[0] |= 1;
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    Guid(b)
}

fn shuffle_vec<T>(rng: &mut rand_chacha::ChaCha8Rng, slice: &mut [T]) {
    use rand::Rng;
    for i in (1..slice.len()).rev() {
        let j = rng.random_range(0..=i);
        slice.swap(i, j);
    }
}

/// Write a deterministic GPT member disk image (`lbs = 512`) using ONLY
/// `ChaCha8Rng` UUIDs (zero OS entropy). Returns `(payload_off, meta_off_opt)`.
fn write_seeded_member_disk(
    rng: &mut rand_chacha::ChaCha8Rng,
    path: &Path,
    role: MemberRole,
    label: &str,
    part_uuid: Guid,
    payload_len: u64,
    p2: Option<(Guid, Option<&[u8]>)>,
) -> (u64, Option<(u64, u64)>) {
    use crate::disk::gpt::{
        FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        guid_to_gpt_bytes,
    };
    use std::io::{Seek, SeekFrom, Write};

    const LBS: u64 = 512;
    const PAYLOAD_OFF: u64 = 1 << 20;
    const META_LEN: u64 = 1 << 20;

    let payload_end = PAYLOAD_OFF + payload_len;
    let meta_off = (payload_end + (1 << 20) - 1) & !((1 << 20) - 1);
    let disk_len = meta_off + if p2.is_some() { META_LEN } else { 0 } + (1 << 20);
    make_sparse(path, disk_len);

    let payload_type = match role {
        MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID_BYTES,
    };
    let mut parts = vec![GptPartition {
        part_num: 1,
        type_guid: payload_type,
        part_uuid: guid_to_gpt_bytes(part_uuid),
        first_lba: PAYLOAD_OFF / LBS,
        last_lba: payload_end / LBS - 1,
        attributes: 0,
        name: label.to_string(),
    }];
    let meta_coord = p2.map(|(mu, _)| {
        parts.push(GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: guid_to_gpt_bytes(mu),
            first_lba: meta_off / LBS,
            last_lba: (meta_off + META_LEN) / LBS - 1,
            attributes: 0,
            name: "ferraid-meta".to_string(),
        });
        (meta_off, META_LEN)
    });

    let disk_guid = guid_to_gpt_bytes(rand_nonzero_guid(rng));
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    write_gpt_layout(&f, disk_len, LBS, disk_guid, &parts).unwrap();
    if let (Some((off, _)), Some((_, Some(bytes)))) = (meta_coord, p2) {
        f.seek(SeekFrom::Start(off)).unwrap();
        f.write_all(bytes).unwrap();
        f.sync_all().unwrap();
    }
    (PAYLOAD_OFF, meta_coord)
}

fn read_8k_at(path: &Path, off: u64) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let mut buf = vec![0u8; 2 * ferraid_core::format::sealed::PAGE_SIZE];
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start(off)).unwrap();
    f.read_exact(&mut buf).unwrap();
    buf
}

fn write_8k_at(path: &Path, off: u64, bytes: &[u8]) {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = OpenOptions::new().write(true).open(path).unwrap();
    f.seek(SeekFrom::Start(off)).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
}

#[derive(Clone, Copy)]
enum ReplicaFault {
    Healthy,
    LagTo(u64),
    CorruptInactiveSlot,
    CorruptActiveSlot,
    CorruptBothSlots,
}

fn apply_replica_fault(
    path: &Path,
    off: u64,
    snapshots: &BTreeMap<u64, Vec<u8>>,
    fault: ReplicaFault,
    pool_guid: PoolGuid,
) {
    use ferraid_core::config_store::read_best_with_slot;
    use ferraid_core::format::sealed::PAGE_SIZE;

    match fault {
        ReplicaFault::Healthy => {}
        ReplicaFault::LagTo(seq) => {
            write_8k_at(path, off, &snapshots[&seq]);
        }
        ReplicaFault::CorruptInactiveSlot | ReplicaFault::CorruptActiveSlot => {
            let fdev = FileDev::open(path, false)
                .unwrap()
                .slice(off, (2 * PAGE_SIZE) as u64)
                .unwrap();
            let (_, active_slot) = smol::block_on(read_best_with_slot(&fdev, Some(&pool_guid)))
                .unwrap()
                .unwrap();
            let target_slot = match fault {
                ReplicaFault::CorruptActiveSlot => active_slot,
                ReplicaFault::CorruptInactiveSlot => 1 - active_slot,
                _ => unreachable!(),
            };
            let mut raw = read_8k_at(path, off);
            let start = usize::from(target_slot) * PAGE_SIZE;
            for b in &mut raw[start..start + PAGE_SIZE] {
                *b ^= 0xA5;
            }
            write_8k_at(path, off, &raw);
        }
        ReplicaFault::CorruptBothSlots => {
            let raw = vec![0xDEu8; 2 * PAGE_SIZE];
            write_8k_at(path, off, &raw);
        }
    }
}

fn pick_replica_fault(
    rng: &mut rand_chacha::ChaCha8Rng,
    roll: u8,
    latest_seqno: u64,
    any_corrupt: &mut bool,
) -> ReplicaFault {
    use rand::Rng;
    match roll {
        0..=4 => ReplicaFault::Healthy,
        5..=6 => ReplicaFault::LagTo(rng.random_range(1..latest_seqno)),
        7 => {
            *any_corrupt = true;
            ReplicaFault::CorruptInactiveSlot
        }
        8 => {
            *any_corrupt = true;
            ReplicaFault::CorruptActiveSlot
        }
        _ => {
            *any_corrupt = true;
            ReplicaFault::CorruptBothSlots
        }
    }
}

fn effective_replica_version(path: &Path, off: u64, pool_guid: PoolGuid) -> Option<(u64, u64)> {
    use ferraid_core::config_store::read_best;
    use ferraid_core::format::sealed::PAGE_SIZE;
    let fdev = FileDev::open(path, false)
        .ok()?
        .slice(off, (2 * PAGE_SIZE) as u64)
        .ok()?;
    smol::block_on(read_best(&fdev, Some(&pool_guid)))
        .ok()
        .flatten()
        .map(|d| (d.seqno, d.epoch))
}

/// Write a deterministic fresh/resume spare disk image (zero OS entropy):
/// optional non-payload system partition (ESP/BIOS/MSR/Swap/Intent) in slot 1,
/// `1..=2` payload partitions (data or parity), and optional blank metadata
/// partition. Returns `(payload_uuids, meta_uuid_opt)`.
fn write_seeded_fresh_spare(
    rng: &mut rand_chacha::ChaCha8Rng,
    spare_path: &Path,
) -> (Vec<Guid>, Option<Guid>) {
    use crate::disk::gpt::{
        BIOS_BOOT_TYPE_GUID_BYTES, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES,
        GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, LINUX_SWAP_TYPE_GUID_BYTES,
        MICROSOFT_RESERVED_TYPE_GUID_BYTES, guid_to_gpt_bytes,
    };
    use rand::Rng;

    const LBS: u64 = 512;
    let dev_len = 16u64 << 20;
    make_sparse(spare_path, dev_len);
    let mut parts: Vec<GptPartition> = Vec::new();
    let mut next_part_num = 1u32;
    let mut cursor_bytes = 1u64 << 20;

    if rng.random_bool(0.5) {
        let non_payload_ty = match rng.random_range(0..5u8) {
            0 => EFI_SYSTEM_TYPE_GUID_BYTES,
            1 => BIOS_BOOT_TYPE_GUID_BYTES,
            2 => MICROSOFT_RESERVED_TYPE_GUID_BYTES,
            3 => LINUX_SWAP_TYPE_GUID_BYTES,
            _ => FERRAID_INTENT_TYPE_GUID_BYTES,
        };
        parts.push(GptPartition {
            part_num: next_part_num,
            type_guid: non_payload_ty,
            part_uuid: guid_to_gpt_bytes(rand_nonzero_guid(rng)),
            first_lba: cursor_bytes / LBS,
            last_lba: (cursor_bytes + (1 << 20)) / LBS - 1,
            attributes: 0,
            name: "non-payload".into(),
        });
        next_part_num += 1;
        cursor_bytes += 1 << 20;
    }

    let n_payloads = if rng.random_bool(0.35) { 2 } else { 1 };
    let mut payload_uuids = Vec::with_capacity(n_payloads);
    for pi in 0..n_payloads {
        let spu = rand_nonzero_guid(rng);
        let ty = if rng.random_bool(0.5) {
            LINUX_FILESYSTEM_TYPE_GUID_BYTES
        } else {
            FERRAID_PARITY_TYPE_GUID_BYTES
        };
        parts.push(GptPartition {
            part_num: next_part_num,
            type_guid: ty,
            part_uuid: guid_to_gpt_bytes(spu),
            first_lba: cursor_bytes / LBS,
            last_lba: (cursor_bytes + (3 << 20)) / LBS - 1,
            attributes: 0,
            name: format!("spare-payload-{pi}"),
        });
        next_part_num += 1;
        cursor_bytes += 3 << 20;
        payload_uuids.push(spu);
    }

    let meta_uuid = rng.random_bool(0.5).then(|| rand_nonzero_guid(rng));
    if let Some(smu) = meta_uuid {
        parts.push(GptPartition {
            part_num: next_part_num,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: guid_to_gpt_bytes(smu),
            first_lba: cursor_bytes / LBS,
            last_lba: (cursor_bytes + (1 << 20)) / LBS - 1,
            attributes: 0,
            name: "spare-meta".into(),
        });
    }

    let disk_guid = guid_to_gpt_bytes(rand_nonzero_guid(rng));
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(spare_path)
        .unwrap();
    write_gpt_layout(&f, dev_len, LBS, disk_guid, &parts).unwrap();
    (payload_uuids, meta_uuid)
}

const DEFAULT_ASSEMBLE_ITERS: usize = 48;
const STRATIFIED_ASSEMBLE_SCENARIOS: usize = 10;

fn assemble_fuzz_iters() -> usize {
    let (n, _is_default) =
        ferraid_core::test_seed::env_u64("FERRAID_ASSEMBLE_ITERS", DEFAULT_ASSEMBLE_ITERS as u64);
    assert!(n >= 1, "invalid FERRAID_ASSEMBLE_ITERS={n}: must be >= 1");
    usize::try_from(n)
        .unwrap_or_else(|_| panic!("invalid FERRAID_ASSEMBLE_ITERS={n}: exceeds usize::MAX"))
}

/// Deterministic scenario hints for the first [`STRATIFIED_ASSEMBLE_SCENARIOS`]
/// iterations so every matrix axis and fault arm is guaranteed to be exercised
/// for any `FERRAID_TEST_SEED` and `FERRAID_ASSEMBLE_ITERS >= 10`, while
/// keeping inner GUIDs, sizes, shuffles, and all subsequent iterations fully
/// `ChaCha8Rng`-driven.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AssembleScenarioHint {
    HostNoDirNotFound,
    ForeignRefused,
    ShrunkMember,
    ClonedActiveMember,
    DegradedRequiresFlag,
    HostBeatsP2AndEqualHost,
    P2BeatsHost,
    Host0BlockerPreservesOrdinal,
    ReadOnlyWithStaleSpares,
    RebuildResumeAndGrownBind,
}

#[test]
fn sim_assemble_for_daemon_and_resume_candidates() {
    use super::resume::collect_resume_candidates;
    use crate::disk::device::{ReadWrite, open_exclusive_backing};
    use crate::disk::probe::probe_disks;
    use crate::disk::rebuild_state::{read_rebuild_state, rebuild_state_path, write_rebuild_state};
    use crate::disk::select::PoolSelectError;
    use ferraid_core::rebuild_state::{RebuildResumeDecision, RebuildState, compute_resume_plan};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;
    use std::collections::BTreeSet;

    let seed = assemble_fuzz_seed();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let iters = assemble_fuzz_iters();
    let reactor = Rc::new(UringReactor::new(16).unwrap());

    // Non-vacuous coverage counters across every required matrix axis.
    let mut d_hits = [0usize; 6];
    let mut p_hits = [0usize; 3];
    let mut placement_hits = [0usize; 3]; // All, Parity, Host
    let mut host_dir_count_hits = [0usize; 4]; // 0, 1, 2, 3
    let mut spare_count_hits = [0usize; 3]; // 0, 1, 2
    let mut ok_assemblies = 0usize;
    let mut fail_foreign = 0usize;
    let mut fail_not_found = 0usize;
    let mut fail_shrunk = 0usize;
    let mut fail_cloned = 0usize;
    let mut fail_degraded_flag = 0usize;
    let mut grown_binds_verified = 0usize;
    let mut lagging_epoch_wins_verified = 0usize;
    let mut host_beat_p2 = 0usize;
    let mut p2_beat_host = 0usize;
    let mut equal_host_beat_host = 0usize;
    let mut host_idx0_skipped_preserved_ordinal = 0usize;
    let mut corrupt_slot_recoveries = 0usize;
    let mut stale_spares_excluded = 0usize;
    let mut stale_locked_ignored = 0usize;
    let mut rebuild_state_resumes_verified = 0usize;
    let mut resume_candidates_verified = 0usize;
    let mut ro_assemblies_verified = 0usize;

    struct MemberFixture {
        role: MemberRole,
        label: String,
        part_uuid: Guid,
        meta_uuid: Option<Guid>,
        path: PathBuf,
        usable_bytes: u64,
        p2_coord: Option<(u64, u64)>,
        omitted: bool,
        grown: bool,
        shrunk: bool,
    }

    for iter in 0..iters {
        let tmp = tempdir();
        let hint = match iter {
            0 => Some(AssembleScenarioHint::HostNoDirNotFound),
            1 => Some(AssembleScenarioHint::ForeignRefused),
            2 => Some(AssembleScenarioHint::ShrunkMember),
            3 => Some(AssembleScenarioHint::ClonedActiveMember),
            4 => Some(AssembleScenarioHint::DegradedRequiresFlag),
            5 => Some(AssembleScenarioHint::HostBeatsP2AndEqualHost),
            6 => Some(AssembleScenarioHint::P2BeatsHost),
            7 => Some(AssembleScenarioHint::Host0BlockerPreservesOrdinal),
            8 => Some(AssembleScenarioHint::ReadOnlyWithStaleSpares),
            9 => Some(AssembleScenarioHint::RebuildResumeAndGrownBind),
            _ => None,
        };
        let (d, p, placement_idx, n_host_dirs, n_spares) = match hint {
            Some(h) => {
                let d = (iter % 6) + 1;
                let p = (iter % 3) + 1;
                let (pl, nh, ns) = match h {
                    AssembleScenarioHint::HostNoDirNotFound => (2, 0, 0),
                    AssembleScenarioHint::ForeignRefused => (0, 0, 0),
                    AssembleScenarioHint::ShrunkMember => (1, 1, 0),
                    AssembleScenarioHint::ClonedActiveMember => (0, 1, 1),
                    AssembleScenarioHint::DegradedRequiresFlag => (1, 1, 0),
                    AssembleScenarioHint::HostBeatsP2AndEqualHost => (0, 2, 0),
                    AssembleScenarioHint::P2BeatsHost => (1, 2, 0),
                    AssembleScenarioHint::Host0BlockerPreservesOrdinal => (0, 3, 0),
                    AssembleScenarioHint::ReadOnlyWithStaleSpares => (0, 1, 2),
                    AssembleScenarioHint::RebuildResumeAndGrownBind => (1, 1, 1),
                };
                (d, p, pl, nh, ns)
            }
            None => (
                rng.random_range(1..=6usize),
                rng.random_range(1..=3usize),
                rng.random_range(0..3usize),
                rng.random_range(0..=3usize),
                rng.random_range(0..=2usize),
            ),
        };
        let placement = match placement_idx {
            0 => ConfigPlacement::All,
            1 => ConfigPlacement::Parity,
            _ => ConfigPlacement::Host,
        };

        d_hits[d - 1] += 1;
        p_hits[p - 1] += 1;
        placement_hits[placement_idx] += 1;
        host_dir_count_hits[n_host_dirs] += 1;
        spare_count_hits[n_spares] += 1;

        let pool_guid_raw = rand_nonzero_guid(&mut rng);
        let pool_guid = PoolGuid::try_from(pool_guid_raw).unwrap();
        let pool_name = format!("fuzzp{iter}");
        let d_has_cfg = placement == ConfigPlacement::All;
        let p_has_cfg = placement != ConfigPlacement::Host;

        let mut members_fx: Vec<MemberFixture> = Vec::with_capacity(d + p);
        let mut init_members: Vec<MemberMeta> = Vec::with_capacity(d + p);

        for i in 0..d {
            let label = format!("data-{i}");
            let pu = rand_nonzero_guid(&mut rng);
            let mu = d_has_cfg.then(|| rand_nonzero_guid(&mut rng));
            let usable = if rng.random_bool(0.5) {
                2 << 20
            } else {
                3 << 20
            };
            let path = tmp.path().join(format!("d{i}.img"));
            let (_, p2_coord) = write_seeded_member_disk(
                &mut rng,
                &path,
                MemberRole::Data,
                &label,
                pu,
                usable,
                mu.map(|u| (u, None)),
            );
            init_members.push(MemberMeta::new_data(
                PayloadPartUuid::try_from(pu).unwrap(),
                DataSlot::new(i as u8).unwrap(),
                MemberState::Ok,
                usable,
                mu.map(|u| MetaPartUuid::try_from(u).unwrap()),
            ));
            members_fx.push(MemberFixture {
                role: MemberRole::Data,
                label,
                part_uuid: pu,
                meta_uuid: mu,
                path,
                usable_bytes: usable,
                p2_coord,
                omitted: false,
                grown: false,
                shrunk: false,
            });
        }

        for (j, kind) in ParityKind::ALL.into_iter().take(p).enumerate() {
            let label = format!("parity-{j}");
            let pu = rand_nonzero_guid(&mut rng);
            let mu = p_has_cfg.then(|| rand_nonzero_guid(&mut rng));
            let usable = 3 << 20;
            let path = tmp.path().join(format!("p{j}.img"));
            let (_, p2_coord) = write_seeded_member_disk(
                &mut rng,
                &path,
                MemberRole::Parity,
                &label,
                pu,
                usable,
                mu.map(|u| (u, None)),
            );
            init_members.push(MemberMeta::new_parity(
                PayloadPartUuid::try_from(pu).unwrap(),
                kind,
                MemberState::Ok,
                usable,
                j as u64,
                mu.map(|u| MetaPartUuid::try_from(u).unwrap()),
                None,
            ));
            members_fx.push(MemberFixture {
                role: MemberRole::Parity,
                label,
                part_uuid: pu,
                meta_uuid: mu,
                path,
                usable_bytes: usable,
                p2_coord,
                omitted: false,
                grown: false,
                shrunk: false,
            });
        }

        // Edge case: ConfigPlacement::Host with 0 host config dirs has ZERO config
        // replicas anywhere -> assemble_for_daemon must fail closed with NotFound.
        if placement == ConfigPlacement::Host && n_host_dirs == 0 {
            let empty_host = tmp.path().join("host-empty");
            std::fs::create_dir_all(&empty_host).unwrap();
            let mut opts = OpenPoolOptions::for_pool(pool_guid.to_hex());
            opts.host_config_dirs = vec![empty_host];
            opts.allow_foreign = true;
            opts.allow_degraded = true;
            opts.auto_scan_when_empty = false;
            let dev_paths: Vec<PathBuf> = members_fx.iter().map(|m| m.path.clone()).collect();
            let err = assemble_for_daemon(&dev_paths, &opts, &reactor)
                .err()
                .expect("Host placement with zero host dirs must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<PoolSelectError>(),
                    Some(PoolSelectError::NotFound(_))
                ),
                "seed {seed:#x} iter {iter}: expected PoolSelectError::NotFound, got {err:#}"
            );
            fail_not_found += 1;
            continue;
        }

        // Set up equal host config dirs (NEVER pass empty host_config_dirs to avoid
        // touching host /var/lib/ferraid/pools).
        let mut host_dirs: Vec<PathBuf> = Vec::new();
        let mut host_cfg_paths: Vec<PathBuf> = Vec::new();
        let mut host_dir_inaccessible: Vec<bool> = Vec::new();
        if n_host_dirs == 0 {
            if rng.random_bool(0.30) {
                let blocker = tmp.path().join("host-blocker-0");
                std::fs::write(&blocker, b"not-a-dir").unwrap();
                host_dirs.push(blocker);
                host_dir_inaccessible.push(true);
            } else {
                let empty_host = tmp.path().join("host-empty");
                std::fs::create_dir_all(&empty_host).unwrap();
                host_dirs.push(empty_host);
                host_dir_inaccessible.push(false);
            }
        } else {
            for h in 0..n_host_dirs {
                let dir = tmp.path().join(format!("host-{h}"));
                let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
                create_or_ensure_config_img(&cfg).unwrap();
                host_dirs.push(dir);
                host_cfg_paths.push(cfg);
                host_dir_inaccessible.push(false);
            }
        }

        let init_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: pool_guid,
            array_name: PoolName::new(&pool_name).unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: n_host_dirs as u16,
            members: init_members,
            lineage: Vec::new(),
        };

        let mut mirror_inputs: Vec<(FileDev, ReplicaId)> = Vec::new();
        for m in &members_fx {
            if let (Some(mu), Some((off, len))) = (m.meta_uuid, m.p2_coord) {
                let dev = FileDev::open(&m.path, true)
                    .unwrap()
                    .slice(off, len)
                    .unwrap();
                mirror_inputs.push((dev, ReplicaId::Disk(MetaPartUuid::try_from(mu).unwrap())));
            }
        }
        for (h_idx, cfg) in host_cfg_paths.iter().enumerate() {
            mirror_inputs.push((FileDev::open(cfg, true).unwrap(), ReplicaId::Host(h_idx)));
        }

        let mut mirror = smol::block_on(ConfigMirror::format(mirror_inputs, init_meta)).unwrap();

        // Record authentic 8 KiB snapshots & ArrayMeta at each seqno (1..=latest_seqno).
        let mut meta_by_seq: BTreeMap<u64, ArrayMeta> = BTreeMap::new();
        let mut snap_by_seq: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let capture_snapshot =
            |members_fx: &[MemberFixture], host_cfg_paths: &[PathBuf], skip_idx: Option<usize>| {
                if let Some(cfg) = host_cfg_paths.first() {
                    read_8k_at(cfg, 0)
                } else {
                    let m = members_fx
                        .iter()
                        .enumerate()
                        .find(|(i, m)| Some(*i) != skip_idx && m.p2_coord.is_some())
                        .map(|(_, m)| m)
                        .unwrap();
                    read_8k_at(&m.path, m.p2_coord.unwrap().0)
                }
            };
        meta_by_seq.insert(mirror.seqno(), mirror.current());
        snap_by_seq.insert(
            mirror.seqno(),
            capture_snapshot(&members_fx, &host_cfg_paths, None),
        );

        // Advance 1..=2 seqnos so we have genuine linear history for lagging epochs.
        // Optionally mark one member Failed in the final update when testing rebuild.state.
        let n_updates = rng.random_range(1..=2usize);
        let mark_failed_idx: Option<usize> = match hint {
            Some(AssembleScenarioHint::RebuildResumeAndGrownBind) => Some(0),
            Some(_) => None,
            None if rng.random_bool(0.45) => {
                let candidate_idx = rng.random_range(0..members_fx.len());
                // Ensure at least one other config replica remains active if we drop this disk's P2.
                let total_replicas = members_fx.iter().filter(|m| m.meta_uuid.is_some()).count()
                    + host_cfg_paths.len();
                let this_has_p2 = usize::from(members_fx[candidate_idx].meta_uuid.is_some());
                (total_replicas > this_has_p2).then_some(candidate_idx)
            }
            None => None,
        };

        for step in 0..n_updates {
            let is_last = step + 1 == n_updates;
            if is_last
                && let Some(fi) = mark_failed_idx
                && let Some(mu) = members_fx[fi].meta_uuid
            {
                let failed_id = ReplicaId::Disk(MetaPartUuid::try_from(mu).unwrap());
                mirror.retain_replicas_by_id(|id| id != failed_id);
            }
            let next_region = 65536u64 << (step + 1);
            smol::block_on(mirror.update(|m| {
                m.region_size = next_region;
                if is_last && let Some(fi) = mark_failed_idx {
                    m.members[fi].state = MemberState::Failed;
                }
            }))
            .unwrap();
            meta_by_seq.insert(mirror.seqno(), mirror.current());
            snap_by_seq.insert(
                mirror.seqno(),
                capture_snapshot(
                    &members_fx,
                    &host_cfg_paths,
                    is_last.then_some(mark_failed_idx).flatten(),
                ),
            );
        }
        let latest_seqno = mirror.seqno();
        drop(mirror);

        // ---- Decide scenario faults ----
        let (read_only, allow_degraded, allow_foreign) = match hint {
            Some(AssembleScenarioHint::ForeignRefused) => (false, true, false),
            Some(AssembleScenarioHint::DegradedRequiresFlag) => (false, false, true),
            Some(AssembleScenarioHint::ReadOnlyWithStaleSpares) => (true, true, true),
            Some(_) => (false, true, true),
            None => (
                rng.random_bool(0.25),
                rng.random_bool(0.65),
                rng.random_bool(0.60),
            ),
        };

        // Pick member omissions (0..=2, keeping at least 1 present member).
        match hint {
            Some(AssembleScenarioHint::DegradedRequiresFlag) => {
                members_fx[0].omitted = true;
            }
            Some(_) => {}
            None if members_fx.len() > 1 && rng.random_bool(0.35) => {
                let omit_n = rng.random_range(1..=2usize.min(members_fx.len() - 1));
                for _ in 0..omit_n {
                    let idx = rng.random_range(0..members_fx.len());
                    members_fx[idx].omitted = true;
                }
            }
            None => {}
        }

        let resize_member = |rng: &mut ChaCha8Rng, fx: &mut MemberFixture, new_len: u64| {
            let saved_p2 = fx.p2_coord.map(|(off, _)| read_8k_at(&fx.path, off));
            let (_, new_p2) = write_seeded_member_disk(
                rng,
                &fx.path,
                fx.role,
                &fx.label,
                fx.part_uuid,
                new_len,
                fx.meta_uuid.map(|u| (u, saved_p2.as_deref())),
            );
            fx.p2_coord = new_p2;
        };

        // Grow 1..=2 present members (~40% of iterations).
        match hint {
            Some(AssembleScenarioHint::RebuildResumeAndGrownBind) => {
                let new_len = members_fx[1].usable_bytes + 4096;
                resize_member(&mut rng, &mut members_fx[1], new_len);
                members_fx[1].grown = true;
            }
            Some(_) => {}
            None if rng.random_bool(0.40) => {
                let present_idxs: Vec<usize> = members_fx
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| (!m.omitted).then_some(i))
                    .collect();
                if !present_idxs.is_empty() {
                    let grow_n = rng.random_range(1..=2usize.min(present_idxs.len()));
                    for k in 0..grow_n {
                        let idx = present_idxs[(k + iter) % present_idxs.len()];
                        let delta = match rng.random_range(0..3u8) {
                            0 => 512,
                            1 => 4096,
                            _ => 1 << 20,
                        };
                        let new_len = members_fx[idx].usable_bytes + delta;
                        resize_member(&mut rng, &mut members_fx[idx], new_len);
                        members_fx[idx].grown = true;
                    }
                }
            }
            None => {}
        }

        // Shrink 1 present member (~14% of iterations) to hit shrink-only size gate.
        let mut injected_shrink = false;
        match hint {
            Some(AssembleScenarioHint::ShrunkMember) => {
                let new_len = members_fx[0].usable_bytes - 4096;
                resize_member(&mut rng, &mut members_fx[0], new_len);
                members_fx[0].shrunk = true;
                injected_shrink = true;
            }
            Some(_) => {}
            None if rng.random_bool(0.14) => {
                let candidates_idx: Vec<usize> = members_fx
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| (!m.omitted && !m.grown).then_some(i))
                    .collect();
                if !candidates_idx.is_empty() {
                    let idx = candidates_idx[rng.random_range(0..candidates_idx.len())];
                    let delta = match rng.random_range(0..3u8) {
                        0 => 512,
                        1 => 4096,
                        _ => 65536,
                    };
                    let new_len = members_fx[idx].usable_bytes - delta;
                    resize_member(&mut rng, &mut members_fx[idx], new_len);
                    members_fx[idx].shrunk = true;
                    injected_shrink = true;
                }
            }
            None => {}
        }

        // ---- Inject lagging epochs / corrupt slots across equal host dirs + P2 replicas ----
        let mut any_corrupt_slot_injected = false;
        let mut host_cfg_removed = vec![false; host_cfg_paths.len()];
        // On ~20% of mixed P2+host iterations, lag/corrupt every P2 while keeping at least
        // one host replica at `latest_seqno` so host-ahead-of-P2 epoch wins are reliably hit.
        let force_p2_lag = hint.is_none()
            && placement != ConfigPlacement::Host
            && n_host_dirs >= 1
            && rng.random_bool(0.20);
        let pinned_host_ahead = force_p2_lag.then(|| rng.random_range(0..host_cfg_paths.len()));
        // On ~35% of multi-host-dir iterations, make host-0 inaccessible while keeping
        // host-1 accessible so skipped-index-0 ordinal preservation is hit reliably across seeds.
        let force_host0_blocker = hint.is_none()
            && pinned_host_ahead != Some(0)
            && n_host_dirs >= 2
            && rng.random_bool(0.35);

        // Apply faults to present Ok members' P2 slices.
        let mut p2_seen = 0usize;
        for (i, m) in members_fx.iter().enumerate() {
            if m.omitted || mark_failed_idx == Some(i) {
                continue;
            }
            let Some((off, _)) = m.p2_coord else {
                continue;
            };
            let roll = match hint {
                Some(AssembleScenarioHint::HostBeatsP2AndEqualHost) => {
                    if p2_seen == 0 {
                        8 // CorruptActiveSlot -> falls back to inactive slot (< latest_seqno)
                    } else {
                        5 // LagTo(< latest_seqno)
                    }
                }
                Some(_) => 0, // Healthy
                None if force_p2_lag => {
                    if rng.random_bool(0.5) {
                        5
                    } else {
                        rng.random_range(8..10u8)
                    }
                }
                None => rng.random_range(0..10u8),
            };
            p2_seen += 1;
            let fault =
                pick_replica_fault(&mut rng, roll, latest_seqno, &mut any_corrupt_slot_injected);
            apply_replica_fault(&m.path, off, &snap_by_seq, fault, pool_guid);
        }

        // Apply faults to equal host config dirs (0..=3).
        for h in 0..host_cfg_paths.len() {
            if pinned_host_ahead == Some(h) {
                continue;
            }
            let roll = match hint {
                Some(AssembleScenarioHint::HostBeatsP2AndEqualHost) => {
                    if h == 0 {
                        0
                    } else {
                        5
                    }
                }
                Some(AssembleScenarioHint::P2BeatsHost) => 5,
                Some(AssembleScenarioHint::Host0BlockerPreservesOrdinal) => {
                    if h == 0 {
                        11
                    } else {
                        0
                    }
                }
                Some(_) => 0,
                None if force_host0_blocker && h == 0 => 11,
                None if force_host0_blocker && h == 1 => rng.random_range(0..10u8),
                None => rng.random_range(0..13u8),
            };
            match roll {
                0..=9 => {
                    let fault = pick_replica_fault(
                        &mut rng,
                        roll,
                        latest_seqno,
                        &mut any_corrupt_slot_injected,
                    );
                    apply_replica_fault(&host_cfg_paths[h], 0, &snap_by_seq, fault, pool_guid);
                }
                10 => {
                    // Remove host config.img from this equal dir (Phase 2 RW heals; RO skips).
                    std::fs::remove_file(&host_cfg_paths[h]).unwrap();
                    host_cfg_removed[h] = true;
                }
                _ => {
                    // Replace equal host dir with a regular file blocker (2/13 chance).
                    let blocker = tmp.path().join(format!("host-blocker-{h}"));
                    std::fs::write(&blocker, b"not-a-dir").unwrap();
                    host_dirs[h] = blocker;
                    host_dir_inaccessible[h] = true;
                    host_cfg_removed[h] = true;
                }
            }
        }

        // Compute surviving (seqno, epoch) across active P2s and host configs separately
        // so we can assert directional epoch winners (host > P2, P2 > host, host > host).
        let mut p2_versions: Vec<(u64, u64)> = Vec::new();
        let mut host_versions: Vec<(u64, u64)> = Vec::new();
        for (i, m) in members_fx.iter().enumerate() {
            if m.omitted || mark_failed_idx == Some(i) {
                continue;
            }
            if let Some((off, _)) = m.p2_coord
                && let Some(ver) = effective_replica_version(&m.path, off, pool_guid)
            {
                p2_versions.push(ver);
            }
        }
        for (h, cfg) in host_cfg_paths.iter().enumerate() {
            if host_cfg_removed[h] {
                continue;
            }
            if let Some(ver) = effective_replica_version(cfg, 0, pool_guid) {
                host_versions.push(ver);
            }
        }
        let mut active_versions: Vec<(u64, u64)> =
            Vec::with_capacity(p2_versions.len() + host_versions.len());
        active_versions.extend_from_slice(&p2_versions);
        active_versions.extend_from_slice(&host_versions);

        // ---- Build 0..=2 spares (fresh/multi-slice resume spares, stale P2 spares, or cloned active disk) ----
        let mut spare_paths: Vec<PathBuf> = Vec::new();
        let mut expected_resume: Vec<ResumeCandidate> = Vec::new();
        let mut held_stale_locks = Vec::new();
        let mut unlocked_stale_paths: Vec<PathBuf> = Vec::new();
        let mut injected_clone = false;
        let mut cloned_p2_ver: Option<(u64, u64)> = None;
        let mut written_rebuild_state: Option<(RebuildState, PathBuf)> = None;

        let active_max_seqno = active_versions.iter().map(|&(s, _)| s).max();

        for s_idx in 0..n_spares {
            let spare_path = tmp.path().join(format!("spare-{s_idx}.img"));
            let kind_roll = match hint {
                Some(AssembleScenarioHint::ClonedActiveMember) => 0,
                Some(AssembleScenarioHint::ReadOnlyWithStaleSpares) => 25,
                Some(AssembleScenarioHint::RebuildResumeAndGrownBind) => 75,
                _ => rng.random_range(0..100u8),
            };

            // Cloned present active member (~15% on first spare when not already shrunk).
            if !injected_clone && !injected_shrink && kind_roll < 15 {
                let present_ok: Vec<&MemberFixture> = members_fx
                    .iter()
                    .filter(|m| !m.omitted && !m.shrunk)
                    .collect();
                if let Some(victim) = present_ok
                    .get(rng.random_range(0..present_ok.len()))
                    .copied()
                {
                    let clone_len =
                        victim.usable_bytes + if rng.random_bool(0.5) { 0 } else { 4096 };
                    let p2_snap = snap_by_seq[&1].as_slice();
                    let (_, clone_p2_coord) = write_seeded_member_disk(
                        &mut rng,
                        &spare_path,
                        victim.role,
                        "cloned-active",
                        victim.part_uuid,
                        clone_len,
                        victim.meta_uuid.map(|u| (u, Some(p2_snap))),
                    );
                    if let Some((off, _)) = clone_p2_coord {
                        cloned_p2_ver = effective_replica_version(&spare_path, off, pool_guid);
                    }
                    spare_paths.push(spare_path);
                    injected_clone = true;
                    continue;
                }
            }

            // Stale / ejected P2 spare from seqno 1 (~35% when active pool is at seqno >= 2).
            if active_max_seqno.is_some_and(|s| s >= 2) && kind_roll < 50 {
                let stale_pu = rand_nonzero_guid(&mut rng);
                let stale_mu = rand_nonzero_guid(&mut rng);
                write_seeded_member_disk(
                    &mut rng,
                    &spare_path,
                    MemberRole::Data,
                    "stale-ejected",
                    stale_pu,
                    3 << 20,
                    Some((stale_mu, Some(&snap_by_seq[&1]))),
                );
                let canon_spare = std::fs::canonicalize(&spare_path).unwrap();
                expected_resume.push(ResumeCandidate {
                    spare_path: canon_spare,
                    part_uuid: Some(stale_pu),
                    meta_part_uuid: Some(stale_mu),
                });
                let lock_stale = match hint {
                    Some(AssembleScenarioHint::ReadOnlyWithStaleSpares) => s_idx == 0,
                    _ => rng.random_bool(0.5),
                };
                if lock_stale {
                    held_stale_locks
                        .push(open_exclusive_backing::<ReadWrite>(&spare_path).unwrap());
                } else {
                    unlocked_stale_paths.push(spare_path.clone());
                }
                spare_paths.push(spare_path);
                continue;
            }

            // Fresh / resume spare via dedicated helper.
            let (spare_payload_uuids, spare_meta_uuid) =
                write_seeded_fresh_spare(&mut rng, &spare_path);

            let canon_spare = std::fs::canonicalize(&spare_path).unwrap();
            for &spu in &spare_payload_uuids {
                expected_resume.push(ResumeCandidate {
                    spare_path: canon_spare.clone(),
                    part_uuid: Some(spu),
                    meta_part_uuid: spare_meta_uuid,
                });
            }

            // If a member is marked Failed at latest_seqno, persist a real `rebuild.state`
            // referencing this fresh spare!
            if written_rebuild_state.is_none()
                && let Some(fi) = mark_failed_idx
                && active_max_seqno == Some(latest_seqno)
            {
                let old_m = &meta_by_seq[&latest_seqno].members[fi];
                let rstate = RebuildState {
                    array_guid: pool_guid,
                    member_role: old_m.role(),
                    clean_pause: rng.random_bool(0.5),
                    old_part_uuid: old_m.part_uuid,
                    new_part_uuid: PayloadPartUuid::try_from(spare_payload_uuids[0]).unwrap(),
                    new_meta_part_uuid: spare_meta_uuid.map(|u| MetaPartUuid::try_from(u).unwrap()),
                    new_intent_part_uuid: None,
                    cursor_granule: rng.random_range(1..=128u64),
                    parity_epoch: old_m.parity_epoch(),
                };
                written_rebuild_state = Some((rstate, canon_spare));
            }

            spare_paths.push(spare_path);
        }

        // Write `rebuild.state` into an explicit intent_log_dir when armed.
        let intent_dir = tmp.path().join("intent");
        if let Some((ref rstate, _)) = written_rebuild_state {
            let rpath = rebuild_state_path(&intent_dir, &pool_guid.to_hex());
            write_rebuild_state(&rpath, rstate).unwrap();
        }

        // Assemble the shuffled device list passed to `assemble_for_daemon`.
        let mut devices: Vec<PathBuf> = members_fx
            .iter()
            .filter(|m| !m.omitted)
            .map(|m| m.path.clone())
            .collect();
        devices.extend(spare_paths.iter().cloned());
        shuffle_vec(&mut rng, &mut devices);

        // ---- Compute exact expected oracle outcome ----
        // 1. Check whether ANY valid config exists across all probed disks & existing host dirs.
        let mut all_valid_versions: Vec<(u64, u64)> = active_versions.clone();
        if let Some(fi) = mark_failed_idx
            && !members_fx[fi].omitted
            && let Some((off, _)) = members_fx[fi].p2_coord
            && let Some(ver) = effective_replica_version(&members_fx[fi].path, off, pool_guid)
        {
            all_valid_versions.push(ver);
        }
        if let Some(ver) = cloned_p2_ver {
            all_valid_versions.push(ver);
        }
        // Any stale spare in `devices` also has a valid seqno-1 P2 if active_max_seqno >= 2.
        let has_any_valid_config = !all_valid_versions.is_empty();

        // 2. Pre-assembly locality: `Local` iff >=1 valid host config matches `pool_guid`,
        //    `LocalCorrupt` if files exist with zero valid copies, else `Foreign`.
        let host_preexisting: Vec<bool> = host_dirs
            .iter()
            .map(|d| host_config_path(&d.join(pool_guid.to_hex())).is_file())
            .collect();
        let expected_locality = if !host_versions.is_empty() {
            PoolLocality::Local
        } else if host_preexisting.iter().any(|&ex| ex) {
            PoolLocality::LocalCorrupt
        } else {
            PoolLocality::Foreign
        };

        // 3. Determine winning `(seqno, epoch)` and `ArrayMeta` from surviving replicas.
        let winning_ver = all_valid_versions.iter().copied().max();

        let mut opts = OpenPoolOptions::for_pool(pool_guid.to_hex());
        opts.host_config_dirs = host_dirs.clone();
        opts.intent_log_dir = Some(intent_dir.clone());
        opts.allow_degraded = allow_degraded;
        opts.allow_foreign = allow_foreign;
        opts.read_only = read_only;
        opts.auto_scan_when_empty = false;

        let res = assemble_for_daemon(&devices, &opts, &reactor);

        // ---- Exact fail-closed vs success oracle verification ----
        if !has_any_valid_config {
            let err = res
                .err()
                .expect("zero valid config replicas must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<PoolSelectError>(),
                    Some(PoolSelectError::NotFound(_))
                ),
                "seed {seed:#x} iter {iter}: expected NotFound, got {err:#}"
            );
            fail_not_found += 1;
            continue;
        }

        if expected_locality == PoolLocality::Foreign && !allow_foreign {
            let err = res.err().expect("foreign pool must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<AssembleError>(),
                    Some(AssembleError::ForeignPool { pool_guid: g, .. }) if *g == pool_guid_raw
                ),
                "seed {seed:#x} iter {iter}: expected ForeignPool, got {err:#}"
            );
            fail_foreign += 1;
            continue;
        }
        if expected_locality == PoolLocality::LocalCorrupt && !allow_foreign {
            let err = res
                .err()
                .expect("corrupt local host config must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<PoolSelectError>(),
                    Some(PoolSelectError::Corrupt(_))
                ),
                "seed {seed:#x} iter {iter}: expected PoolSelectError::Corrupt, got {err:#}"
            );
            fail_foreign += 1;
            continue;
        }

        let win_ver = winning_ver.unwrap();
        let win_seq = win_ver.0;
        let win_meta = &meta_by_seq[&win_seq];

        if injected_shrink || injected_clone {
            let err = res
                .err()
                .expect("shrunk or cloned active disk must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<AssembleError>(),
                    Some(AssembleError::IdentityBindFailed { .. })
                ),
                "seed {seed:#x} iter {iter}: expected IdentityBindFailed (shrunk={injected_shrink}, clone={injected_clone}), got {err:#}"
            );
            if injected_shrink {
                fail_shrunk += 1;
            }
            if injected_clone {
                fail_cloned += 1;
            }
            continue;
        }

        // Check degraded gate (mirrors resolve.rs exact Data-then-Parity check:
        // already-committed `MemberState::Failed` members assemble without
        // `--allow-degraded`; only newly absent `MemberState::Ok` members require it).
        let mut expected_degraded: Option<(&'static str, &'static str)> = None;
        for (i, m) in win_meta.members.iter().enumerate() {
            if m.role() == MemberRole::Data
                && m.state == MemberState::Ok
                && members_fx[i].omitted
                && !allow_degraded
            {
                expected_degraded = Some(("data", "missing"));
                break;
            }
        }
        if expected_degraded.is_none() {
            for (i, m) in win_meta.members.iter().enumerate() {
                if m.role() == MemberRole::Parity
                    && m.state == MemberState::Ok
                    && members_fx[i].omitted
                    && !allow_degraded
                {
                    expected_degraded = Some(("parity", "missing"));
                    break;
                }
            }
        }

        if let Some((exp_role, exp_reason)) = expected_degraded {
            let err = res
                .err()
                .expect("degraded array without flag must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<AssembleError>(),
                    Some(AssembleError::DegradedRequiresFlag { role, reason, .. })
                        if *role == exp_role && *reason == exp_reason
                ),
                "seed {seed:#x} iter {iter}: expected DegradedRequiresFlag({exp_role}, {exp_reason}), got {err:#}"
            );
            fail_degraded_flag += 1;
            continue;
        }

        // Otherwise, assembly MUST succeed!
        let asm = res.unwrap_or_else(|e| {
            panic!(
                "seed {seed:#x} iter {iter} (D={d} P={p} placement={placement:?} \
                 n_host={n_host_dirs} ro={read_only} deg={allow_degraded} \
                 for={allow_foreign}): unexpected assemble_for_daemon failure: {e:#}"
            )
        });
        ok_assemblies += 1;
        if read_only {
            ro_assemblies_verified += 1;
        }
        if all_valid_versions.iter().any(|&v| v < win_ver) {
            lagging_epoch_wins_verified += 1;
        }
        if any_corrupt_slot_injected {
            corrupt_slot_recoveries += 1;
        }
        let p2_max_ver = p2_versions.iter().copied().max();
        let host_max_ver = host_versions.iter().copied().max();
        if placement != ConfigPlacement::Host
            && host_max_ver == Some(win_ver)
            && p2_max_ver.is_none_or(|v| v < win_ver)
        {
            host_beat_p2 += 1;
        }
        if n_host_dirs >= 1
            && p2_max_ver == Some(win_ver)
            && host_max_ver.is_none_or(|v| v < win_ver)
        {
            p2_beat_host += 1;
        }
        if n_host_dirs >= 2
            && host_max_ver == Some(win_ver)
            && p2_max_ver.is_none_or(|v| v < win_ver)
            && (host_versions.iter().any(|&v| v < win_ver) || host_versions.len() < n_host_dirs)
        {
            equal_host_beat_host += 1;
        }

        // 1. Exact winning seqno, ArrayMeta, and locality.
        assert_eq!(
            asm.seqno, win_seq,
            "seed {seed:#x} iter {iter}: wrong winning seqno"
        );
        assert_eq!(
            asm.meta, *win_meta,
            "seed {seed:#x} iter {iter}: wrong winning ArrayMeta"
        );
        assert_eq!(asm.locality, expected_locality);

        // 2. Zero misbinds, zero duplicate PayloadPartUuid, zero duplicate backing paths,
        //    exact present vs absent slots, and grown disks bind with logical usable_bytes.
        assert_eq!(asm.data.len(), d);
        assert_eq!(asm.parity.len(), p);

        let mut seen_part_uuids: BTreeSet<Guid> = BTreeSet::new();
        let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let mut active_canon_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let layout = win_meta.to_layout().unwrap();
        let parity_cover = layout.required_parity_len_aligned(
            asm.data.iter().map(|dm| dm.payload_len),
            u64::from(win_meta.io_align),
        );

        for (idx, md) in asm.data.iter().chain(asm.parity.iter()).enumerate() {
            let fx = &members_fx[idx];
            let exp_m = &win_meta.members[idx];
            assert_eq!(md.member, *exp_m);
            assert!(seen_part_uuids.insert(md.member.part_uuid.as_guid()));

            if fx.omitted {
                let expected_absent_len = if idx < d {
                    exp_m.usable_bytes
                } else {
                    parity_cover.max(exp_m.usable_bytes)
                };
                assert!(md.dev.is_none());
                assert!(md.meta_dev.is_none());
                assert!(md.path.as_os_str().is_empty());
                assert_eq!(md.payload_len, expected_absent_len);
                assert_eq!(md.absent_ok, exp_m.state == MemberState::Ok);
            } else {
                assert!(md.dev.is_some());
                assert!(!md.absent_ok);
                assert_eq!(md.payload_len, exp_m.usable_bytes);
                let canon_fx = std::fs::canonicalize(&fx.path).unwrap();
                assert_eq!(md.path, canon_fx);
                assert!(seen_paths.insert(md.path.clone()));
                active_canon_paths.insert(canon_fx);
                assert_eq!(md.meta_dev.is_some(), fx.meta_uuid.is_some());
                if fx.grown {
                    grown_binds_verified += 1;
                }
            }
        }

        // 3. Active ConfigMirror replicas: only present Ok config-bearing members + accessible
        //    host dirs with preserved ordinals; never stale spares or Failed members.
        let expected_disk_mirror_pus: BTreeSet<PayloadPartUuid> = win_meta
            .members
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                (m.state == MemberState::Ok && m.meta_part_uuid.is_some() && !members_fx[i].omitted)
                    .then_some(m.part_uuid)
            })
            .collect();
        let mut got_disk_mirror_pus: BTreeSet<PayloadPartUuid> = BTreeSet::new();
        let mut got_host_ordinals: Vec<usize> = Vec::new();
        for (_, id, tag) in asm.mirror.replicas_with_tags() {
            match (id, tag) {
                (ReplicaId::Disk(_), MirrorReplicaTag::Disk(pu)) => {
                    assert!(
                        got_disk_mirror_pus.insert(*pu),
                        "duplicate disk replica in mirror"
                    );
                }
                (ReplicaId::Host(ord), MirrorReplicaTag::Host(hp)) => {
                    assert!(!host_dir_inaccessible[ord]);
                    assert!(asm.host_paths.contains(hp));
                    got_host_ordinals.push(ord);
                }
                other => panic!("unexpected replica tag pair: {other:?}"),
            }
        }
        assert_eq!(
            got_disk_mirror_pus, expected_disk_mirror_pus,
            "seed {seed:#x} iter {iter}: active disk ConfigMirror replica set mismatch"
        );
        let expected_host_ordinals: Vec<usize> = (0..host_dirs.len())
            .filter(|&ord| !host_dir_inaccessible[ord] && (!read_only || host_preexisting[ord]))
            .collect();
        assert_eq!(
            got_host_ordinals, expected_host_ordinals,
            "seed {seed:#x} iter {iter}: equal host dir ordinals mismatch"
        );
        if host_dir_inaccessible[0] && got_host_ordinals.iter().any(|&ord| ord > 0) {
            host_idx0_skipped_preserved_ordinal += 1;
        }
        // Verify RO never created missing host config.img files (including n_host_dirs == 0 empty dir).
        if read_only {
            for (h, dir) in host_dirs.iter().enumerate() {
                if !host_preexisting[h] && !host_dir_inaccessible[h] {
                    let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
                    assert!(
                        !cfg.exists(),
                        "seed {seed:#x} iter {iter}: read-only assembly created missing host config.img"
                    );
                }
            }
        }

        // 4. Stale spares: locked stale spares never blocked assembly, and unlocked stale
        //    spares remain unlocked while `asm` is alive!
        if !held_stale_locks.is_empty() {
            stale_locked_ignored += held_stale_locks.len();
            stale_spares_excluded += held_stale_locks.len();
        }
        for sp in &unlocked_stale_paths {
            assert!(
                open_exclusive_backing::<ReadWrite>(sp).is_ok(),
                "seed {seed:#x} iter {iter}: stale spare {} was unexpectedly locked by assembly",
                sp.display()
            );
            stale_spares_excluded += 1;
        }

        // 5. `collect_resume_candidates` invariants (via `asm.resume_candidates` in RW mode,
        //    and direct `collect_resume_candidates` verification in RO mode).
        let expected_resume_set: BTreeSet<(PathBuf, Option<Guid>, Option<Guid>)> = expected_resume
            .iter()
            .map(|c| (c.spare_path.clone(), c.part_uuid, c.meta_part_uuid))
            .collect();

        let check_resume_cands = |cands: &[ResumeCandidate]| {
            let mut seen_cands: BTreeSet<(PathBuf, Option<Guid>, Option<Guid>)> = BTreeSet::new();
            for c in cands {
                assert!(
                    !active_canon_paths.contains(&c.spare_path),
                    "seed {seed:#x} iter {iter}: active member leaked into resume_candidates: {c:?}"
                );
                assert!(
                    seen_cands.insert((c.spare_path.clone(), c.part_uuid, c.meta_part_uuid)),
                    "seed {seed:#x} iter {iter}: duplicate resume candidate: {c:?}"
                );
            }
            assert_eq!(
                seen_cands, expected_resume_set,
                "seed {seed:#x} iter {iter}: resume_candidates mismatch"
            );
        };

        if read_only {
            assert!(
                asm.resume_candidates.is_empty(),
                "seed {seed:#x} iter {iter}: read-only assembly must emit zero resume candidates"
            );
            let probed = probe_disks(&devices, &ProbeOptions::default()).unwrap();
            let direct_cands = collect_resume_candidates(&[], &asm.data, &asm.parity, &probed);
            check_resume_cands(&direct_cands);
            if !direct_cands.is_empty() {
                resume_candidates_verified += direct_cands.len();
            }
        } else {
            check_resume_cands(&asm.resume_candidates);
            if !asm.resume_candidates.is_empty() {
                resume_candidates_verified += asm.resume_candidates.len();
            }
            // Verify `rebuild.state` persistence + candidate matching + resume decision!
            if let Some((ref expected_rstate, ref expected_spare_path)) = written_rebuild_state {
                let rpath = rebuild_state_path(&asm.intent_log_dir, &pool_guid.to_hex());
                let loaded = read_rebuild_state(&rpath)
                    .unwrap()
                    .expect("rebuild.state present");
                assert_eq!(&loaded, expected_rstate);
                let matched = asm
                    .resume_candidates
                    .iter()
                    .find(|c| c.part_uuid == Some(loaded.new_part_uuid.as_guid()))
                    .expect("rebuild.state spare must be present in resume_candidates");
                assert_eq!(&matched.spare_path, expected_spare_path);
                assert_eq!(
                    matched.meta_part_uuid,
                    loaded.new_meta_part_uuid.map(MetaPartUuid::as_guid)
                );
                let old_m = asm
                    .meta
                    .members
                    .iter()
                    .find(|m| m.part_uuid == loaded.old_part_uuid)
                    .unwrap();
                let gpr = asm.meta.region_size / asm.meta.granule_size;
                let dirty_probe = [0u64];
                let decision = compute_resume_plan(
                    &loaded,
                    old_m.role(),
                    old_m.state == MemberState::Failed,
                    old_m.parity_epoch(),
                    Some(&dirty_probe),
                    gpr,
                );
                let expected_decision = if old_m.role() == MemberRole::Parity && !loaded.clean_pause
                {
                    RebuildResumeDecision::RecomputeRegionsThenResume {
                        regions: vec![0],
                        cursor_granule: loaded.cursor_granule,
                    }
                } else {
                    RebuildResumeDecision::ResumeAt(loaded.cursor_granule)
                };
                assert_eq!(decision, expected_decision);
                rebuild_state_resumes_verified += 1;
            }
        }

        drop(asm);
        drop(held_stale_locks);
    }

    reactor.cancel_and_drain();

    // Non-vacuous coverage assertions across every required dimension.
    if iters >= STRATIFIED_ASSEMBLE_SCENARIOS {
        assert!(
            d_hits.iter().all(|&c| c > 0),
            "missed D in 1..=6: {d_hits:?}"
        );
        assert!(
            p_hits.iter().all(|&c| c > 0),
            "missed P in 1..=3: {p_hits:?}"
        );
        assert!(
            placement_hits.iter().all(|&c| c > 0),
            "missed ConfigPlacement: {placement_hits:?}"
        );
        assert!(
            host_dir_count_hits.iter().all(|&c| c > 0),
            "missed host_dir counts 0..=3: {host_dir_count_hits:?}"
        );
        assert!(
            spare_count_hits.iter().all(|&c| c > 0),
            "missed spare counts 0..=2: {spare_count_hits:?}"
        );
        assert!(ok_assemblies > 0);
        assert!(
            fail_foreign > 0
                && fail_not_found > 0
                && fail_shrunk > 0
                && fail_cloned > 0
                && fail_degraded_flag > 0
        );
        assert!(grown_binds_verified > 0);
        assert!(lagging_epoch_wins_verified > 0 && corrupt_slot_recoveries > 0);
        assert!(
            host_beat_p2 > 0 && p2_beat_host > 0 && equal_host_beat_host > 0,
            "directional epoch winners missed: host_beat_p2={host_beat_p2} p2_beat_host={p2_beat_host} equal_host_beat_host={equal_host_beat_host}"
        );
        assert!(
            host_idx0_skipped_preserved_ordinal > 0,
            "missed inaccessible host-0 skip with preserved non-zero host ordinal"
        );
        assert!(stale_spares_excluded > 0 && stale_locked_ignored > 0);
        assert!(resume_candidates_verified > 0 && rebuild_state_resumes_verified > 0);
        assert!(ro_assemblies_verified > 0);
    }

    eprintln!(
        "[assemble_fuzz] seed={seed:#x} iters={iters} D={d_hits:?} P={p_hits:?} \
         placement={placement_hits:?} hosts={host_dir_count_hits:?} spares={spare_count_hits:?} \
         ok={ok_assemblies} ro={ro_assemblies_verified} foreign={fail_foreign} \
         not_found={fail_not_found} shrunk={fail_shrunk} cloned={fail_cloned} \
         degraded_err={fail_degraded_flag} grown={grown_binds_verified} \
         lag_wins={lagging_epoch_wins_verified} host>p2={host_beat_p2} p2>host={p2_beat_host} \
         host>host={equal_host_beat_host} host0_skip={host_idx0_skipped_preserved_ordinal} \
         corrupt_recover={corrupt_slot_recoveries} stale_excl={stale_spares_excluded} \
         stale_locked={stale_locked_ignored} resume_cands={resume_candidates_verified} \
         rebuild_resume={rebuild_state_resumes_verified}"
    );
}

#[test]
fn local_corrupt_zero_byte_config_img_refused_when_foreign_disallowed() {
    use crate::disk::select::{PoolSelectError, classify_pool_locality};

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let orig_host = tmp.path().join("orig_host");
    let corrupt_host = tmp.path().join("corrupt_host");
    let pool_guid = guid(77);

    let (d0_pu, d0_mu, d0_len, d0_p2) =
        write_member_gpt(&d0, MemberRole::Data, "data-0", "corruptpool", true);
    let (p0_pu, p0_mu, p0_len, p0_p2) =
        write_member_gpt(&p0, MemberRole::Parity, "parity-0", "corruptpool", true);
    let usable = d0_len.min(p0_len);
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new("corruptpool").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable,
                Some(MetaPartUuid::try_from(d0_mu).unwrap()),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                usable,
                0,
                Some(MetaPartUuid::try_from(p0_mu).unwrap()),
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    let orig_cfg = host_config_path(&orig_host.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&orig_cfg).unwrap();
    let (_, d0_off, d0_p2_len) = d0_p2.unwrap();
    let (_, p0_off, p0_p2_len) = p0_p2.unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(d0_off, d0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(d0_mu).unwrap()),
            ),
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p0_off, p0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(p0_mu).unwrap()),
            ),
            (FileDev::open(&orig_cfg, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    // Place a 0-byte `config.img` in `corrupt_host/<guid>/config.img`.
    let zero_cfg = host_config_path(&corrupt_host.join(pool_guid.to_hex()));
    std::fs::create_dir_all(zero_cfg.parent().unwrap()).unwrap();
    std::fs::write(&zero_cfg, b"").unwrap();
    assert_eq!(
        classify_pool_locality(pool_guid, std::slice::from_ref(&corrupt_host)),
        PoolLocality::LocalCorrupt
    );

    let mut opts = OpenPoolOptions::for_pool("corruptpool");
    opts.host_config_dirs = vec![corrupt_host.clone()];
    opts.allow_foreign = false;
    opts.auto_scan_when_empty = false;

    let off_err = open_offline_pool(&[d0.clone(), p0.clone()], &opts)
        .err()
        .expect("open_offline_pool(allow_foreign=false) must refuse LocalCorrupt");
    assert!(
        matches!(
            off_err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Corrupt(_))
        ),
        "expected PoolSelectError::Corrupt, got: {off_err:#}"
    );

    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let daemon_err = assemble_for_daemon(&[d0, p0], &opts, &reactor)
        .err()
        .expect("assemble_for_daemon(allow_foreign=false) must refuse LocalCorrupt");
    assert!(
        matches!(
            daemon_err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Corrupt(_))
        ),
        "expected PoolSelectError::Corrupt, got: {daemon_err:#}"
    );
    reactor.cancel_and_drain();
}

#[test]
fn phase2_open_pool_locked_failure_rolls_back_newly_created_config_img() {
    use crate::disk::host_config::read_verified_config_img;
    use crate::disk::select::classify_pool_locality;

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");
    let host_b = tmp.path().join("host-b");
    let pool_guid = guid(88);

    let (d0_pu, d0_mu, d0_len, d0_p2) =
        write_member_gpt(&d0, MemberRole::Data, "data-0", "rollbackpool", true);
    let (p0_pu, p0_mu, p0_len, p0_p2) =
        write_member_gpt(&p0, MemberRole::Parity, "parity-0", "rollbackpool", true);
    let usable = d0_len.min(p0_len);
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new("rollbackpool").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 2,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable,
                Some(MetaPartUuid::try_from(d0_mu).unwrap()),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                usable,
                0,
                Some(MetaPartUuid::try_from(p0_mu).unwrap()),
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&cfg_a).unwrap();
    let (_, d0_off, d0_p2_len) = d0_p2.unwrap();
    let (_, p0_off, p0_p2_len) = p0_p2.unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(d0_off, d0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(d0_mu).unwrap()),
            ),
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p0_off, p0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(p0_mu).unwrap()),
            ),
            (FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    // Case 1: `host_a` has pre-existing valid `config.img`; `host_b` is empty.
    // Inject a concurrent seqno bump via `PHASE1_AFTER_HOOK` so Phase 2 creates
    // `host_b/<guid>/config.img` at `resolve.rs:461` and then fails on `ConfigDrift`.
    let cfg_b = host_config_path(&host_b.join(pool_guid.to_hex()));
    assert!(!cfg_b.exists());
    let d0_hook = d0.clone();
    let p0_hook = p0.clone();
    let cfg_a_hook = cfg_a.clone();
    let expected_pg = PoolGuid::try_from(pool_guid).unwrap();
    PHASE1_AFTER_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            let (mut m, _) = smol::block_on(ConfigMirror::assemble(
                vec![
                    (
                        FileDev::open(&d0_hook, true)
                            .unwrap()
                            .slice(d0_off, d0_p2_len)
                            .unwrap(),
                        ReplicaId::Disk(MetaPartUuid::try_from(d0_mu).unwrap()),
                    ),
                    (
                        FileDev::open(&p0_hook, true)
                            .unwrap()
                            .slice(p0_off, p0_p2_len)
                            .unwrap(),
                        ReplicaId::Disk(MetaPartUuid::try_from(p0_mu).unwrap()),
                    ),
                    (
                        FileDev::open(&cfg_a_hook, true).unwrap(),
                        ReplicaId::Host(0),
                    ),
                ],
                Some(&expected_pg),
            ))
            .unwrap();
            smol::block_on(m.update(|meta| {
                meta.expected_host_replicas = 3;
            }))
            .unwrap();
        }));
    });

    let mut opts = OpenPoolOptions::for_pool("rollbackpool");
    opts.host_config_dirs = vec![host_a.clone(), host_b.clone()];
    opts.auto_scan_when_empty = false;
    let err = open_offline_pool(&[d0.clone(), p0.clone()], &opts)
        .err()
        .expect("injected Phase-2 config drift must fail");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::ConfigDrift { .. })
        ),
        "expected ConfigDrift, got: {err:#}"
    );
    assert!(
        !cfg_b.exists() && !cfg_b.parent().unwrap().exists(),
        "Phase-2 failure must roll back newly created host_b config.img and pool dir"
    );
    assert!(
        read_verified_config_img(&cfg_a).is_some(),
        "pre-existing host_a config.img must remain intact"
    );

    // Case 2: Foreign boot (`allow_foreign = true`) with empty `host_b` that fails in
    // `assemble_for_daemon` (missing parity without `--allow-degraded`) must also roll back
    // newly created `host_b/<guid>/config.img`, leaving locality `Foreign`.
    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut foreign_opts = OpenPoolOptions::for_pool("rollbackpool");
    foreign_opts.host_config_dirs = vec![host_b.clone()];
    foreign_opts.allow_foreign = true;
    foreign_opts.allow_degraded = false;
    foreign_opts.auto_scan_when_empty = false;
    let deg_err = assemble_for_daemon(std::slice::from_ref(&d0), &foreign_opts, &reactor)
        .err()
        .expect("missing parity without allow_degraded must fail");
    assert!(
        matches!(
            deg_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::DegradedRequiresFlag { role: "parity", .. })
        ),
        "expected DegradedRequiresFlag, got: {deg_err:#}"
    );
    assert!(
        !cfg_b.exists() && !cfg_b.parent().unwrap().exists(),
        "assemble_for_daemon failure must roll back newly created config.img"
    );
    assert_eq!(
        classify_pool_locality(pool_guid, &[host_b]),
        PoolLocality::Foreign
    );
    reactor.cancel_and_drain();
}

#[test]
fn assemble_allows_committed_failed_data_without_allow_degraded_and_rejects_absent_ok() {
    let dir = tempdir();
    let host_dir = dir.path().join("host");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");

    let pool_guid = PoolGuid::from_bytes([0xC7; 16]).unwrap();
    let (d0_pu, d0_mu, d0_len, d0_p2) =
        write_member_gpt(&d0, MemberRole::Data, "data-0", "faildata", true);
    let (d1_pu, d1_mu, d1_len, _) =
        write_member_gpt(&d1, MemberRole::Data, "data-1", "faildata", true);
    let (p0_pu, p0_mu, p0_len, p0_p2) =
        write_member_gpt(&p0, MemberRole::Parity, "parity-0", "faildata", true);

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: pool_guid,
        array_name: PoolName::new("faildata").unwrap(),
        granule_size: 4096,
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                align_down(d0_len, 4096),
                MetaPartUuid::try_new(d0_mu),
            ),
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d1_pu).unwrap(),
                DataSlot::new(1).unwrap(),
                MemberState::Failed,
                align_down(d1_len, 4096),
                MetaPartUuid::try_new(d1_mu),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                align_down(p0_len, 4096),
                0,
                MetaPartUuid::try_new(p0_mu),
                None,
            ),
        ],
        lineage: Vec::new(),
    };

    let (d0_p2_path, d0_p2_off, d0_p2_len) = d0_p2.unwrap();
    let (p0_p2_path, p0_p2_off, p0_p2_len) = p0_p2.unwrap();
    let cfg_path = host_config_path(&host_dir.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&cfg_path).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0_p2_path, true)
                    .unwrap()
                    .slice(d0_p2_off, d0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(d0_mu).unwrap()),
            ),
            (
                FileDev::open(&p0_p2_path, true)
                    .unwrap()
                    .slice(p0_p2_off, p0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(p0_mu).unwrap()),
            ),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut opts = OpenPoolOptions::for_pool("faildata");
    opts.host_config_dirs = vec![host_dir];
    opts.allow_degraded = false;
    opts.auto_scan_when_empty = false;

    // 1. Committed `MemberState::Failed` data disk PRESENT assembles without `--allow-degraded`.
    {
        let asm = assemble_for_daemon(&[d0.clone(), d1.clone(), p0.clone()], &opts, &reactor)
            .expect("present committed-Failed data disk must assemble without --allow-degraded");
        assert_eq!(asm.data.len(), 2);
        assert_eq!(asm.data[1].member.state, MemberState::Failed);
        assert!(asm.data[1].dev.is_some());
        assert!(!asm.data[1].absent_ok);
    }

    // 2. Committed `MemberState::Failed` data disk ABSENT also assembles without `--allow-degraded`.
    {
        let asm = assemble_for_daemon(&[d0.clone(), p0.clone()], &opts, &reactor)
            .expect("absent committed-Failed data disk must assemble without --allow-degraded");
        assert_eq!(asm.data.len(), 2);
        assert_eq!(asm.data[1].member.state, MemberState::Failed);
        assert!(asm.data[1].dev.is_none());
        assert!(!asm.data[1].absent_ok);
    }

    // 3. Newly absent `MemberState::Ok` data disk (`d0` omitted) STILL requires `--allow-degraded`.
    let err = assemble_for_daemon(&[d1, p0], &opts, &reactor)
        .err()
        .expect("missing Ok data disk without --allow-degraded must fail");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::DegradedRequiresFlag {
                role: "data",
                reason: "missing",
                ..
            })
        ),
        "expected DegradedRequiresFlag(data, missing), got: {err:#}"
    );
    reactor.cancel_and_drain();
}
