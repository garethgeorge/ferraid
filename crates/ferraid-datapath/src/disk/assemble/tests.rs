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

    // Second ReadOnly request reuses the cached handle cleanly.
    assert!(
        store
            .open_file_dev(key, &path, AccessMode::ReadOnly, true)
            .is_ok()
    );

    // Requesting ReadWrite for the same cached ReadOnly key MUST fail rather
    // than returning a read-only fd.
    let err = store
        .open_file_dev(key, &path, AccessMode::ReadWrite, true)
        .err()
        .expect("cached Ro handle must not satisfy Rw request");
    assert!(
        format!("{err:#}").contains("read-only"),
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
    assert!(
        format!("{drift_err:#}").contains("concurrent config drift"),
        "unexpected drift error: {drift_err:#}"
    );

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
fn f3_phase1_excludes_forked_stale_spare_and_preserves_torn_tentative_discard() {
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
        let plan = plan_gpt_member(path, &b, role, false, has_c, res, "f3pool").unwrap();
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

    // Part B: Torn prepare `Tentative(S+1)` marking `p0` Failed written ONLY
    // to `d0` while `p0` + `host` remain at `Committed(S)` (`p0` still Ok).
    // Phase 1 must union `Committed(S)` Ok meta_part_uuids so `p0` participates
    // and the torn prepare is cleanly discarded back to `Committed(S)`.
    let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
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
    drop(d0_meta);

    // `open_offline_pool` must NOT falsely adopt `Tentative(3)` and must NOT hit
    // phase drift; it discards torn `Tentative(3)` and keeps `p0` Ok at seqno 2.
    let mut opts_torn = OpenPoolOptions::for_pool("f3pool-v2");
    opts_torn.host_config_dirs = vec![host_dir];
    let recovered = open_offline_pool(&[d0, p0], &opts_torn).expect(
        "torn Tentative(S+1) marking p0 Failed must discard cleanly via Committed(S) union",
    );
    assert_eq!(recovered.seqno, 2);
    assert_eq!(recovered.meta.members[1].state, MemberState::Ok);
    assert_eq!(recovered.mirror.disk_count(), 2);
    let _ = DEFAULT_META_PARTITION_BYTES;
}

#[test]
fn f2_and_f4_backing_store_catches_device_key_mismatch_and_gpt_layout_shift() {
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
        let plan = plan_gpt_member(&d0, &b, MemberRole::Data, false, has_c, res, "f4pool").unwrap();
        commit_gpt_member(&d0, &b, &plan).unwrap()
    };
    drop(fmt.meta_slice.take());

    let (key0, _, _) = device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap();
    let (key1, _, _) = device_key_for(&std::fs::metadata(&d1).unwrap()).unwrap();
    assert_ne!(key0, key1);

    // F-2: claiming or inspecting `d0` under `key1` must fail immediately.
    let mut store = BackingStore::new();
    assert!(
        store
            .open_file_dev(key1, &d0, AccessMode::ReadOnly, true)
            .is_err(),
        "exclusive open with mismatched DeviceKey must be rejected"
    );
    assert!(
        store
            .open_file_dev(key1, &d0, AccessMode::ReadOnly, false)
            .is_err(),
        "inspect open with mismatched DeviceKey must be rejected"
    );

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

    // F-4: shifted offset, shifted length, wrong GPT type, or unknown PARTUUID all fail.
    assert!(
        store
            .verify_claimed_slice(
                key0,
                &d0,
                fmt.part_uuid.into(),
                fmt.payload_start + 4096,
                fmt.payload_len,
                None,
                false,
            )
            .is_err(),
        "shifted payload offset must be caught"
    );
    assert!(
        store
            .verify_claimed_slice(
                key0,
                &d0,
                fmt.part_uuid.into(),
                fmt.payload_start,
                fmt.payload_len - 4096,
                None,
                false,
            )
            .is_err(),
        "shifted payload length must be caught"
    );
    assert!(
        store
            .verify_claimed_slice(
                key0,
                &d0,
                meta_pu.into(),
                meta_start,
                meta_len,
                Some(FERRAID_INTENT_TYPE_GUID),
                false,
            )
            .is_err(),
        "wrong GPT type GUID on claimed slice must be caught"
    );
    let bogus_pu = PartUuid::try_from(Guid([0x99; 16])).unwrap();
    assert!(
        store
            .verify_claimed_slice(
                key0,
                &d0,
                bogus_pu,
                fmt.payload_start,
                fmt.payload_len,
                None,
                false,
            )
            .is_err(),
        "missing PARTUUID on claimed GPT must be caught"
    );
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
        let plan = plan_gpt_member(path, &b, role, false, has_c, res, "edgepool").unwrap();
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
    assert!(
        store
            .open_file_dev(key0, &d0, AccessMode::ReadWrite, true)
            .is_err()
    );
    assert!(
        store
            .verify_claimed_slice(
                key0,
                &d0,
                fmt_d0.part_uuid.into(),
                fmt_d0.payload_start,
                fmt_d0.payload_len,
                None,
                false,
            )
            .is_err()
    );

    // 5. slice_uring reports missing key.
    let empty_uring = BTreeMap::new();
    assert!(
        slice_uring(
            &empty_uring,
            SliceCoord {
                key: key0,
                off: 0,
                len: 4096
            }
        )
        .is_err()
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

    // Offline allow_missing_payloads + read_only opens cleanly with just host config.
    let mut off_opts = OpenPoolOptions::for_pool("edgepool");
    off_opts.host_config_dirs = vec![host_dir];
    off_opts.auto_scan_when_empty = false;
    off_opts.read_only = true;
    off_opts.allow_missing_payloads = true;
    let offline = open_offline_pool(&[], &off_opts).unwrap();
    assert_eq!(offline.meta.array_guid, array_guid);
    assert!(offline.disks.is_empty());
    reactor.cancel_and_drain();
}
