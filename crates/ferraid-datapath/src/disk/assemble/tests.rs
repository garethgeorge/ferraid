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
use crate::disk::probe::{ProbedDisk, ProbedSlice, ScanConfig};
use crate::io::uring_dev::UringReactor;
use crate::test_support::{AttachedSet, make_sparse, tempdir};
use ferraid_core::config_store::ReplicaId;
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
    let planned = plan_member_gpt(disk_len, lbs, role, label, pool_name, has_cfg, false).unwrap();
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
    host_dir: Option<&Path>,
    placement: ConfigPlacement,
) -> (Guid, Vec<Guid>, Guid) {
    let pool_guid = guid(name.bytes().fold(1u8, |a, b| a.wrapping_add(b)));
    let has_cfg = placement.has_disk_config();

    let mut data_pus = Vec::new();
    let mut members = Vec::new();
    let mut p2_slices = Vec::new();

    for (i, path) in data_paths.iter().enumerate() {
        let label = format!("data-{i}");
        let (pu, mu, p1_len, p2) = write_member_gpt(path, MemberRole::Data, &label, name, has_cfg);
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
        write_member_gpt(parity_path, MemberRole::Parity, "parity-0", name, has_cfg);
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
        region_size: 1 << 20,
        io_align: DEFAULT_IO_ALIGN,
        members,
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
    if let Some(dir) = host_dir {
        let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();
        mirror_inputs.push((FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(0)));
    }
    smol::block_on(ConfigMirror::format(mirror_inputs, meta)).unwrap();

    (pool_guid, data_pus, p_pu)
}

#[test]
fn assemble_for_daemon_handles_absent_slots_and_inaccessible_host_dir() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let d1 = tmp.path().join("d1.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");

    let (pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
        "tank",
        &[d0.clone(), d1.clone()],
        &p0,
        Some(&host_a),
        ConfigPlacement::OnDisk,
    );

    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let attached = AttachedSet::from_paths(&[d0.clone(), p0.clone()]);
    let mut opts = OpenPoolOptions::for_pool("tank");
    opts.host_config_dir = Some(host_a.clone());
    opts.allow_missing_disks = true;
    opts.scan = attached.scan.clone();

    // Omit d1: must assemble with d1 as dev: None, absent_ok: true, and host replica present.
    let asm = assemble_for_daemon(&opts, &reactor).unwrap();
    assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(asm.locality, PoolLocality::Local);
    assert!(asm.data[0].dev.is_some());
    assert!(asm.data[1].dev.is_none());
    assert!(asm.data[1].absent_ok);
    assert!(asm.parity[0].dev.is_some());
    assert_eq!(
        asm.host_path,
        Some(host_config_path(&host_a.join(pool_guid.to_hex())))
    );
    let host_ids: Vec<ReplicaId> = asm
        .mirror
        .replicas()
        .map(|(_, id)| id)
        .filter(|id| id.is_host())
        .collect();
    assert_eq!(host_ids, vec![ReplicaId::Host(0)]);
    drop(asm);

    // With an inaccessible host dir (regular-file blocker) + allow_foreign, OnDisk still
    // assembles from surviving P2 disk replicas with host_path == None.
    let bad_host = tmp.path().join("not-a-dir");
    std::fs::write(&bad_host, b"blocker").unwrap();
    opts.host_config_dir = Some(bad_host);
    opts.allow_foreign = true;
    let asm2 = assemble_for_daemon(&opts, &reactor).unwrap();
    assert_eq!(asm2.meta.array_guid.as_guid(), pool_guid);
    assert!(asm2.host_path.is_none());
    assert_eq!(asm2.mirror.disk_count(), 2);
}

#[test]
fn open_offline_pool_separates_payload_and_meta_and_rejects_foreign() {
    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_a = tmp.path().join("host-a");
    let host_empty = tmp.path().join("host-empty");

    // Simulate adopted zero-touch data disk (no P2) + formatted parity disk (has P2) under OnDisk.
    let pool_guid = guid(b'v');
    let (d_pu, _, d_len, _) = write_member_gpt(&d0, MemberRole::Data, "data-0", "vault", false);
    let (p_pu, p_mu, p_len, p_p2) =
        write_member_gpt(&p0, MemberRole::Parity, "parity-0", "vault", true);
    let (_, p_off, p_p2_len) = p_p2.unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new("vault").unwrap(),
        region_size: 1 << 20,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                align_down(d_len, 4096),
                None,
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                align_down(p_len, 4096),
                0,
                MetaPartUuid::try_new(p_mu),
                None,
            ),
        ],
    };
    let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&cfg_a).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p_off, p_p2_len)
                    .unwrap(),
                ReplicaId::Disk(MetaPartUuid::try_from(p_mu).unwrap()),
            ),
            (FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    // Foreign rejection when host_empty has no config.img.
    let mut foreign_opts = OpenPoolOptions::for_pool("vault");
    foreign_opts.host_config_dir = Some(host_empty);
    foreign_opts.allow_foreign = false;
    foreign_opts.scan = ScanConfig::only_dir(tmp.path());
    let foreign_err = open_offline_pool(&foreign_opts)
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

    // Offline open works and separates payload/meta cleanly.
    let mut opts = OpenPoolOptions::for_pool("vault");
    opts.host_config_dir = Some(host_a);
    opts.allow_missing_disks = true;
    opts.scan = ScanConfig::only_dir(tmp.path());
    let off = open_offline_pool(&opts).unwrap();
    assert_eq!(off.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(off.locality, PoolLocality::Local);
    let d_off = off.disks.get(&d_pu).unwrap();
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
        Some(&host_a),
        ConfigPlacement::OnDisk,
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
    opts.host_config_dir = Some(host_a.clone());
    opts.scan = ScanConfig::only_dir(tmp.path());

    // Phase 1 read-only open against an empty host_b (allow_foreign) MUST NOT create host_b/config.img!
    let mut ro_opts = opts.clone();
    ro_opts.host_config_dir = Some(host_b.clone());
    ro_opts.allow_foreign = true;
    ro_opts.read_only = true;
    let ro_off = open_offline_pool(&ro_opts)
        .expect("read-only offline open must ignore locked stale P2 spare");
    assert_eq!(ro_off.seqno, active_seqno);
    assert!(
        !host_config_path(&host_b.join(pool_guid.to_hex())).exists(),
        "read-only assembly must never create missing host config.img"
    );
    drop(ro_off);

    // Daemon assembly succeeds even while stale_d0 is flock-locked!
    let mut foreign_rw_opts = opts.clone();
    foreign_rw_opts.host_config_dir = Some(host_b.clone());
    foreign_rw_opts.allow_foreign = true;
    let asm = assemble_for_daemon(&foreign_rw_opts, &reactor)
        .expect("assemble_for_daemon must succeed while stale P2 spare is locked");
    assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
    assert_eq!(asm.data[0].member.part_uuid.as_guid(), d0_pu);
    assert_eq!(asm.parity[0].member.part_uuid.as_guid(), p_pu);
    // Phase 2 (RW) created host_b/config.img only after Phase 1 succeeded.
    assert!(host_config_path(&host_b.join(pool_guid.to_hex())).exists());
    drop(asm);

    // Offline RW open also succeeds while stale_d0 is locked...
    let off = open_offline_pool(&opts)
        .expect("open_offline_pool must succeed while stale P2 spare is locked");
    assert_eq!(off.seqno, active_seqno);
    drop(off);

    // ...and even when stale_d0 is unlocked, open_offline_pool MUST NOT lock it!
    drop(held_stale_lock);
    let off2 = open_offline_pool(&opts).unwrap();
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
    // Brief retry tolerates a concurrent test's `fork()` -> `execve("sfdisk")`
    // pre-`O_CLOEXEC` window temporarily inheriting `off2`'s `d0` open file description.
    let _active_lock = {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        loop {
            match open_exclusive_backing::<ReadWrite>(&d0) {
                Ok(lock) => break lock,
                Err(e) if is_lock_contention(&e) && std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => panic!("expected to acquire active lock on d0: {e:#}"),
            }
        }
    };
    let busy_err = open_offline_pool(&opts)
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
        Some(&host_a),
        ConfigPlacement::OnDisk,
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
    opts.host_config_dir = Some(host_a);
    opts.scan = ScanConfig::only_dir(tmp.path());

    let err = open_offline_pool(&opts)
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
            has_holders: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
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
            has_holders: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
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
            has_holders: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
                path: PathBuf::from("/dev/sdb"),
                slice_off: 1 << 20,
                slice_len: 16 << 20,
                part_uuid: Some(sdb1_pu),
                gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                disk_guid: None,
            }],
            config_slices: Vec::new(),
        },
        // Unclaimed disk with active sysfs holders must never be offered as a spare.
        ProbedDisk {
            key: DeviceKey::Block(8, 32),
            path: PathBuf::from("/dev/sdc"),
            dev_num: (8, 32),
            parent_dev_num: None,
            dev_len_bytes: 20 << 20,
            logical_bs: 512,
            is_block: true,
            is_partition: false,
            has_holders: true,
            disk_guid: None,
            slices: vec![ProbedSlice {
                path: PathBuf::from("/dev/sdc"),
                slice_off: 1 << 20,
                slice_len: 16 << 20,
                part_uuid: Some(guid(0x33)),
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

    let probed = probe_disks(&ScanConfig::only_dir(tmp.path())).unwrap();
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
fn phase1_ignores_retired_spare_catches_split_brain_and_lag_and_recovers_via_accept_replica() {
    use crate::disk::member_format::{commit_gpt_member, find_member_gpt_layout, plan_gpt_member};
    use ferraid_core::config_store::ConfigStoreError;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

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
        let plan = plan_gpt_member(path, b.as_backing_ref(), role, true, false, "f3pool").unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = format_disk(&d0, MemberRole::Data);
    let fmt_p0 = format_disk(&p0, MemberRole::Parity);
    let fmt_stale = format_disk(&stale, MemberRole::Data);

    let array_guid = PoolGuid::from_bytes([0xF3; 16]).unwrap();
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let doc1 = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("f3pool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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
    // Advance active pool to seqno 2 (`f3pool-v2`).
    smol::block_on(mirror.update(|m| {
        m.array_name = PoolName::new("f3pool-v2").unwrap();
    }))
    .unwrap();
    drop(mirror);

    // Part A: A retired/ejected spare carrying the same `array_guid` at an OLDER
    // seqno (`seqno 1 < 2`) is warned and ignored cleanly in Phase 1 and Phase 2.
    let mut stale_doc = doc1.clone();
    stale_doc.members[0].part_uuid = fmt_stale.part_uuid;
    stale_doc.members[0].meta_part_uuid = Some(m_stale);
    let mut stale_mirror = smol::block_on(ConfigMirror::format(
        vec![(fmt_stale.meta_slice.unwrap(), ReplicaId::Disk(m_stale))],
        stale_doc,
    ))
    .unwrap();

    let all_three = AttachedSet::from_paths(&[d0.clone(), p0.clone(), stale.clone()]);
    let active_two = AttachedSet::from_paths(&[d0.clone(), p0.clone()]);

    let mut opts = OpenPoolOptions::for_pool("f3pool-v2");
    opts.host_config_dir = Some(host_dir.clone());
    opts.scan = all_three.scan.clone();
    let opened = open_offline_pool(&opts)
        .expect("retired spare at older seqno must be ignored and must not block assembly");
    assert_eq!(opened.seqno, 2);
    assert_eq!(opened.meta.array_name, "f3pool-v2");
    assert_eq!(opened.mirror.disk_count(), 2);
    drop(opened);

    // `inspect_pool_readonly` works locklessly while exclusive locks are held
    // and rejects foreign pools unless `allow_foreign` is set.
    let lock_d0 =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&d0).unwrap();
    let lock_p0 =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&p0).unwrap();
    let lock_cfg =
        crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&cfg_path)
            .unwrap();
    opts.scan = active_two.scan.clone();
    let inspected =
        super::inspect_pool_readonly(&opts).expect("inspect_pool_readonly must succeed locklessly");
    assert_eq!(inspected.seqno, 2);
    assert_eq!(inspected.locality, crate::disk::select::PoolLocality::Local);
    assert_eq!(inspected.host_config_dir, host_dir);
    assert_eq!(inspected.present_members.len(), 2);
    drop((lock_d0, lock_p0, lock_cfg));

    let foreign_dir = dir.path().join("empty_pools");
    std::fs::create_dir_all(&foreign_dir).unwrap();
    let mut foreign_opts = OpenPoolOptions::for_pool("f3pool-v2");
    foreign_opts.host_config_dir = Some(foreign_dir);
    foreign_opts.scan = active_two.scan.clone();
    let foreign_err = super::inspect_pool_readonly(&foreign_opts).err().unwrap();
    assert!(matches!(
        foreign_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::ForeignPool { .. })
    ));
    foreign_opts.allow_foreign = true;
    let foreign_ok = super::inspect_pool_readonly(&foreign_opts)
        .expect("allow_foreign must inspect foreign pool locklessly");
    assert_eq!(
        foreign_ok.locality,
        crate::disk::select::PoolLocality::Foreign
    );
    assert_eq!(foreign_ok.seqno, 2);

    // Part B: Equal-seqno split-brain (`stale` also at seqno 2 with conflicting
    // content) MUST be refused with `ConfigStoreError::Diverged { seqno: 2, replicas }`.
    smol::block_on(stale_mirror.update(|m| {
        m.array_name = PoolName::new("f3pool-fork").unwrap();
    }))
    .unwrap();
    drop(stale_mirror);

    opts.scan = all_three.scan.clone();
    let div_err = open_offline_pool(&opts)
        .err()
        .expect("equal-seqno split-brain must be refused");
    assert!(matches!(
        div_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::CorruptConfig {
            source: ConfigStoreError::Diverged { seqno: 2, replicas },
            ..
        }) if replicas.len() >= 2
    ));

    // Part C: Active replica lagging by 1 seqno auto-rolls forward; lagging by
    // >= 2 seqnos is refused with `LineageDiverged`, then cleanly recovered via
    // `inspect_replicas_for_recovery` + `open_replicas_for_recovery` (`--accept-replica`).
    let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
    let p0_layout = find_member_gpt_layout(&p0).unwrap().unwrap();
    // Advance ONLY `d0` + `host` from seqno 2 -> 3 (leaving `p0` at seqno 2).
    let mut m_d0_host = smol::block_on(ConfigMirror::read_agree(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
                    .unwrap(),
                ReplicaId::Disk(m_d0),
            ),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        Some(&array_guid),
    ))
    .unwrap();
    smol::block_on(m_d0_host.update(|m| {
        m.region_size = 131_072;
    }))
    .unwrap();
    assert_eq!(m_d0_host.seqno(), 3);
    // Advance `d0` + `host` once more to seqno 4 (now `p0` lags by 2: seq 2 vs seq 4!).
    smol::block_on(m_d0_host.update(|m| {
        m.region_size = 262_144;
    }))
    .unwrap();
    assert_eq!(m_d0_host.seqno(), 4);
    drop(m_d0_host);

    opts.scan = active_two.scan.clone();
    let lag_err = open_offline_pool(&opts)
        .err()
        .expect("active replica lagging by >= 2 seqnos must be refused");
    assert!(matches!(
        lag_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::CorruptConfig {
            source: ConfigStoreError::LineageDiverged {
                older_seq: 2,
                newer_seq: 4,
                replicas,
            },
            ..
        }) if replicas.len() == 3
    ));

    // Recover by accepting `data-0`: bypasses read_agree, commits seqno 5 across d0, p0, host.
    let snap = inspect_replicas_for_recovery(&opts, "data-0").unwrap();
    assert_eq!(snap.max_observed_seqno, 4);
    assert_eq!(snap.accepted_doc.seqno, 4);
    let opened_rec = open_replicas_for_recovery(&opts, "data-0", |_| Ok(())).unwrap();
    let (new_seq, synced, final_meta) = opened_rec.commit().unwrap();
    assert_eq!(new_seq, 5);
    assert_eq!(synced, 3);
    assert_eq!(final_meta.region_size, 262_144);

    // Pool now assembles cleanly at seqno 5 with all 3 replicas synchronized!
    let _ = p0_layout;
    let clean = open_offline_pool(&opts).unwrap();
    assert_eq!(clean.seqno, 5);
    assert_eq!(clean.meta.region_size, 262_144);
    assert_eq!(clean.mirror.disk_count(), 2);
}

#[test]
fn backing_store_catches_device_key_mismatch_and_gpt_layout_shift() {
    use crate::disk::member_format::{commit_gpt_member, plan_gpt_member};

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
        let plan = plan_gpt_member(
            &d0,
            b.as_backing_ref(),
            MemberRole::Data,
            true,
            false,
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
}

#[test]
fn phase1_backing_store_and_resolve_edge_branches() {
    use super::backing_store::{BackingStore, SliceCoord, slice_uring};
    use super::phase1::{check_phase_drift, phase1_lockless_consensus};
    use crate::disk::device::{AccessMode, open_exclusive_backing};
    use crate::disk::member_format::{commit_gpt_member, plan_gpt_member};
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
        let plan =
            plan_gpt_member(path, b.as_backing_ref(), role, true, false, "edgepool").unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = fmt_one(&d0, MemberRole::Data);
    let fmt_p0 = fmt_one(&p0, MemberRole::Parity);
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let array_guid = PoolGuid::from_bytes([0xE5; 16]).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("edgepool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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
    let err = phase1_lockless_consensus(array_guid.as_guid(), &[], None, false).unwrap_err();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::NoConfigReplicas { .. })
    ));

    // 3. phase1_lockless_consensus: disk replica with part_uuid == None errors
    //    when !allow_missing_disks and skips cleanly when allow_missing_disks.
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
        decoded: Some(decoded),
    };
    let err = phase1_lockless_consensus(
        array_guid.as_guid(),
        std::slice::from_ref(&bad_slice),
        Some(&cfg_path),
        false,
    )
    .unwrap_err();
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { .. })
    ));
    let (ok_meta, ok_seq) =
        phase1_lockless_consensus(array_guid.as_guid(), &[bad_slice], Some(&cfg_path), true)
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

    // 6. assemble_for_daemon degraded matrix: missing data/parity require allow_missing_disks,
    //    and missing BOTH reports ALL missing members together.
    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let mut opts = OpenPoolOptions::for_pool("edgepool");
    opts.host_config_dir = Some(host_dir.clone());
    opts.allow_missing_disks = false;

    let only_d0 = AttachedSet::from_paths(std::slice::from_ref(&d0));
    opts.scan = only_d0.scan.clone();
    let Err(err) = assemble_for_daemon(&opts, &reactor) else {
        panic!("expected missing parity error");
    };
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::MissingMembers { missing, overridable: true, .. })
            if missing.len() == 1 && missing[0].role == MemberRole::Parity
    ));

    let only_p0 = AttachedSet::from_paths(std::slice::from_ref(&p0));
    opts.scan = only_p0.scan.clone();
    let Err(err) = assemble_for_daemon(&opts, &reactor) else {
        panic!("expected missing data error");
    };
    assert!(matches!(
        err.downcast_ref::<AssembleError>(),
        Some(AssembleError::MissingMembers { missing, overridable: true, .. })
            if missing.len() == 1 && missing[0].role == MemberRole::Data
    ));

    // Missing BOTH data-0 and parity-0 reports BOTH members in one structured error.
    opts.scan = ScanConfig::empty();
    let Err(err) = assemble_for_daemon(&opts, &reactor) else {
        panic!("expected multi-disk missing error");
    };
    match err.downcast_ref::<AssembleError>() {
        Some(AssembleError::MissingMembers {
            pool,
            missing,
            overridable: true,
            ..
        }) => {
            assert_eq!(pool, "edgepool");
            let labels: Vec<&str> = missing.iter().map(|m| m.label.as_str()).collect();
            assert_eq!(labels, vec!["data-0", "parity-0"]);
        }
        other => panic!("expected MissingMembers with both disks, got {other:?}"),
    }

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
            config_placement: ConfigPlacement::OnDisk,
            array_guid: p2_guid,
            array_name: PoolName::new("p2only").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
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

        let p2_attached = AttachedSet::from_paths(&[d0_p2_only.clone(), p0_p2_only.clone()]);
        let mut off_opts = OpenPoolOptions::for_pool("p2only");
        off_opts.host_config_dir = Some(host_dir.clone());
        off_opts.scan = p2_attached.scan.clone();
        off_opts.read_only = true;
        off_opts.allow_missing_payloads = true;
        let offline = open_offline_pool(&off_opts)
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
        let without_flag = open_offline_pool(&off_opts).unwrap();
        assert!(without_flag.disks.is_empty());
    }
    reactor.cancel_and_drain();
}

#[test]
fn inspect_pool_readonly_handles_p2_only_and_rejects_cross_disk_intent() {
    use crate::disk::device::open_exclusive_backing;
    use crate::disk::gpt::{
        FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, GptPartition,
        generate_gpt_uuid, read_gpt, write_gpt_layout,
    };
    use crate::disk::member_format::{commit_gpt_member, plan_gpt_member};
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
        let plan = plan_gpt_member(path, b.as_backing_ref(), role, true, false, "p2only").unwrap();
        commit_gpt_member(path, &b, &plan).unwrap()
    };
    let fmt_d0 = fmt_one(&d0, MemberRole::Data);
    let fmt_p0 = fmt_one(&p0, MemberRole::Parity);
    let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
    let array_guid = PoolGuid::from_bytes([0xE9; 16]).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("p2only").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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

    let p2_set = AttachedSet::from_paths(&[d0_p2_only.clone(), p0.clone()]);
    let mut opts = OpenPoolOptions::for_pool("p2only");
    opts.host_config_dir = Some(host_dir.clone());
    opts.scan = p2_set.scan.clone();
    opts.allow_missing_payloads = false;
    let without_p2 = super::inspect_pool_readonly(&opts).unwrap();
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
    let with_p2 = super::inspect_pool_readonly(&opts).unwrap();
    assert_eq!(
        std::fs::canonicalize(
            with_p2
                .present_members
                .get(&fmt_d0.part_uuid.as_guid())
                .unwrap()
        )
        .unwrap(),
        std::fs::canonicalize(&d0_p2_only).unwrap()
    );
    assert!(
        with_p2
            .present_members
            .contains_key(&fmt_p0.part_uuid.as_guid())
    );

    // Cross-disk FERRAID_INTENT_TYPE_GUID partition with matching UUID on a DIFFERENT
    // disk MUST be rejected during assembly with InvalidMemberBacking.
    let other_disk = dir.path().join("other_intent.img");
    std::fs::File::create(&other_disk)
        .unwrap()
        .set_len(16 << 20)
        .unwrap();
    let cross_raw_uuid = generate_gpt_uuid().unwrap();
    let cross_tbl = {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&other_disk)
            .unwrap();
        write_gpt_layout(
            &f,
            16 << 20,
            512,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 1,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: cross_raw_uuid,
                first_lba: (1 << 20) / 512,
                last_lba: (9 << 20) / 512 - 1,
                attributes: 0,
                name: "cross-disk-intent".into(),
            }],
        )
        .unwrap()
    };
    let cross_intent_uuid = cross_tbl.partitions[0].intent_part_uuid().unwrap();
    {
        let full_set = AttachedSet::from_paths(&[d0.clone(), p0.clone()]);
        let mut full_opts = OpenPoolOptions::for_pool("p2only");
        full_opts.host_config_dir = Some(host_dir.clone());
        full_opts.scan = full_set.scan;
        let mut off = open_offline_pool(&full_opts).unwrap();
        smol::block_on(off.mirror.update(|m| {
            let p = m
                .members
                .iter_mut()
                .find(|mm| mm.role() == MemberRole::Parity)
                .unwrap();
            *p = MemberMeta::new_parity(
                p.part_uuid,
                ParityKind::P,
                p.state,
                p.usable_bytes,
                p.parity_epoch(),
                p.meta_part_uuid,
                Some(cross_intent_uuid),
            );
        }))
        .unwrap();
    }
    let cross_set = AttachedSet::from_paths(&[d0, p0, other_disk]);
    let mut cross_opts = OpenPoolOptions::for_pool("p2only");
    cross_opts.host_config_dir = Some(host_dir);
    cross_opts.scan = cross_set.scan;
    let cross_err = open_offline_pool(&cross_opts)
        .err()
        .expect("cross-disk intent partition must be rejected");
    assert!(matches!(
        cross_err.downcast_ref::<AssembleError>(),
        Some(AssembleError::InvalidMemberBacking { detail })
            if detail.contains("same physical disk")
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
    let mut buf = vec![0u8; ferraid_core::format::config_page::CONFIG_MIN_BYTES as usize];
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
    use ferraid_core::format::config_page::{CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES};
    use ferraid_core::format::sealed::PAGE_SIZE;

    match fault {
        ReplicaFault::Healthy => {}
        ReplicaFault::LagTo(seq) => {
            write_8k_at(path, off, &snapshots[&seq]);
        }
        ReplicaFault::CorruptInactiveSlot | ReplicaFault::CorruptActiveSlot => {
            let fdev = FileDev::open(path, false)
                .unwrap()
                .slice(off, CONFIG_MIN_BYTES)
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
            let start = usize::from(target_slot) * (CONFIG_SLOT_BYTES as usize);
            for b in &mut raw[start..start + PAGE_SIZE] {
                *b ^= 0xA5;
            }
            write_8k_at(path, off, &raw);
        }
        ReplicaFault::CorruptBothSlots => {
            let mut raw = vec![0u8; CONFIG_MIN_BYTES as usize];
            raw[..PAGE_SIZE].fill(0xDE);
            let sb = CONFIG_SLOT_BYTES as usize;
            raw[sb..sb + PAGE_SIZE].fill(0xDE);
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
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    let fdev = FileDev::open(path, false)
        .ok()?
        .slice(off, CONFIG_MIN_BYTES)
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
    MissingMembersRefusal,
    HostBeatsP2,
    P2BeatsHost,
    ActiveLagRefused,
    ReadOnlyWithStaleSpares,
    RebuildResumeAndGrownBind,
}

#[test]
fn sim_assemble_for_daemon_and_resume_candidates() {
    use super::resume::collect_resume_candidates;
    use crate::disk::checkpoints::{checkpoints_path, read_checkpoints, write_checkpoints};
    use crate::disk::device::{ReadWrite, open_exclusive_backing};
    use crate::disk::probe::probe_disks;
    use crate::disk::select::PoolSelectError;
    use ferraid_core::checkpoints::{
        ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind, compute_resume_plan,
    };
    use ferraid_core::config_store::ConfigStoreError;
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
    let mut placement_hits = [0usize; 2]; // OnDisk, Host
    let mut host_dir_present_hits = [0usize; 2]; // 0, 1
    let mut spare_count_hits = [0usize; 3]; // 0, 1, 2
    let mut ok_assemblies = 0usize;
    let mut fail_foreign = 0usize;
    let mut fail_not_found = 0usize;
    let mut fail_shrunk = 0usize;
    let mut fail_cloned = 0usize;
    let mut fail_degraded_flag = 0usize;
    let mut fail_lineage_lag = 0usize;
    let mut grown_binds_verified = 0usize;
    let mut lagging_epoch_wins_verified = 0usize;
    let mut host_beat_p2 = 0usize;
    let mut p2_beat_host = 0usize;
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
            4 => Some(AssembleScenarioHint::MissingMembersRefusal),
            5 => Some(AssembleScenarioHint::HostBeatsP2),
            6 => Some(AssembleScenarioHint::P2BeatsHost),
            7 => Some(AssembleScenarioHint::ActiveLagRefused),
            8 => Some(AssembleScenarioHint::ReadOnlyWithStaleSpares),
            9 => Some(AssembleScenarioHint::RebuildResumeAndGrownBind),
            _ => None,
        };
        let (d, p, placement_idx, has_host_cfg, n_spares) = match hint {
            Some(h) => {
                let d = (iter % 6) + 1;
                let p = (iter % 3) + 1;
                let (pl, nh, ns) = match h {
                    AssembleScenarioHint::HostNoDirNotFound => (1, 0, 0),
                    AssembleScenarioHint::ForeignRefused => (0, 0, 0),
                    AssembleScenarioHint::ShrunkMember => (0, 1, 0),
                    AssembleScenarioHint::ClonedActiveMember => (0, 1, 1),
                    AssembleScenarioHint::MissingMembersRefusal => (1, 1, 0),
                    AssembleScenarioHint::HostBeatsP2 => (0, 1, 0),
                    AssembleScenarioHint::P2BeatsHost => (0, 1, 0),
                    AssembleScenarioHint::ActiveLagRefused => (0, 1, 0),
                    AssembleScenarioHint::ReadOnlyWithStaleSpares => (0, 1, 2),
                    AssembleScenarioHint::RebuildResumeAndGrownBind => (0, 1, 1),
                };
                (d, p, pl, nh, ns)
            }
            None => (
                rng.random_range(1..=6usize),
                rng.random_range(1..=3usize),
                rng.random_range(0..2usize),
                rng.random_range(0..=1usize),
                rng.random_range(0..=2usize),
            ),
        };
        let placement = match placement_idx {
            0 => ConfigPlacement::OnDisk,
            _ => ConfigPlacement::Host,
        };

        d_hits[d - 1] += 1;
        p_hits[p - 1] += 1;
        placement_hits[placement_idx] += 1;
        host_dir_present_hits[has_host_cfg] += 1;
        spare_count_hits[n_spares] += 1;

        let pool_guid_raw = rand_nonzero_guid(&mut rng);
        let pool_guid = PoolGuid::try_from(pool_guid_raw).unwrap();
        let pool_name = format!("fuzzp{iter}");
        let has_disk_cfg = placement.has_disk_config();

        let mut members_fx: Vec<MemberFixture> = Vec::with_capacity(d + p);
        let mut init_members: Vec<MemberMeta> = Vec::with_capacity(d + p);

        for i in 0..d {
            let label = format!("data-{i}");
            let pu = rand_nonzero_guid(&mut rng);
            let mu = has_disk_cfg.then(|| rand_nonzero_guid(&mut rng));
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
            let mu = has_disk_cfg.then(|| rand_nonzero_guid(&mut rng));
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

        // Edge case: ConfigPlacement::Host without a host config.img has ZERO config
        // replicas anywhere -> assemble_for_daemon must fail closed with NotFound.
        if placement == ConfigPlacement::Host && has_host_cfg == 0 {
            let empty_host = tmp.path().join("host-empty");
            std::fs::create_dir_all(&empty_host).unwrap();
            let dev_paths: Vec<PathBuf> = members_fx.iter().map(|m| m.path.clone()).collect();
            let attached = AttachedSet::from_paths(&dev_paths);
            let mut opts = OpenPoolOptions::for_pool(pool_guid.to_hex());
            opts.host_config_dir = Some(empty_host);
            opts.allow_foreign = true;
            opts.allow_missing_disks = true;
            opts.scan = attached.scan.clone();
            let err = assemble_for_daemon(&opts, &reactor)
                .err()
                .expect("Host placement without host config.img must fail closed");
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

        // Set up the single host config dir (NEVER pass None so we never touch /var/lib/ferraid/pools).
        let mut host_dir: PathBuf;
        let mut host_cfg_path: Option<PathBuf> = None;
        let mut host_dir_inaccessible = false;
        if has_host_cfg == 0 {
            if rng.random_bool(0.30) {
                let blocker = tmp.path().join("host-blocker");
                std::fs::write(&blocker, b"not-a-dir").unwrap();
                host_dir = blocker;
                host_dir_inaccessible = true;
            } else {
                let empty_host = tmp.path().join("host-empty");
                std::fs::create_dir_all(&empty_host).unwrap();
                host_dir = empty_host;
            }
        } else {
            let dir = tmp.path().join("host-0");
            let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
            create_or_ensure_config_img(&cfg).unwrap();
            host_dir = dir;
            host_cfg_path = Some(cfg);
        }

        let init_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: pool_guid,
            array_name: PoolName::new(&pool_name).unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: init_members,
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
        if let Some(ref cfg) = host_cfg_path {
            mirror_inputs.push((FileDev::open(cfg, true).unwrap(), ReplicaId::Host(0)));
        }

        let mut mirror = smol::block_on(ConfigMirror::format(mirror_inputs, init_meta)).unwrap();

        // Record authentic 8 KiB snapshots & ArrayMeta at each seqno (1..=latest_seqno).
        let mut meta_by_seq: BTreeMap<u64, ArrayMeta> = BTreeMap::new();
        let mut snap_by_seq: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let capture_snapshot = |members_fx: &[MemberFixture],
                                host_cfg_path: Option<&Path>,
                                skip_idx: Option<usize>| {
            if let Some(cfg) = host_cfg_path {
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
            capture_snapshot(&members_fx, host_cfg_path.as_deref(), None),
        );

        // Advance 1..=2 seqnos so we exercise both 1-behind auto roll-forward and >=2-behind refusal.
        let n_updates = match hint {
            Some(AssembleScenarioHint::ActiveLagRefused) => 2,
            Some(AssembleScenarioHint::HostBeatsP2 | AssembleScenarioHint::P2BeatsHost) => 1,
            _ => rng.random_range(1..=2usize),
        };
        let mark_failed_idx: Option<usize> = match hint {
            Some(AssembleScenarioHint::RebuildResumeAndGrownBind) => Some(0),
            Some(_) => None,
            None if rng.random_bool(0.45) => {
                let candidate_idx = rng.random_range(0..members_fx.len());
                let total_replicas = members_fx.iter().filter(|m| m.meta_uuid.is_some()).count()
                    + usize::from(host_cfg_path.is_some());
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
                    host_cfg_path.as_deref(),
                    is_last.then_some(mark_failed_idx).flatten(),
                ),
            );
        }
        let latest_seqno = mirror.seqno();
        drop(mirror);

        // ---- Decide scenario faults ----
        let (read_only, allow_missing_disks, allow_foreign) = match hint {
            Some(AssembleScenarioHint::ForeignRefused) => (false, true, false),
            Some(AssembleScenarioHint::MissingMembersRefusal) => (false, false, true),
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
            Some(AssembleScenarioHint::MissingMembersRefusal) => {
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

        // ---- Inject lagging epochs / corrupt slots across host + P2 replicas ----
        let mut any_corrupt_slot_injected = false;
        let mut host_cfg_removed = false;
        let force_p2_lag = hint.is_none()
            && placement.has_disk_config()
            && has_host_cfg == 1
            && rng.random_bool(0.20);

        // Apply faults to present Ok members' P2 slices.
        let mut p2_seen = 0usize;
        for (i, m) in members_fx.iter().enumerate() {
            if m.omitted || mark_failed_idx == Some(i) {
                continue;
            }
            let Some((off, _)) = m.p2_coord else {
                continue;
            };
            let fault = match hint {
                Some(AssembleScenarioHint::HostBeatsP2) => {
                    if p2_seen == 0 {
                        any_corrupt_slot_injected = true;
                        ReplicaFault::CorruptActiveSlot
                    } else {
                        ReplicaFault::LagTo(latest_seqno - 1)
                    }
                }
                Some(AssembleScenarioHint::ActiveLagRefused) => {
                    if p2_seen == 0 {
                        ReplicaFault::LagTo(1) // 2 behind latest_seqno (3)
                    } else {
                        ReplicaFault::Healthy
                    }
                }
                Some(_) => ReplicaFault::Healthy,
                None if force_p2_lag => {
                    let roll = if rng.random_bool(0.5) {
                        5
                    } else {
                        rng.random_range(8..10u8)
                    };
                    pick_replica_fault(&mut rng, roll, latest_seqno, &mut any_corrupt_slot_injected)
                }
                None => {
                    let roll = rng.random_range(0..10u8);
                    pick_replica_fault(&mut rng, roll, latest_seqno, &mut any_corrupt_slot_injected)
                }
            };
            p2_seen += 1;
            apply_replica_fault(&m.path, off, &snap_by_seq, fault, pool_guid);
        }

        // Apply fault to the single host config replica if present.
        if let Some(ref cfg) = host_cfg_path {
            let roll = match hint {
                Some(AssembleScenarioHint::P2BeatsHost) => 5,
                Some(_) => 0,
                None if force_p2_lag => 0,
                None => rng.random_range(0..13u8),
            };
            match roll {
                0..=9 => {
                    let fault = if hint == Some(AssembleScenarioHint::P2BeatsHost) {
                        ReplicaFault::LagTo(latest_seqno - 1)
                    } else {
                        pick_replica_fault(
                            &mut rng,
                            roll,
                            latest_seqno,
                            &mut any_corrupt_slot_injected,
                        )
                    };
                    apply_replica_fault(cfg, 0, &snap_by_seq, fault, pool_guid);
                }
                10 => {
                    std::fs::remove_file(cfg).unwrap();
                    host_cfg_removed = true;
                }
                _ => {
                    let blocker = tmp.path().join("host-blocker-0");
                    std::fs::write(&blocker, b"not-a-dir").unwrap();
                    host_dir = blocker;
                    host_dir_inaccessible = true;
                    host_cfg_removed = true;
                }
            }
        }

        // Compute surviving (seqno, epoch) across active P2s and host separately.
        let mut p2_versions: Vec<(u64, u64)> = Vec::new();
        let mut host_version: Option<(u64, u64)> = None;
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
        if let Some(ref cfg) = host_cfg_path
            && !host_cfg_removed
        {
            host_version = effective_replica_version(cfg, 0, pool_guid);
        }
        let mut active_versions: Vec<(u64, u64)> = p2_versions.clone();
        if let Some(hv) = host_version {
            active_versions.push(hv);
        }

        // ---- Build 0..=2 spares ----
        let mut spare_paths: Vec<PathBuf> = Vec::new();
        let mut expected_resume: Vec<ResumeCandidate> = Vec::new();
        let mut held_stale_locks = Vec::new();
        let mut unlocked_stale_paths: Vec<PathBuf> = Vec::new();
        let mut injected_clone = false;
        let mut cloned_p2_ver: Option<(u64, u64)> = None;
        let mut written_checkpoint: Option<(TaskCheckpoint, PathBuf)> = None;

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
                    let p2_snap = snap_by_seq[&latest_seqno].as_slice();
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

            if written_checkpoint.is_none()
                && let Some(fi) = mark_failed_idx
                && active_max_seqno == Some(latest_seqno)
            {
                let old_m = &meta_by_seq[&latest_seqno].members[fi];
                let entry = TaskCheckpoint {
                    task_kind: match old_m.role() {
                        MemberRole::Data => TaskKind::RebuildData,
                        MemberRole::Parity => TaskKind::ReplaceParity,
                    },
                    clean_pause: rng.random_bool(0.5),
                    phase: 0,
                    old_part_uuid: old_m.part_uuid,
                    new_part_uuid: PayloadPartUuid::try_from(spare_payload_uuids[0]).unwrap(),
                    new_meta_part_uuid: spare_meta_uuid.map(|u| MetaPartUuid::try_from(u).unwrap()),
                    new_intent_part_uuid: None,
                    cursor_bytes: rng.random_range(1..=128u64) * 4096,
                    parity_epoch: old_m.parity_epoch(),
                };
                written_checkpoint = Some((entry, canon_spare));
            }

            spare_paths.push(spare_path);
        }

        let intent_dir = tmp.path().join("intent");
        if let Some((ref entry, _)) = written_checkpoint {
            let cpath = checkpoints_path(&intent_dir, &pool_guid.to_hex());
            let doc = TaskCheckpoints::single(pool_guid, entry.clone());
            write_checkpoints(&cpath, &doc).unwrap();
        }

        let mut devices: Vec<PathBuf> = members_fx
            .iter()
            .filter(|m| !m.omitted)
            .map(|m| m.path.clone())
            .collect();
        devices.extend(spare_paths.iter().cloned());
        shuffle_vec(&mut rng, &mut devices);

        // ---- Compute exact expected oracle outcome ----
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
        let has_any_valid_config = !all_valid_versions.is_empty();

        let host_preexisting = host_config_path(&host_dir.join(pool_guid.to_hex())).is_file();
        let expected_locality = if host_version.is_some() {
            PoolLocality::Local
        } else if host_preexisting {
            PoolLocality::LocalCorrupt
        } else {
            PoolLocality::Foreign
        };

        let winning_ver = all_valid_versions.iter().copied().max();

        let attached = AttachedSet::from_paths(&devices);
        let mut opts = OpenPoolOptions::for_pool(pool_guid.to_hex());
        opts.host_config_dir = Some(host_dir.clone());
        opts.intent_log_dir = Some(intent_dir.clone());
        opts.allow_missing_disks = allow_missing_disks;
        opts.allow_foreign = allow_foreign;
        opts.read_only = read_only;
        opts.scan = attached.scan.clone();

        let res = assemble_for_daemon(&opts, &reactor);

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

        // Single parent_hash rule: any active Ok disk replica or host replica lagging
        // by >= 2 seqnos behind `win_seq` must be refused with LineageDiverged!
        let mut active_lag_ge_2 = false;
        for (i, m) in win_meta.members.iter().enumerate() {
            if m.state == MemberState::Ok
                && !members_fx[i].omitted
                && let Some((off, _)) = members_fx[i].p2_coord
                && let Some((seq, _)) =
                    effective_replica_version(&members_fx[i].path, off, pool_guid)
                && seq + 2 <= win_seq
            {
                active_lag_ge_2 = true;
            }
        }
        if let Some((seq, _)) = host_version
            && seq + 2 <= win_seq
        {
            active_lag_ge_2 = true;
        }
        if let Some((seq, _)) = cloned_p2_ver
            && seq + 2 <= win_seq
        {
            active_lag_ge_2 = true;
        }
        if active_lag_ge_2 {
            let err = res
                .err()
                .expect("active replica lagging >= 2 seqnos must fail closed");
            assert!(
                matches!(
                    err.downcast_ref::<AssembleError>(),
                    Some(AssembleError::CorruptConfig {
                        source: ConfigStoreError::LineageDiverged { .. },
                        ..
                    })
                ),
                "seed {seed:#x} iter {iter}: expected LineageDiverged, got {err:#}"
            );
            fail_lineage_lag += 1;
            continue;
        }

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

        let expected_missing_guids: Vec<Guid> = if !allow_missing_disks {
            let mut missing = Vec::new();
            for role in [MemberRole::Data, MemberRole::Parity] {
                for (i, m) in win_meta.members.iter().enumerate() {
                    if m.role() == role && m.state == MemberState::Ok && members_fx[i].omitted {
                        missing.push(m.part_uuid.as_guid());
                    }
                }
            }
            missing
        } else {
            Vec::new()
        };

        if !expected_missing_guids.is_empty() {
            let err = res
                .err()
                .expect("missing Ok member(s) without flag must fail closed");
            match err.downcast_ref::<AssembleError>() {
                Some(AssembleError::MissingMembers {
                    missing,
                    overridable: true,
                    ..
                }) => {
                    let got_guids: Vec<Guid> = missing.iter().map(|m| m.guid).collect();
                    assert_eq!(
                        got_guids, expected_missing_guids,
                        "seed {seed:#x} iter {iter}: missing member set mismatch"
                    );
                }
                _ => panic!(
                    "seed {seed:#x} iter {iter}: expected MissingMembers({expected_missing_guids:?}), got {err:#}"
                ),
            }
            fail_degraded_flag += 1;
            continue;
        }

        let asm = res.unwrap_or_else(|e| {
            panic!(
                "seed {seed:#x} iter {iter} (D={d} P={p} placement={placement:?} \
                 has_host={has_host_cfg} ro={read_only} deg={allow_missing_disks} \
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
        if placement.has_disk_config()
            && host_version == Some(win_ver)
            && p2_max_ver.is_none_or(|v| v < win_ver)
        {
            host_beat_p2 += 1;
        }
        if has_host_cfg == 1
            && p2_max_ver == Some(win_ver)
            && host_version.is_none_or(|v| v < win_ver)
        {
            p2_beat_host += 1;
        }

        // 1. Exact winning seqno, ArrayMeta, and locality.
        assert_eq!(asm.seqno, win_seq);
        assert_eq!(asm.meta, *win_meta);
        assert_eq!(asm.locality, expected_locality);

        // 2. Zero misbinds, zero duplicate PayloadPartUuid, zero duplicate backing paths.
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
                assert_eq!(md.absent_ok, exp_m.state.is_active());
            } else {
                assert!(md.dev.is_some());
                assert!(!md.absent_ok);
                assert_eq!(md.payload_len, exp_m.usable_bytes);
                let canon_fx = std::fs::canonicalize(&fx.path).unwrap();
                let canon_md = std::fs::canonicalize(&md.path).unwrap();
                assert_eq!(canon_md, canon_fx);
                assert!(seen_paths.insert(canon_md.clone()));
                active_canon_paths.insert(canon_fx);
                assert_eq!(md.meta_dev.is_some(), fx.meta_uuid.is_some());
                if fx.grown {
                    grown_binds_verified += 1;
                }
            }
        }

        // 3. Active ConfigMirror replicas: only present Ok config-bearing members + accessible host.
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
        let mut got_host = false;
        for (_, id, tag) in asm.mirror.replicas_with_tags() {
            match (id, tag) {
                (ReplicaId::Disk(_), MirrorReplicaTag::Disk(pu)) => {
                    assert!(
                        got_disk_mirror_pus.insert(*pu),
                        "duplicate disk replica in mirror"
                    );
                }
                (ReplicaId::Host(0), MirrorReplicaTag::Host(hp)) => {
                    assert!(!host_dir_inaccessible);
                    assert_eq!(asm.host_path.as_ref(), Some(hp));
                    got_host = true;
                }
                other => panic!("unexpected replica tag pair: {other:?}"),
            }
        }
        assert_eq!(got_disk_mirror_pus, expected_disk_mirror_pus);
        let expected_host = !host_dir_inaccessible && (!read_only || host_preexisting);
        assert_eq!(got_host, expected_host);
        if read_only && !host_preexisting && !host_dir_inaccessible {
            let cfg = host_config_path(&host_dir.join(pool_guid.to_hex()));
            assert!(
                !cfg.exists(),
                "seed {seed:#x} iter {iter}: read-only assembly created missing host config.img"
            );
        }

        // 4. Stale spares stay unlocked.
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

        // 5. `collect_resume_candidates` invariants.
        let expected_resume_set: BTreeSet<(PathBuf, Option<Guid>, Option<Guid>)> = expected_resume
            .iter()
            .map(|c| (c.spare_path.clone(), c.part_uuid, c.meta_part_uuid))
            .collect();

        let check_resume_cands = |cands: &[ResumeCandidate]| {
            let mut seen_cands: BTreeSet<(PathBuf, Option<Guid>, Option<Guid>)> = BTreeSet::new();
            for c in cands {
                let canon = std::fs::canonicalize(&c.spare_path).unwrap();
                assert!(!active_canon_paths.contains(&canon));
                assert!(seen_cands.insert((canon, c.part_uuid, c.meta_part_uuid)));
            }
            assert_eq!(seen_cands, expected_resume_set);
        };

        if read_only {
            assert!(asm.resume_candidates.is_empty());
            let probed = probe_disks(&attached.scan).unwrap();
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
            if let Some((ref expected_entry, ref expected_spare_path)) = written_checkpoint {
                let cpath = checkpoints_path(&asm.intent_log_dir, &pool_guid.to_hex());
                let doc = read_checkpoints(&cpath)
                    .unwrap()
                    .expect("checkpoints.state present");
                assert_eq!(doc.array_guid, pool_guid);
                assert_eq!(doc.entries.len(), 1);
                let loaded = &doc.entries[0];
                assert_eq!(loaded, expected_entry);
                let matched = asm
                    .resume_candidates
                    .iter()
                    .find(|c| c.part_uuid == Some(loaded.new_part_uuid.as_guid()))
                    .expect("checkpoints.state spare must be present in resume_candidates");
                assert_eq!(
                    std::fs::canonicalize(&matched.spare_path).unwrap(),
                    *expected_spare_path
                );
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
                let dirty_probe = [0u64];
                let decision = compute_resume_plan(
                    loaded,
                    old_m.role(),
                    old_m.state,
                    old_m.parity_epoch(),
                    Some(&dirty_probe),
                    asm.meta.region_size,
                );
                let expected_decision = if !loaded.clean_pause {
                    ResumeDecision::RecomputeRegionsThenResume {
                        regions: vec![0],
                        cursor_bytes: loaded.cursor_bytes,
                    }
                } else {
                    ResumeDecision::ResumeAt(loaded.cursor_bytes)
                };
                assert_eq!(decision, expected_decision);
                rebuild_state_resumes_verified += 1;
            }
        }

        drop(asm);
        drop(held_stale_locks);
    }

    reactor.cancel_and_drain();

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
            host_dir_present_hits.iter().all(|&c| c > 0),
            "missed host_dir presence 0..=1: {host_dir_present_hits:?}"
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
                && fail_lineage_lag > 0
        );
        assert!(grown_binds_verified > 0);
        assert!(lagging_epoch_wins_verified > 0 && corrupt_slot_recoveries > 0);
        assert!(
            host_beat_p2 > 0 && p2_beat_host > 0,
            "directional epoch winners missed: host_beat_p2={host_beat_p2} p2_beat_host={p2_beat_host}"
        );
        assert!(stale_spares_excluded > 0 && stale_locked_ignored > 0);
        assert!(resume_candidates_verified > 0 && rebuild_state_resumes_verified > 0);
        assert!(ro_assemblies_verified > 0);
    }

    eprintln!(
        "[assemble_fuzz] seed={seed:#x} iters={iters} D={d_hits:?} P={p_hits:?} \
         placement={placement_hits:?} host_present={host_dir_present_hits:?} spares={spare_count_hits:?} \
         ok={ok_assemblies} ro={ro_assemblies_verified} foreign={fail_foreign} \
         not_found={fail_not_found} shrunk={fail_shrunk} cloned={fail_cloned} \
         degraded_err={fail_degraded_flag} lag_refused={fail_lineage_lag} grown={grown_binds_verified} \
         lag_wins={lagging_epoch_wins_verified} host>p2={host_beat_p2} p2>host={p2_beat_host} \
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
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new("corruptpool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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
        classify_pool_locality(pool_guid, Some(&corrupt_host)),
        PoolLocality::LocalCorrupt
    );

    let mut opts = OpenPoolOptions::for_pool("corruptpool");
    opts.host_config_dir = Some(corrupt_host.clone());
    opts.allow_foreign = false;
    opts.scan = ScanConfig::only_dir(tmp.path());

    let off_err = open_offline_pool(&opts)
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
    let daemon_err = assemble_for_daemon(&opts, &reactor)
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
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(pool_guid).unwrap(),
        array_name: PoolName::new("rollbackpool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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
                meta.region_size = 131_072;
            }))
            .unwrap();
        }));
    });

    let mut opts = OpenPoolOptions::for_pool("rollbackpool");
    opts.host_config_dir = Some(host_b.clone());
    opts.allow_foreign = true;
    opts.scan = ScanConfig::only_dir(tmp.path());
    let err = open_offline_pool(&opts)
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
    // `assemble_for_daemon` (missing parity without `--allow-missing-disks`) must also roll back
    // newly created `host_b/<guid>/config.img`, leaving locality `Foreign`.
    let reactor = Rc::new(UringReactor::new(16).unwrap());
    let only_d0 = AttachedSet::from_paths(std::slice::from_ref(&d0));
    let mut foreign_opts = OpenPoolOptions::for_pool("rollbackpool");
    foreign_opts.host_config_dir = Some(host_b.clone());
    foreign_opts.allow_foreign = true;
    foreign_opts.allow_missing_disks = false;
    foreign_opts.scan = only_d0.scan.clone();
    let deg_err = assemble_for_daemon(&foreign_opts, &reactor)
        .err()
        .expect("missing parity without allow_missing_disks must fail");
    assert!(
        matches!(
            deg_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers { missing, overridable: true, .. })
                if missing.len() == 1 && missing[0].role == MemberRole::Parity
        ),
        "expected MissingMembers(parity), got: {deg_err:#}"
    );
    assert!(
        !cfg_b.exists() && !cfg_b.parent().unwrap().exists(),
        "assemble_for_daemon failure must roll back newly created config.img"
    );
    assert_eq!(
        classify_pool_locality(pool_guid, Some(&host_b)),
        PoolLocality::Foreign
    );
    reactor.cancel_and_drain();
}

#[test]
fn assemble_allows_committed_failed_data_without_allow_missing_disks_and_rejects_absent_ok() {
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
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid,
        array_name: PoolName::new("faildata").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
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
    opts.host_config_dir = Some(host_dir);
    opts.allow_missing_disks = false;

    // 1. Committed `MemberState::Failed` data disk PRESENT assembles without `--allow-missing-disks`.
    {
        opts.scan = ScanConfig::only_dir(dir.path());
        let asm = assemble_for_daemon(&opts, &reactor).expect(
            "present committed-Failed data disk must assemble without --allow-missing-disks",
        );
        assert_eq!(asm.data.len(), 2);
        assert_eq!(asm.data[1].member.state, MemberState::Failed);
        assert!(asm.data[1].dev.is_some());
        assert!(!asm.data[1].absent_ok);
    }

    // 2. Committed `MemberState::Failed` data disk ABSENT also assembles without `--allow-missing-disks`.
    {
        let without_d1 = AttachedSet::from_paths(&[d0.clone(), p0.clone()]);
        opts.scan = without_d1.scan.clone();
        let asm = assemble_for_daemon(&opts, &reactor).expect(
            "absent committed-Failed data disk must assemble without --allow-missing-disks",
        );
        assert_eq!(asm.data.len(), 2);
        assert_eq!(asm.data[1].member.state, MemberState::Failed);
        assert!(asm.data[1].dev.is_none());
        assert!(!asm.data[1].absent_ok);
    }

    // 3. Newly absent `MemberState::Ok` data disk (`d0` omitted) STILL requires `--allow-missing-disks`.
    let without_d0 = AttachedSet::from_paths(&[d1, p0]);
    opts.scan = without_d0.scan.clone();
    let err = assemble_for_daemon(&opts, &reactor)
        .err()
        .expect("missing Ok data disk without --allow-missing-disks must fail");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers { missing, overridable: true, .. })
                if missing.len() == 1
                    && missing[0].role == MemberRole::Data
                    && missing[0].reason == "missing"
        ),
        "expected MissingMembers(data, missing), got: {err:#}"
    );
    reactor.cancel_and_drain();
}

#[test]
fn recovery_rejects_duplicate_meta_part_uuid_across_intact_and_foreign_cloned_disks() {
    use crate::disk::member_format::find_member_gpt_layout;

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let d0_clone = tmp.path().join("d0_clone.img");
    let host_dir = tmp.path().join("pools");

    let (_pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
        "dupmeta",
        std::slice::from_ref(&d0),
        &p0,
        Some(&host_dir),
        ConfigPlacement::OnDisk,
    );

    // Case 1: Byte-for-byte clone of d0 puts two slices with the same MetaPartUuid
    // into `selected.disk_config_slices`, triggering `collect_recovery_replicas`'s
    // upfront duplicate-UUID guard.
    std::fs::copy(&d0, &d0_clone).unwrap();
    let attached = AttachedSet::from_paths(&[d0.clone(), p0.clone(), d0_clone.clone()]);
    let mut opts = OpenPoolOptions::for_pool("dupmeta");
    opts.host_config_dir = Some(host_dir.clone());
    opts.scan = attached.scan.clone();

    for err in [
        inspect_replicas_for_recovery(&opts, "data-0").unwrap_err(),
        open_replicas_for_recovery(&opts, "data-0", |_| Ok(()))
            .err()
            .expect("open_replicas_for_recovery must reject intact cloned disk"),
    ] {
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::InvalidMemberBacking { detail })
                    if detail.contains("duplicate GPT Partition 2 metadata UUID")
            ),
            "expected InvalidMemberBacking duplicate MetaPartUuid, got: {err:#}"
        );
    }

    // Case 2: Re-stamp `d0_clone`'s Partition 2 with a DIFFERENT pool's valid config
    // while keeping the identical GPT Partition 2 `MetaPartUuid`. Now `select_pool`
    // excludes `d0_clone` from `selected.disk_config_slices`, so the duplicate is
    // caught inside `find_probed_slice_by_meta_uuid` when resolving active members.
    let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
    let foreign_guid = PoolGuid::from_bytes([0x9B; 16]).unwrap();
    let foreign_meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: foreign_guid,
        array_name: PoolName::new("otherpool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(guid(201)).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4 << 20,
                d0_layout.meta_part_uuid,
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(guid(202)).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                4 << 20,
                0,
                None,
                None,
            ),
        ],
    };
    let clone_p2 = FileDev::open(&d0_clone, true)
        .unwrap()
        .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
        .unwrap();
    smol::block_on(ConfigMirror::format(
        vec![(clone_p2, ReplicaId::Disk(d0_layout.meta_part_uuid.unwrap()))],
        foreign_meta,
    ))
    .unwrap();

    let err = inspect_replicas_for_recovery(&opts, "data-0")
        .expect_err("foreign-config clone sharing MetaPartUuid must fail");
    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::InvalidMemberBacking { detail })
                if detail.contains("duplicate GPT Partition 2 metadata UUID")
        ),
        "expected find_probed_slice_by_meta_uuid InvalidMemberBacking, got: {err:#}"
    );
}

#[test]
fn recovery_opens_failed_accepted_disk_strictly_readonly_without_mutating_it() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let d1 = tmp.path().join("d1.img");
    let p0 = tmp.path().join("p0.img");
    let host_dir = tmp.path().join("pools");

    let pool_guid = PoolGuid::from_bytes([0xD4; 16]).unwrap();
    let (d0_pu, d0_mu, d0_len, d0_p2) =
        write_member_gpt(&d0, MemberRole::Data, "data-0", "retirepool", true);
    let (d1_pu, d1_mu, d1_len, d1_p2) =
        write_member_gpt(&d1, MemberRole::Data, "data-1", "retirepool", true);
    let (p0_pu, p0_mu, p0_len, p0_p2) =
        write_member_gpt(&p0, MemberRole::Parity, "parity-0", "retirepool", true);

    let (_, d0_off, d0_p2_len) = d0_p2.unwrap();
    let (_, d1_off, d1_p2_len) = d1_p2.unwrap();
    let (_, p0_off, p0_p2_len) = p0_p2.unwrap();
    let m_d0 = MetaPartUuid::try_from(d0_mu).unwrap();
    let m_d1 = MetaPartUuid::try_from(d1_mu).unwrap();
    let m_p0 = MetaPartUuid::try_from(p0_mu).unwrap();

    // Format seqno 1 with d1 committed `MemberState::Failed` on all 4 replicas.
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid,
        array_name: PoolName::new("retirepool").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                align_down(d0_len, 4096),
                Some(m_d0),
            ),
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d1_pu).unwrap(),
                DataSlot::new(1).unwrap(),
                MemberState::Failed,
                align_down(d1_len, 4096),
                Some(m_d1),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                align_down(p0_len, 4096),
                0,
                Some(m_p0),
                None,
            ),
        ],
    };

    let cfg_path = host_config_path(&host_dir.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&cfg_path).unwrap();

    let mut active_mirror = smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(d0_off, d0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(m_d0),
            ),
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p0_off, p0_p2_len)
                    .unwrap(),
                ReplicaId::Disk(m_p0),
            ),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta.clone(),
    ))
    .unwrap();
    // Advance active replicas to seqno 3 so they diverge from d1.
    smol::block_on(active_mirror.update(|m| {
        m.region_size = 131_072;
    }))
    .unwrap();
    smol::block_on(active_mirror.update(|m| {
        m.region_size = 262_144;
    }))
    .unwrap();
    drop(active_mirror);

    // Format d1 independently at seqno 1 -> 2 with a distinctive region_size while
    // keeping `d1.state = Failed` so accepting d1 chooses an inactive/retired disk.
    let mut retired_meta = meta;
    retired_meta.region_size = 524_288;
    smol::block_on(ConfigMirror::format(
        vec![(
            FileDev::open(&d1, true)
                .unwrap()
                .slice(d1_off, d1_p2_len)
                .unwrap(),
            ReplicaId::Disk(m_d1),
        )],
        retired_meta,
    ))
    .unwrap();

    let d1_p2_before = read_8k_at(&d1, d1_off);

    // Make `d1.img` strictly read-only (0o444) so any RW open attempt fails EACCES!
    std::fs::set_permissions(&d1, std::fs::Permissions::from_mode(0o444)).unwrap();

    let mut opts = OpenPoolOptions::for_pool("retirepool");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(tmp.path());

    let opened = open_replicas_for_recovery(&opts, "data-1", |_| Ok(()))
        .expect("accepting Failed/non-active disk must open it strictly ReadOnly");
    let (new_seq, synced, final_meta) = opened.commit().unwrap();
    assert_eq!(new_seq, 4, "must advance past max_observed_seqno (3)");
    assert_eq!(
        synced, 3,
        "only active replicas (d0, p0, host) must be written, excluding Failed d1"
    );
    assert_eq!(final_meta.region_size, 524_288);

    // Restore permissions before checking bytes and tearing down tempdir.
    std::fs::set_permissions(&d1, std::fs::Permissions::from_mode(0o644)).unwrap();
    let d1_p2_after = read_8k_at(&d1, d1_off);
    assert_eq!(
        d1_p2_after, d1_p2_before,
        "retired/Failed accepted disk must remain byte-for-byte unmodified"
    );
}

#[test]
fn recovery_detects_toctou_pool_guid_disk_and_host_device_drift() {
    use crate::disk::member_format::find_member_gpt_layout;
    use std::os::unix::io::AsRawFd;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    // 1. Pool GUID drift while acquiring pool lock (`recovery.rs:541-548`).
    {
        let tmp = tempdir();
        let scan_dir = tmp.path().join("scan");
        let stage_b = tmp.path().join("stage_b");
        let host_dir = tmp.path().join("pools");
        let host_b = tmp.path().join("pools_b");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&stage_b).unwrap();

        let d0_a = scan_dir.join("d0.img");
        let p0_a = scan_dir.join("p0.img");
        let (guid_a, _, _) = format_gpt_pool_fixture(
            "swapguid",
            std::slice::from_ref(&d0_a),
            &p0_a,
            Some(&host_dir),
            ConfigPlacement::OnDisk,
        );

        // Build a second pool with the exact same name `"swapguid"` and a DIFFERENT GUID.
        let d0_b = stage_b.join("d0_b.img");
        let p0_b = stage_b.join("p0_b.img");
        let guid_b = guid(210);
        assert_ne!(guid_a, guid_b);
        let (d0b_pu, d0b_mu, d0b_len, d0b_p2) =
            write_member_gpt(&d0_b, MemberRole::Data, "data-0", "swapguid", true);
        let (p0b_pu, p0b_mu, p0b_len, p0b_p2) =
            write_member_gpt(&p0_b, MemberRole::Parity, "parity-0", "swapguid", true);
        let meta_b = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(guid_b).unwrap(),
            array_name: PoolName::new("swapguid").unwrap(),
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(d0b_pu).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    align_down(d0b_len, 4096),
                    MetaPartUuid::try_new(d0b_mu),
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(p0b_pu).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    align_down(p0b_len, 4096),
                    0,
                    MetaPartUuid::try_new(p0b_mu),
                    None,
                ),
            ],
        };
        let cfg_b_src = host_config_path(&host_b.join(guid_b.to_hex()));
        create_or_ensure_config_img(&cfg_b_src).unwrap();
        let (_, d0b_off, d0b_p2_len) = d0b_p2.unwrap();
        let (_, p0b_off, p0b_p2_len) = p0b_p2.unwrap();
        smol::block_on(ConfigMirror::format(
            vec![
                (
                    FileDev::open(&d0_b, true)
                        .unwrap()
                        .slice(d0b_off, d0b_p2_len)
                        .unwrap(),
                    ReplicaId::Disk(MetaPartUuid::try_from(d0b_mu).unwrap()),
                ),
                (
                    FileDev::open(&p0_b, true)
                        .unwrap()
                        .slice(p0b_off, p0b_p2_len)
                        .unwrap(),
                    ReplicaId::Disk(MetaPartUuid::try_from(p0b_mu).unwrap()),
                ),
                (FileDev::open(&cfg_b_src, true).unwrap(), ReplicaId::Host(0)),
            ],
            meta_b,
        ))
        .unwrap();

        let mut opts = OpenPoolOptions::for_pool("swapguid");
        opts.host_config_dir = Some(host_dir.clone());
        opts.scan = ScanConfig::only_dir(&scan_dir);

        let err = open_replicas_for_recovery(&opts, "data-0", |locked_guid| {
            assert_eq!(locked_guid, guid_a);
            // Swap scan_dir and host_dir to pool B while acquiring pool lock.
            std::fs::remove_file(&d0_a).unwrap();
            std::fs::remove_file(&p0_a).unwrap();
            std::fs::rename(&d0_b, scan_dir.join("d0_b.img")).unwrap();
            std::fs::rename(&p0_b, scan_dir.join("p0_b.img")).unwrap();
            std::fs::remove_dir_all(host_dir.join(guid_a.to_hex())).unwrap();
            let dst_b = host_config_path(&host_dir.join(guid_b.to_hex()));
            std::fs::create_dir_all(dst_b.parent().unwrap()).unwrap();
            std::fs::rename(&cfg_b_src, &dst_b).unwrap();
            Ok(())
        })
        .err()
        .expect("pool GUID swap during acquire_lock must fail with DeviceDrift");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::DeviceDrift { detail, .. })
                    if detail.contains("pool GUID changed while acquiring pool lock")
            ),
            "expected pool GUID DeviceDrift, got: {err:#}"
        );
    }

    // Helper: spawn a thread holding `LOCK_SH` on `target_file`, wait until Pass 1
    // acquires `LOCK_EX` on `probe_first_file` (`LOCK_SH | LOCK_NB` yields WouldBlock),
    // then run `mutate(target_file)` and drop `target_file` (releasing `LOCK_SH`).
    let spawn_toctou_mutator = |probe_first_path: PathBuf,
                                target_path: PathBuf,
                                stop_flag: Arc<AtomicBool>,
                                mutate: Box<dyn FnOnce(std::fs::File) + Send>|
     -> std::thread::JoinHandle<()> {
        let target_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&target_path)
            .unwrap();
        // Safety: valid open fd, standard flock(2) LOCK_SH.
        assert_eq!(
            unsafe { libc::flock(target_file.as_raw_fd(), libc::LOCK_SH) },
            0
        );
        let probe_file = std::fs::File::open(&probe_first_path).unwrap();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < deadline {
                // Safety: valid open fd, non-blocking LOCK_SH probe.
                let rc =
                    unsafe { libc::flock(probe_file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
                if rc == 0 {
                    unsafe { libc::flock(probe_file.as_raw_fd(), libc::LOCK_UN) };
                    std::thread::sleep(Duration::from_millis(2));
                } else {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::WouldBlock {
                        mutate(target_file);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            drop(target_file);
        })
    };

    // 2. Accepted DISK replica TOCTOU drift (`recovery.rs:626-632`).
    {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_dir = tmp.path().join("pools");
        let (pool_guid, _, _) = format_gpt_pool_fixture(
            "diskdrift",
            std::slice::from_ref(&d0),
            &p0,
            Some(&host_dir),
            ConfigPlacement::OnDisk,
        );
        let key_d0 = device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap().0;
        let key_p0 = device_key_for(&std::fs::metadata(&p0).unwrap()).unwrap().0;
        let (first_path, second_path, second_label) = if key_d0 < key_p0 {
            (d0.clone(), p0.clone(), "parity-0")
        } else {
            (p0.clone(), d0.clone(), "data-0")
        };
        let second_layout = find_member_gpt_layout(&second_path).unwrap().unwrap();
        let second_mu = second_layout.meta_part_uuid.unwrap();
        let second_off = second_layout.meta_start.unwrap();
        let second_len = second_layout.meta_len.unwrap();
        let pg = PoolGuid::try_from(pool_guid).unwrap();

        let mut opts = OpenPoolOptions::for_pool("diskdrift");
        opts.host_config_dir = Some(host_dir);
        opts.scan = ScanConfig::only_dir(tmp.path());

        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut handle_slot: Option<std::thread::JoinHandle<()>> = None;
        let res = open_replicas_for_recovery(&opts, second_label, |_| {
            let stop_c = Arc::clone(&stop_flag);
            handle_slot = Some(spawn_toctou_mutator(
                first_path.clone(),
                second_path.clone(),
                stop_c,
                Box::new(move |target_file| {
                    let slice = FileDev::from_file(target_file.try_clone().unwrap())
                        .unwrap()
                        .slice(second_off, second_len)
                        .unwrap();
                    let mut m = smol::block_on(ConfigMirror::read_agree(
                        vec![(slice, ReplicaId::Disk(second_mu))],
                        Some(&pg),
                    ))
                    .unwrap();
                    smol::block_on(m.update(|doc| {
                        doc.region_size = 2 << 20;
                    }))
                    .unwrap();
                    drop(m);
                    drop(target_file);
                }),
            ));
            Ok(())
        });
        stop_flag.store(true, Ordering::Release);
        if let Some(h) = handle_slot {
            h.join().unwrap();
        }
        let err = res
            .err()
            .expect("accepted disk mutation before Pass 1 claim must fail with DeviceDrift");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::DeviceDrift { detail, .. })
                    if detail.contains("accepted disk replica")
            ),
            "expected accepted disk DeviceDrift, got: {err:#}"
        );
    }

    // 3. Accepted HOST replica TOCTOU drift (`recovery.rs:664-668`).
    {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_dir = tmp.path().join("pools");
        let (pool_guid, _, _) = format_gpt_pool_fixture(
            "hostdrift",
            std::slice::from_ref(&d0),
            &p0,
            Some(&host_dir),
            ConfigPlacement::OnDisk,
        );
        let key_d0 = device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap().0;
        let key_p0 = device_key_for(&std::fs::metadata(&p0).unwrap()).unwrap().0;
        let first_path = if key_d0 < key_p0 {
            d0.clone()
        } else {
            p0.clone()
        };
        let cfg_path = host_config_path(&host_dir.join(pool_guid.to_hex()));
        let pg = PoolGuid::try_from(pool_guid).unwrap();

        let mut opts = OpenPoolOptions::for_pool("hostdrift");
        opts.host_config_dir = Some(host_dir);
        opts.scan = ScanConfig::only_dir(tmp.path());

        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut handle_slot: Option<std::thread::JoinHandle<()>> = None;
        let res = open_replicas_for_recovery(&opts, "host", |_| {
            let stop_c = Arc::clone(&stop_flag);
            handle_slot = Some(spawn_toctou_mutator(
                first_path.clone(),
                cfg_path.clone(),
                stop_c,
                Box::new(move |host_file| {
                    let hdev = FileDev::from_file(host_file.try_clone().unwrap()).unwrap();
                    let mut m = smol::block_on(ConfigMirror::read_agree(
                        vec![(hdev, ReplicaId::Host(0))],
                        Some(&pg),
                    ))
                    .unwrap();
                    smol::block_on(m.update(|doc| {
                        doc.region_size = 2 << 20;
                    }))
                    .unwrap();
                    drop(m);
                    drop(host_file);
                }),
            ));
            Ok(())
        });
        stop_flag.store(true, Ordering::Release);
        if let Some(h) = handle_slot {
            h.join().unwrap();
        }
        let err = res
            .err()
            .expect("accepted host mutation before Pass 2 claim must fail with DeviceDrift");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::DeviceDrift { detail, .. })
                    if detail.contains("accepted host config replica changed")
            ),
            "expected accepted host DeviceDrift, got: {err:#}"
        );
    }
}

#[test]
fn recovery_accept_target_matching_prefix_ambiguity_and_missing_members() {
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_dir = tmp.path().join("pools");
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_1234);

    let pool_guid = PoolGuid::from_bytes([0xE2; 16]).unwrap();
    let d0_pu = Guid([0x10, 0x20, 0x30, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    let p0_pu = Guid([0x10, 0x20, 0x30, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    // Share the 4-hex prefix "abcd" across both disks' MetaPartUuids.
    let d0_mu = Guid([0xab, 0xcd, 0x11, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    let p0_mu = Guid([0xab, 0xcd, 0x22, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);

    let (_, d0_p2) = write_seeded_member_disk(
        &mut rng,
        &d0,
        MemberRole::Data,
        "data-0",
        d0_pu,
        2 << 20,
        Some((d0_mu, None)),
    );
    let (_, p0_p2) = write_seeded_member_disk(
        &mut rng,
        &p0,
        MemberRole::Parity,
        "parity-0",
        p0_pu,
        2 << 20,
        Some((p0_mu, None)),
    );
    let (d0_off, d0_len) = d0_p2.unwrap();
    let (p0_off, p0_len) = p0_p2.unwrap();
    let m_d0 = MetaPartUuid::try_from(d0_mu).unwrap();
    let m_p0 = MetaPartUuid::try_from(p0_mu).unwrap();

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid,
        array_name: PoolName::new("selrec").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                2 << 20,
                Some(m_d0),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                2 << 20,
                0,
                Some(m_p0),
                None,
            ),
        ],
    };
    let cfg_path = host_config_path(&host_dir.join(pool_guid.to_hex()));
    create_or_ensure_config_img(&cfg_path).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open(&d0, true)
                    .unwrap()
                    .slice(d0_off, d0_len)
                    .unwrap(),
                ReplicaId::Disk(m_d0),
            ),
            (
                FileDev::open(&p0, true)
                    .unwrap()
                    .slice(p0_off, p0_len)
                    .unwrap(),
                ReplicaId::Disk(m_p0),
            ),
            (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    let mut opts = OpenPoolOptions::for_pool("selrec");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(tmp.path());

    // Host alias, exact ReplicaId, device path, full UUID, and unique >= 4-char hex prefix.
    assert_eq!(
        inspect_replicas_for_recovery(&opts, "host")
            .unwrap()
            .accepted
            .id,
        ReplicaId::Host(0)
    );
    assert_eq!(
        inspect_replicas_for_recovery(&opts, &format!("disk:{d0_mu}"))
            .unwrap()
            .accepted
            .id,
        ReplicaId::Disk(m_d0)
    );
    assert_eq!(
        inspect_replicas_for_recovery(&opts, d0.to_str().unwrap())
            .unwrap()
            .accepted
            .id,
        ReplicaId::Disk(m_d0)
    );
    assert_eq!(
        inspect_replicas_for_recovery(&opts, &p0_pu.to_string())
            .unwrap()
            .accepted
            .id,
        ReplicaId::Disk(m_p0)
    );
    assert_eq!(
        inspect_replicas_for_recovery(&opts, "abcd-11")
            .unwrap()
            .accepted
            .id,
        ReplicaId::Disk(m_d0)
    );

    // Empty target rejected.
    assert!(
        format!(
            "{:#}",
            inspect_replicas_for_recovery(&opts, "  ").unwrap_err()
        )
        .contains("must not be empty")
    );

    // Zero matches -> error formatting all available replicas.
    let zero_err = inspect_replicas_for_recovery(&opts, "deadbeef").unwrap_err();
    let zero_msg = format!("{zero_err:#}");
    assert!(
        zero_msg.contains("did not match any readable config replica")
            && zero_msg.contains("available replicas:")
            && zero_msg.contains("data-0")
            && zero_msg.contains("host:0"),
        "unexpected zero-match error: {zero_msg}"
    );

    // Ambiguous >= 4-char hex prefix -> error listing conflicting replicas.
    let amb_err = inspect_replicas_for_recovery(&opts, "abcd").unwrap_err();
    let amb_msg = format!("{amb_err:#}");
    assert!(
        amb_msg.contains("is ambiguous across multiple replicas")
            && amb_msg.contains("data-0")
            && amb_msg.contains("parity-0"),
        "unexpected ambiguous error: {amb_msg}"
    );

    // Missing active member (`p0` omitted) fails with `MissingMembers` unless allowed.
    let only_d0 = AttachedSet::from_paths(std::slice::from_ref(&d0));
    opts.scan = only_d0.scan.clone();
    opts.allow_missing_disks = false;
    let miss_err = inspect_replicas_for_recovery(&opts, "data-0").unwrap_err();
    assert!(
        matches!(
            miss_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers { missing, overridable: true, .. })
                if missing.len() == 1 && missing[0].label == "parity-0"
        ),
        "expected MissingMembers(parity-0), got: {miss_err:#}"
    );
    opts.allow_missing_disks = true;
    assert_eq!(
        inspect_replicas_for_recovery(&opts, "data-0")
            .unwrap()
            .accepted
            .id,
        ReplicaId::Disk(m_d0)
    );
}

#[test]
fn resolve_no_config_replicas_and_absent_clearing_syncing_failed_members() {
    use crate::disk::gpt::{GptPartition, guid_to_gpt_bytes};
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    // 1. P2-only disk without host config.img and `allow_missing_payloads = false`
    //    narrows active ConfigMirror down to 0 replicas -> `AssembleError::NoConfigReplicas`
    //    (`resolve.rs:679-685`).
    {
        let tmp = tempdir();
        let d0_p2_only = tmp.path().join("d0_p2_only.img");
        let empty_host = tmp.path().join("empty_host");
        std::fs::create_dir_all(&empty_host).unwrap();
        let dev_len = 8u64 << 20;
        let lbs = 512u64;
        let p2_off = 1u64 << 20;
        let p2_len = 1u64 << 20;
        make_sparse(&d0_p2_only, dev_len);

        let pool_guid = PoolGuid::from_bytes([0xC2; 16]).unwrap();
        let d0_pu = PayloadPartUuid::try_from(guid(141)).unwrap();
        let d0_mu = MetaPartUuid::try_from(guid(142)).unwrap();
        let p0_pu = PayloadPartUuid::try_from(guid(143)).unwrap();
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&d0_p2_only)
                .unwrap();
            write_gpt_layout(
                &f,
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &[GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(d0_mu.as_guid()),
                    first_lba: p2_off / lbs,
                    last_lba: (p2_off + p2_len) / lbs - 1,
                    attributes: 0,
                    name: "ferraid-meta".into(),
                }],
            )
            .unwrap();
        }
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid,
            array_name: PoolName::new("noreps").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    2 << 20,
                    Some(d0_mu),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Ok,
                    2 << 20,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let p2_slice = FileDev::open(&d0_p2_only, true)
            .unwrap()
            .slice(p2_off, p2_len)
            .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(p2_slice, ReplicaId::Disk(d0_mu))],
            meta,
        ))
        .unwrap();

        let mut opts = OpenPoolOptions::for_pool("noreps");
        opts.host_config_dir = Some(empty_host);
        opts.allow_foreign = true;
        opts.allow_missing_disks = true;
        opts.allow_missing_payloads = false;
        opts.read_only = true;
        opts.scan = ScanConfig::only_dir(tmp.path());

        let err = open_offline_pool(&opts)
            .err()
            .expect("zero active replicas after filtering must return NoConfigReplicas");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::NoConfigReplicas { detail })
                    if detail.contains("no active config replicas remain")
            ),
            "expected NoConfigReplicas, got: {err:#}"
        );
    }

    // 2. Disappearing P2 disk between Phase 1 and Phase 2 with `allow_missing_disks = true`
    //    and no host config leaves `mirror_inputs` empty -> `AssembleError::NoConfigReplicas`.
    {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let empty_host = tmp.path().join("empty_host");
        std::fs::create_dir_all(&empty_host).unwrap();
        format_gpt_pool_fixture(
            "vanishp2",
            std::slice::from_ref(&d0),
            &p0,
            None,
            ConfigPlacement::OnDisk,
        );

        struct ClearHookGuard;
        impl Drop for ClearHookGuard {
            fn drop(&mut self) {
                PHASE1_AFTER_HOOK.with(|s| {
                    s.borrow_mut().take();
                });
            }
        }
        let _guard = ClearHookGuard;
        let d0_rm = d0.clone();
        let p0_rm = p0.clone();
        PHASE1_AFTER_HOOK.with(|s| {
            *s.borrow_mut() = Some(Box::new(move || {
                let _ = std::fs::remove_file(&d0_rm);
                let _ = std::fs::remove_file(&p0_rm);
            }));
        });

        let mut opts = OpenPoolOptions::for_pool("vanishp2");
        opts.host_config_dir = Some(empty_host);
        opts.allow_foreign = true;
        opts.allow_missing_disks = true;
        opts.read_only = true;
        opts.scan = ScanConfig::only_dir(tmp.path());

        let err = open_offline_pool(&opts)
            .err()
            .expect("empty Phase-2 mirror_inputs must fail with NoConfigReplicas");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::NoConfigReplicas { detail })
                    if detail.contains("no readable active config replicas found")
            ),
            "expected NoConfigReplicas, got: {err:#}"
        );
    }

    // 3. `assemble_for_daemon` handles absent Clearing data, absent Syncing parity,
    //    and present/absent Failed parity members cleanly (`resolve.rs:909-932`).
    {
        let tmp = tempdir();
        let host_dir = tmp.path().join("pools");
        let mut rng = ChaCha8Rng::seed_from_u64(0x909_932);
        let pool_guid = PoolGuid::from_bytes([0xC8; 16]).unwrap();

        let d0 = tmp.path().join("d0.img");
        let d1 = tmp.path().join("d1.img");
        let p0 = tmp.path().join("p0.img");
        let p1 = tmp.path().join("p1.img");
        let p2 = tmp.path().join("p2.img");

        let d0_pu = rand_nonzero_guid(&mut rng);
        let d0_mu = rand_nonzero_guid(&mut rng);
        let d1_pu = rand_nonzero_guid(&mut rng);
        let p0_pu = rand_nonzero_guid(&mut rng);
        let p0_mu = rand_nonzero_guid(&mut rng);
        let p1_pu = rand_nonzero_guid(&mut rng);
        let p2_pu = rand_nonzero_guid(&mut rng);

        let (_, d0_p2) = write_seeded_member_disk(
            &mut rng,
            &d0,
            MemberRole::Data,
            "data-0",
            d0_pu,
            2 << 20,
            Some((d0_mu, None)),
        );
        write_seeded_member_disk(
            &mut rng,
            &d1,
            MemberRole::Data,
            "data-1",
            d1_pu,
            2 << 20,
            None,
        );
        let (_, p0_p2) = write_seeded_member_disk(
            &mut rng,
            &p0,
            MemberRole::Parity,
            "parity-0",
            p0_pu,
            2 << 20,
            Some((p0_mu, None)),
        );
        write_seeded_member_disk(
            &mut rng,
            &p1,
            MemberRole::Parity,
            "parity-1",
            p1_pu,
            2 << 20,
            None,
        );
        write_seeded_member_disk(
            &mut rng,
            &p2,
            MemberRole::Parity,
            "parity-2",
            p2_pu,
            2 << 20,
            None,
        );

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid,
            array_name: PoolName::new("statemix").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(d0_pu).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    2 << 20,
                    MetaPartUuid::try_new(d0_mu),
                ),
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(d1_pu).unwrap(),
                    DataSlot::new(1).unwrap(),
                    MemberState::Clearing,
                    2 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(p0_pu).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    2 << 20,
                    0,
                    MetaPartUuid::try_new(p0_mu),
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(p1_pu).unwrap(),
                    ParityKind::Q,
                    MemberState::Syncing,
                    2 << 20,
                    0,
                    None,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(p2_pu).unwrap(),
                    ParityKind::R,
                    MemberState::Failed,
                    2 << 20,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let (d0_off, d0_len) = d0_p2.unwrap();
        let (p0_off, p0_len) = p0_p2.unwrap();
        let cfg_path = host_config_path(&host_dir.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg_path).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![
                (
                    FileDev::open(&d0, true)
                        .unwrap()
                        .slice(d0_off, d0_len)
                        .unwrap(),
                    ReplicaId::Disk(MetaPartUuid::try_from(d0_mu).unwrap()),
                ),
                (
                    FileDev::open(&p0, true)
                        .unwrap()
                        .slice(p0_off, p0_len)
                        .unwrap(),
                    ReplicaId::Disk(MetaPartUuid::try_from(p0_mu).unwrap()),
                ),
                (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
            ],
            meta,
        ))
        .unwrap();

        let reactor = Rc::new(UringReactor::new(16).unwrap());
        let mut opts = OpenPoolOptions::for_pool("statemix");
        opts.host_config_dir = Some(host_dir);
        opts.allow_missing_disks = true;

        // Omit Clearing d1 and Syncing p1; keep Failed p2 present.
        let set_with_failed_p2 = AttachedSet::from_paths(&[d0.clone(), p0.clone(), p2]);
        opts.scan = set_with_failed_p2.scan.clone();
        let asm = assemble_for_daemon(&opts, &reactor).unwrap();
        assert!(asm.data[0].dev.is_some());
        assert!(asm.data[1].dev.is_none() && asm.data[1].absent_ok);
        assert!(asm.parity[0].dev.is_some());
        assert!(asm.parity[1].dev.is_none() && asm.parity[1].absent_ok);
        assert!(asm.parity[2].dev.is_some() && !asm.parity[2].absent_ok);
        drop(asm);

        // Also omit Failed p2 -> dev: None and absent_ok: false.
        let set_without_p2 = AttachedSet::from_paths(&[d0, p0]);
        opts.scan = set_without_p2.scan.clone();
        let asm2 = assemble_for_daemon(&opts, &reactor).unwrap();
        assert!(asm2.parity[2].dev.is_none() && !asm2.parity[2].absent_ok);
        drop(asm2);
        reactor.cancel_and_drain();
    }
}

#[test]
fn claim_session_drops_store_and_host_staging_before_pool_lock() {
    use crate::disk::device::{AccessMode, ReadWrite, open_exclusive_backing};
    use crate::disk::probe::probe_disks;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::sync::{Arc, Mutex};

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let cfg_path = host_config_path(&tmp.path().join("fresh_pools/pool_a"));
    let intent_path = tmp.path().join("fresh_intents/pool_a/intent_p0.img");

    let mut rng = ChaCha8Rng::seed_from_u64(0xC1A1_5E55);
    let d0_pu = rand_nonzero_guid(&mut rng);
    let d0_mu = rand_nonzero_guid(&mut rng);
    write_seeded_member_disk(
        &mut rng,
        &d0,
        MemberRole::Data,
        "data-0",
        d0_pu,
        2 << 20,
        Some((d0_mu, None)),
    );
    let probed = probe_disks(&ScanConfig::only_dir(tmp.path())).unwrap();
    let rep = probed[0].config_slices[0].clone();
    let meta_pu = MetaPartUuid::try_from(d0_mu).unwrap();

    struct DropSpyLock {
        disk_path: PathBuf,
        cfg_path: PathBuf,
        intent_path: PathBuf,
        events: Arc<Mutex<Vec<&'static str>>>,
    }
    impl Drop for DropSpyLock {
        fn drop(&mut self) {
            assert!(
                open_exclusive_backing::<ReadWrite>(&self.disk_path).is_ok(),
                "BackingStore exclusive disk fd must close BEFORE pool_lock drops"
            );
            assert!(
                !self.cfg_path.exists() && !self.cfg_path.parent().unwrap().exists(),
                "host_staging must unlink newly staged config.img BEFORE pool_lock drops"
            );
            assert!(
                !self.intent_path.exists() && !self.intent_path.parent().unwrap().exists(),
                "host_staging must unlink newly staged intent file BEFORE pool_lock drops"
            );
            self.events.lock().unwrap().push("pool_lock_dropped");
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    {
        let mut session = ClaimSession::new(DropSpyLock {
            disk_path: d0.clone(),
            cfg_path: cfg_path.clone(),
            intent_path: intent_path.clone(),
            events: Arc::clone(&events),
        });
        let _slice = session
            .claim_config_slice(&rep, meta_pu, AccessMode::ReadWrite)
            .unwrap();
        let _cfg_dev = session.stage_host_config(&cfg_path).unwrap();
        let _intent_dev = session.stage_host_intent(&intent_path, 64 << 10).unwrap();
        assert!(cfg_path.exists() && intent_path.exists());
        assert!(
            open_exclusive_backing::<ReadWrite>(&d0).is_err(),
            "disk must remain exclusively locked while ClaimSession is alive"
        );
        // Drop without disarming: `_intent_dev`/`_cfg_dev`/`_slice` drop first,
        // then `session` drops `store` -> `host_staging` -> `pool_lock`.
    }
    assert_eq!(*events.lock().unwrap(), vec!["pool_lock_dropped"]);
}

#[test]
fn open_offline_pool_with_lock_rolls_back_staged_config_before_releasing_pool_lock() {
    use crate::disk::device::{ReadWrite, open_exclusive_backing};
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::config_store::ConfigStoreError;
    use ferraid_core::format::ab_slot::Slot;
    use ferraid_core::format::config_page::{CONFIG_LAYOUT, DecodedConfigPage};
    use ferraid_core::meta::Hash128;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    let tmp = tempdir();
    let d0 = tmp.path().join("d0.img");
    let p0 = tmp.path().join("p0.img");
    let host_dir = tmp.path().join("fresh_host");

    let mut rng = ChaCha8Rng::seed_from_u64(0xB061_0F11);
    let pool_guid = PoolGuid::try_from(rand_nonzero_guid(&mut rng)).unwrap();
    let d0_pu = rand_nonzero_guid(&mut rng);
    let d0_mu = rand_nonzero_guid(&mut rng);
    let p0_pu = rand_nonzero_guid(&mut rng);
    let p0_mu = rand_nonzero_guid(&mut rng);

    let (_, d0_p2) = write_seeded_member_disk(
        &mut rng,
        &d0,
        MemberRole::Data,
        "data-0",
        d0_pu,
        2 << 20,
        Some((d0_mu, None)),
    );
    let (_, p0_p2) = write_seeded_member_disk(
        &mut rng,
        &p0,
        MemberRole::Parity,
        "parity-0",
        p0_pu,
        2 << 20,
        Some((p0_mu, None)),
    );

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid,
        array_name: PoolName::new("rollfail").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(d0_pu).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                2 << 20,
                MetaPartUuid::try_new(d0_mu),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(p0_pu).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                2 << 20,
                0,
                MetaPartUuid::try_new(p0_mu),
                None,
            ),
        ],
    };

    // Stamp epoch = u64::MAX - 1 on both P2 slices so `read_agree_tagged` succeeds
    // (staging a blank host `config.img` that needs 2 repair epochs) and
    // `m.roll_forward()` deterministically fails with `CounterOverflow`.
    let max_slot = DecodedConfigPage::encode_slot(&meta, 1, u64::MAX - 1, Hash128::ZERO).unwrap();
    for (path, (off, len)) in [(&d0, d0_p2.unwrap()), (&p0, p0_p2.unwrap())] {
        let slice = FileDev::open(path, true).unwrap().slice(off, len).unwrap();
        smol::block_on(async {
            slice
                .write_at(CONFIG_LAYOUT.slot_off(Slot::A), &max_slot)
                .await
                .unwrap();
            slice.flush().await.unwrap();
        });
    }

    let staged_cfg = host_config_path(&host_dir.join(pool_guid.to_hex()));
    let lock_dropped = Arc::new(AtomicBool::new(false));
    struct RollbackSpyLock {
        disks: Vec<PathBuf>,
        staged_cfg: PathBuf,
        dropped: Arc<AtomicBool>,
    }
    impl Drop for RollbackSpyLock {
        fn drop(&mut self) {
            for disk in &self.disks {
                assert!(
                    open_exclusive_backing::<ReadWrite>(disk).is_ok(),
                    "disk {} flock must be released BEFORE pool_lock drops",
                    disk.display()
                );
            }
            assert!(
                !self.staged_cfg.exists() && !self.staged_cfg.parent().unwrap().exists(),
                "staged host config.img must be unlinked BEFORE pool_lock drops"
            );
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    let mut opts = OpenPoolOptions::for_pool("rollfail");
    opts.host_config_dir = Some(host_dir);
    opts.allow_foreign = true;
    opts.read_only = false;
    opts.scan = ScanConfig::only_dir(tmp.path());

    let err = open_offline_pool_with_lock(&opts, |_guid| {
        Ok(RollbackSpyLock {
            disks: vec![d0.clone(), p0.clone()],
            staged_cfg: staged_cfg.clone(),
            dropped: Arc::clone(&lock_dropped),
        })
    })
    .err()
    .expect("roll_forward must fail with CounterOverflow at epoch = u64::MAX");

    assert!(
        matches!(
            err.downcast_ref::<AssembleError>(),
            Some(AssembleError::CorruptConfig {
                op: "roll forward config",
                source: ConfigStoreError::CounterOverflow,
                ..
            })
        ),
        "expected CorruptConfig(CounterOverflow), got: {err:#}"
    );
    assert!(lock_dropped.load(Ordering::SeqCst));
}
