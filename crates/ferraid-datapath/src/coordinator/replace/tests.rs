use super::*;
use ferraid_core::array::DiskHealth;
use std::cell::RefCell;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ferraid_core::checkpoints::TaskCheckpoints;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Hash128, MemberMeta,
    MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::status::ArrayState;

use crate::coordinator::boot::{StartOptions, assemble_core};
use crate::coordinator::config;
use crate::coordinator::jobs::TestRebuildGate;
use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
use crate::coordinator::tests::{
    build_inprocess_coord_state, build_inprocess_coord_state_full,
    create_gpt_fixture_on_disk_intent, create_gpt_fixture_sized, create_sealable_memfd,
};
use crate::disk::checkpoints::{checkpoints_path, write_checkpoints};
use crate::disk::host_config::{CONFIG_IMG_FILENAME, pool_intent_path};
use crate::disk::member_format::{
    commit_gpt_member, find_member_gpt_layout, format_host_intent_file, generate_guid,
    plan_gpt_member,
};
use crate::io::uring_dev::UringReactor;
use crate::test_support::{make_sparse, tempdir};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use std::os::unix::fs::symlink;
use std::os::unix::io::{AsRawFd, OwnedFd};

type TestCoordHarness = (
    Rc<CoordState>,
    Rc<smol::LocalExecutor<'static>>,
    UringReactor,
    Arc<DoorbellChannel<CoordMsg>>,
    Box<u64>,
);

fn make_state(fx: &crate::coordinator::tests::GptFixture) -> TestCoordHarness {
    let mut opts = StartOptions::for_pool("reppool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
    (state, exe, reactor, channel, doorbell_buf)
}

fn drive_local<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    fut: impl std::future::Future<Output = T> + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    exe.spawn(async move {
        let _ = tx.send(fut.await);
    })
    .detach();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(Instant::now() < deadline, "local future timed out");
        while exe.try_tick() {}
        if let Ok(v) = rx.try_recv() {
            return v;
        }
        if reactor.submit_and_drain().unwrap() {
            reactor
                .arm_doorbell(
                    channel.eventfd_raw(),
                    &mut **doorbell_buf as *mut u64 as *mut u8,
                )
                .unwrap();
        }
    }
}

#[test]
fn replace_job_new_clamps_and_aligns_start_bytes_and_rejects_missing_member() {
    let fx = create_gpt_fixture_sized("rep_new", "reppool", 4 << 20, 16 << 10);
    let (state, _exe, reactor, _channel, _buf) = make_state(&fx);
    let spare = fx._dir.path().join("sp.img");

    // Missing old_guid -> Err.
    let missing = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "data-0".into(),
            resolved: (DiskRef::Data(0), generate_guid().unwrap(), MemberRole::Data),
            spare_path_buf: spare.clone(),
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    );
    let missing_err = missing.err().expect("missing old_guid must fail");
    assert!(
        missing_err.contains("not in config"),
        "unexpected ReplaceJob::new error: {missing_err}"
    );

    // Huge start_bytes clamps to required_len.
    let resolved = state.resolve("data-0").unwrap();
    let job = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "data-0".into(),
            resolved,
            spare_path_buf: spare.clone(),
            self_replace: false,
            start_bytes: u64::MAX,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    )
    .unwrap();
    assert_eq!(job.start_bytes, job.required_len);

    // Unaligned sub-EOF start_bytes aligns down to io_align.
    let aligned_job = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "data-0".into(),
            resolved,
            spare_path_buf: spare,
            self_replace: false,
            start_bytes: 8192 + 123,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    )
    .unwrap();
    assert_eq!(aligned_job.start_bytes, 8192);
    reactor.cancel_and_drain();
}

#[test]
fn check_foreign_config_on_accepts_blank_and_same_pool_rejects_foreign() {
    let fx = create_gpt_fixture_sized("rep_foreign", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let spare = fx._dir.path().join("cfg_sp.img");
    make_sparse(&spare, ferraid_core::format::config_page::CONFIG_MIN_BYTES);
    let resolved = state.resolve("data-0").unwrap();
    let make_job = || {
        ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap()
    };

    let dev = UringDev::open(&spare, reactor.clone()).unwrap();

    // 1. Blank -> Ok.
    let r_blank = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job();
        let d = dev.clone();
        async move { job.check_foreign_config_on(&d).await }
    });
    assert!(r_blank.is_ok());

    // 2. Same pool -> Ok.
    let (same_doc, _) = state.config.current();
    let page = ferraid_core::format::config_page::DecodedConfigPage::encode_slot(
        &same_doc,
        1,
        1,
        Hash128::ZERO,
    )
    .unwrap();
    let mut ab = vec![0u8; ferraid_core::format::config_page::CONFIG_MIN_BYTES as usize];
    ab[..page.len()].copy_from_slice(&page);
    std::fs::write(&spare, &ab).unwrap();
    let r_same = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job();
        let d = dev.clone();
        async move { job.check_foreign_config_on(&d).await }
    });
    assert!(r_same.is_ok(), "unexpected error: {r_same:?}");

    // 3. Foreign pool -> Err.
    let foreign_doc = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(generate_guid().unwrap()).unwrap(),
        array_name: PoolName::new("otherpool").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4096,
                None,
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                4096,
                0,
                None,
                None,
            ),
        ],
    };
    let fpage = ferraid_core::format::config_page::DecodedConfigPage::encode_slot(
        &foreign_doc,
        1,
        1,
        Hash128::ZERO,
    )
    .unwrap();
    let mut fab = vec![0u8; ferraid_core::format::config_page::CONFIG_MIN_BYTES as usize];
    fab[..fpage.len()].copy_from_slice(&fpage);
    std::fs::write(&spare, &fab).unwrap();
    let r_foreign = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job();
        async move { job.check_foreign_config_on(&dev).await }
    });
    assert!(
        r_foreign
            .unwrap_err()
            .contains("already carries ferraid config metadata")
    );
    reactor.cancel_and_drain();
}

#[test]
fn cleanup_rebuild_artifacts_removes_state_and_intent_file() {
    let fx = create_gpt_fixture_sized("rep_clean", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let rstate = state.checkpoints_file();
    let intent = fx._dir.path().join("intent_test.img");
    let old_pu = state.config.current().0.members[0].part_uuid;
    let cp = TaskCheckpoints::single(
        PoolGuid::try_from(state.boot.array_guid).unwrap(),
        TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: old_pu,
            new_part_uuid: old_pu,
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 0,
            parity_epoch: 0,
        },
    );
    write_checkpoints(&rstate, &cp).unwrap();
    std::fs::write(&intent, b"intent").unwrap();

    drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let st = Rc::clone(&state);
        let ip = intent.clone();
        async move { cleanup_rebuild_artifacts(&st, old_pu, "data-0", Some(ip)).await }
    });
    assert!(
        crate::disk::checkpoints::read_checkpoints(&rstate)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty())
    );
    assert!(!intent.exists());
    reactor.cancel_and_drain();
}

#[test]
fn clear_rebuild_target_guard_displays_spare_while_rebuilding_and_clears_on_drop() {
    let fx = create_gpt_fixture_sized("rep_tgt", "reppool", 4 << 20, 16 << 10);
    let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);
    let orig_path = fx.d0.display().to_string();
    let spare = fx._dir.path().join("spare_display.img");
    let spare_str = spare.display().to_string();
    make_sparse(&spare, 4 << 20);

    // Healthy member rejects replace with human-readable lowercase health name.
    let resolved = state.resolve("data-0").unwrap();
    let check_err = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "data-0".into(),
            resolved,
            spare_path_buf: spare.clone(),
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    )
    .unwrap()
    .check_target_failed()
    .unwrap_err();
    assert!(
        check_err.contains("(health: healthy)"),
        "expected lowercase health name, got: {check_err}"
    );

    // Guard does not override dev_path when member is Healthy.
    {
        let _guard =
            ClearRebuildTargetOnDrop::set(Rc::clone(&state), DiskRef::Data(0), spare_str.clone());
        state.publish_snapshot();
        assert_eq!(state.peek.array_status().members[0].dev_path, orig_path);
    }
    assert!(state.rebuild_target.borrow().is_none());

    // Fail data-0 and swap in a spare so DiskHealth becomes Rebuilding.
    state.core.fail_disk(DiskRef::Data(0));
    let spare_dev = UringDev::open(&spare, reactor.clone()).unwrap();
    let metered = MeteredUringDev::with_telemetry(
        spare_dev,
        Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
        IoClass::Data,
    );
    state
        .core
        .replace_data_disk_at_cursor(0, metered, 0)
        .unwrap();

    // While guard is alive and health == Rebuilding, snapshot exposes spare_str.
    let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard =
            ClearRebuildTargetOnDrop::set(Rc::clone(&state), DiskRef::Data(0), spare_str.clone());
        state.publish_snapshot();
        let st = state.peek.array_status();
        assert_eq!(st.members[0].health, DiskHealth::Rebuilding);
        assert_eq!(st.members[0].dev_path, spare_str);
        panic!("simulated exit");
    }));
    assert!(unwind_res.is_err());
    assert!(
        state.rebuild_target.borrow().is_none(),
        "RAII guard must clear rebuild_target even on unwind"
    );
    state.publish_snapshot();
    assert_eq!(state.peek.array_status().members[0].dev_path, orig_path);

    reactor.cancel_and_drain();
}

/// Deterministic `{FreshSpare, SelfReplace, Resuming} × {CommitOk, CommitErr, StepFailed, Cancelled}`
/// postcondition matrix (`24-N2`) asserting exact post-state of:
/// - `rebuild.state` presence,
/// - `intent_<new>.img` and `intent_<old>.img` presence,
/// - `ConfigManager` disk/host replica counts & `contains_disk_replica`,
/// - `ArrayMeta` member `part_uuid` / `state` / `meta_part_uuid`,
/// - `JobTerminalState` in `last_job(OpKind::Rebuild)`.
#[test]
fn replace_job_postcondition_matrix_fresh_self_resuming_x_outcomes() {
    #[derive(Clone, Copy, Debug)]
    enum Mode {
        FreshSpare,
        SelfReplace,
        Resuming,
    }
    #[derive(Clone, Copy, Debug)]
    enum Outcome {
        CommitOk,
        CommitErr,
        StepFailed,
        Cancelled,
    }

    fn make_memfd_file(dir: &std::path::Path, file_name: &str, size: u64) -> (PathBuf, OwnedFd) {
        let memfd = create_sealable_memfd(file_name);
        let f = std::fs::File::from(memfd.try_clone().unwrap());
        f.set_len(size).unwrap();
        let path = dir.join(file_name);
        symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &path).unwrap();
        (path, memfd)
    }

    let data_disk_len = 4u64 << 20;
    let parity_disk_len = 5u64 << 20;
    let region_size = 16u64 << 10;

    for mode in [Mode::FreshSpare, Mode::SelfReplace, Mode::Resuming] {
        for outcome in [
            Outcome::CommitOk,
            Outcome::CommitErr,
            Outcome::StepFailed,
            Outcome::Cancelled,
        ] {
            let tag = format!("{mode:?}/{outcome:?}");
            let dir = tempdir();
            let pools_dir = dir.path().join("pools");
            let d0 = dir.path().join("d0.img");
            let d1 = dir.path().join("d1.img");
            let p0 = dir.path().join("p0.img");
            make_sparse(&d0, data_disk_len);
            make_sparse(&d1, data_disk_len);
            make_sparse(&p0, parity_disk_len);

            let array_guid = generate_guid().unwrap();
            let mut members = Vec::with_capacity(3);
            let mut replicas = Vec::new();
            // Format data disks without P2 (like adopted data disks) and parity-0 with P2
            // under ConfigPlacement::OnDisk so ONLY parity-0 + host carry config replicas:
            // this exercises real `extra_replica = Some(...)` in `commit_adding_replica`
            // while allowing deterministic `CommitErr` via sealing host + P2-truncating spare.
            for (i, path) in [&d0, &d1].iter().enumerate() {
                let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
                let plan = plan_gpt_member(
                    path,
                    lock.as_backing_ref(),
                    MemberRole::Data,
                    false,
                    false,
                    "matpool",
                )
                .unwrap();
                let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
                members.push(MemberMeta::new_data(
                    fmt.part_uuid,
                    DataSlot::new(i as u8).unwrap(),
                    MemberState::Ok,
                    fmt.usable_bytes,
                    fmt.meta_part_uuid,
                ));
            }
            let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
            let has_p_cfg = ConfigPlacement::OnDisk.has_disk_config();
            let p_plan = plan_gpt_member(
                &p0,
                p_lock.as_backing_ref(),
                MemberRole::Parity,
                has_p_cfg,
                false,
                "matpool",
            )
            .unwrap();
            let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
            drop(p_lock);
            let old_pu = p_fmt.part_uuid;
            let old_mu = p_fmt.meta_part_uuid.unwrap();
            let parity_cover = p_fmt.usable_bytes;
            let iparams = intent_params_with_epoch(
                *array_guid.as_bytes(),
                *old_pu.as_bytes(),
                region_size,
                parity_cover,
                0,
            );
            let old_intent_path =
                pool_intent_path(&pools_dir, &array_guid.to_hex(), &old_pu.to_hex());
            format_host_intent_file(&old_intent_path, &iparams).unwrap();
            replicas.push((p_fmt.meta_slice.unwrap(), ReplicaId::Disk(old_mu)));
            members.push(MemberMeta::new_parity(
                old_pu,
                ParityKind::P,
                MemberState::Failed,
                parity_cover,
                0,
                Some(old_mu),
                None,
            ));

            let meta = ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::OnDisk,
                array_guid: PoolGuid::try_from(array_guid).unwrap(),
                array_name: PoolName::new("matpool").unwrap(),
                region_size,
                io_align: DEFAULT_IO_ALIGN,
                members,
            };

            let host_pool_dir = pools_dir.join(array_guid.to_hex());
            std::fs::create_dir_all(&host_pool_dir).unwrap();
            let boot_cfg_img = host_pool_dir.join(CONFIG_IMG_FILENAME);
            make_sparse(
                &boot_cfg_img,
                ferraid_core::format::config_page::CONFIG_MIN_BYTES,
            );
            replicas.push((
                FileDev::open(&boot_cfg_img, true).unwrap(),
                ReplicaId::Host(0),
            ));
            smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

            let gate = TestRebuildGate::new_held();
            let mut opts = StartOptions::for_pool("matpool");
            opts.allow_missing_disks = true;
            opts.host_config_dir = Some(pools_dir.clone());
            opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            opts.test_rebuild_gate = Some(gate.clone());

            let mut doorbell_buf = Box::new(0u64);
            let reactor = UringReactor::new(64).unwrap();
            let exe = Rc::new(smol::LocalExecutor::new());
            let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
            let mut boot =
                assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();

            // Swap ConfigManager's single host replica to a sealable memfd seeded
            // with the exact formatted config image so CommitErr seals it cleanly.
            let (host_memfd_link, host_memfd) = make_memfd_file(
                dir.path(),
                "host_config_memfd.img",
                ferraid_core::format::config_page::CONFIG_MIN_BYTES,
            );
            {
                let bytes = std::fs::read(&boot_cfg_img).unwrap();
                let mut f = std::fs::File::from(host_memfd.try_clone().unwrap());
                std::io::Write::write_all(&mut f, &bytes).unwrap();
                f.sync_all().unwrap();
            }
            let host_uring = UringDev::open(&host_memfd_link, reactor.clone()).unwrap();
            let pool_guid = PoolGuid::try_from(array_guid).unwrap();
            let host_tag = host_memfd_link.clone();
            let (memfd_mirror, _) =
                drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
                    ConfigMirror::assemble_tagged(
                        vec![(
                            host_uring,
                            ReplicaId::Host(0),
                            crate::disk::assemble::MirrorReplicaTag::Host(host_tag),
                        )],
                        Some(&pool_guid),
                    )
                    .await
                    .unwrap()
                });
            boot.config = Rc::new(config::ConfigManager::new(
                memfd_mirror,
                None,
                boot.info.meta.clone(),
                boot.info.seqno,
            ));
            boot.boot_ctx.test_rebuild_gate = Some(gate.clone());
            let (state, _) = CoordState::from_boot_assembly_for_test(
                boot,
                Rc::clone(&exe),
                reactor.clone(),
                channel.doorbell(),
                ArrayState::Degraded,
            );
            state.jobs.recovery.abort();

            // Initial failed parity-0 has zero disk config replicas and 1 host replica.
            assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
            assert_eq!(state.config.host_replica_count(), 1, "{tag}");
            let init_seqno = state.config.current().1;
            let rstate_file = checkpoints_path(&pools_dir, &array_guid.to_hex());

            // Prepare target device + ReplaceParams per mode.
            let (spare_path, spare_memfd, params, target, expected_new_pu_opt) = match mode {
                Mode::FreshSpare => {
                    let (sp, sp_fd) = make_memfd_file(dir.path(), "spare.img", parity_disk_len);
                    let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                    let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                    let resolved = state.resolve("parity-0").unwrap();
                    (
                        sp.clone(),
                        sp_fd,
                        ReplaceParams {
                            disk: "parity-0".into(),
                            resolved,
                            spare_path_buf: sp,
                            self_replace: false,
                            start_bytes: 0,
                            recompute_regions: Vec::new(),
                            expected_payload_uuid: None,
                            expected_meta_uuid: None,
                            target_intent_part_uuid: None,
                            resuming: false,
                        },
                        vt,
                        None,
                    )
                }
                Mode::SelfReplace => {
                    // Copy p0's formatted GPT image into a sealable memfd so
                    // CommitErr/StepFailed can seal/truncate it while reusing p0's
                    // exact payload & meta PARTUUIDs (`self_replace = true`).
                    let (sp, sp_fd) = make_memfd_file(dir.path(), "self_p0.img", parity_disk_len);
                    {
                        let bytes = std::fs::read(&p0).unwrap();
                        let mut f = std::fs::File::from(sp_fd.try_clone().unwrap());
                        std::io::Write::write_all(&mut f, &bytes).unwrap();
                        f.sync_all().unwrap();
                    }
                    let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                    let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                    let resolved = state.resolve("parity-0").unwrap();
                    (
                        sp.clone(),
                        sp_fd,
                        ReplaceParams {
                            disk: "parity-0".into(),
                            resolved,
                            spare_path_buf: sp,
                            self_replace: true,
                            start_bytes: 0,
                            recompute_regions: Vec::new(),
                            expected_payload_uuid: None,
                            expected_meta_uuid: None,
                            target_intent_part_uuid: None,
                            resuming: false,
                        },
                        vt,
                        Some(old_pu),
                    )
                }
                Mode::Resuming => {
                    let (sp, sp_fd) =
                        make_memfd_file(dir.path(), "resume_spare.img", parity_disk_len);
                    let (sp_pu, sp_mu) = {
                        let lock = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                        let plan = plan_gpt_member(
                            &sp,
                            lock.as_backing_ref(),
                            MemberRole::Parity,
                            has_p_cfg,
                            false,
                            "matpool",
                        )
                        .unwrap();
                        let fmt = commit_gpt_member(&sp, &lock, &plan).unwrap();
                        (fmt.part_uuid, fmt.meta_part_uuid.unwrap())
                    };
                    let sp_iparams = intent_params_with_epoch(
                        *array_guid.as_bytes(),
                        *sp_pu.as_bytes(),
                        region_size,
                        parity_cover,
                        0,
                    );
                    let sp_intent_path =
                        pool_intent_path(&pools_dir, &array_guid.to_hex(), &sp_pu.to_hex());
                    format_host_intent_file(&sp_intent_path, &sp_iparams).unwrap();
                    write_checkpoints(
                        &rstate_file,
                        &TaskCheckpoints::single(
                            PoolGuid::try_from(array_guid).unwrap(),
                            TaskCheckpoint {
                                task_kind: TaskKind::ReplaceParity,
                                clean_pause: true,
                                phase: 0,
                                old_part_uuid: old_pu,
                                new_part_uuid: sp_pu,
                                new_meta_part_uuid: Some(sp_mu),
                                new_intent_part_uuid: None,
                                cursor_bytes: 16 * 4096,
                                parity_epoch: 0,
                            },
                        ),
                    )
                    .unwrap();
                    let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                    let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                    let resolved = state.resolve("parity-0").unwrap();
                    (
                        sp.clone(),
                        sp_fd,
                        ReplaceParams {
                            disk: "parity-0".into(),
                            resolved,
                            spare_path_buf: sp,
                            self_replace: false,
                            start_bytes: 16 * 4096,
                            recompute_regions: Vec::new(),
                            expected_payload_uuid: Some(sp_pu),
                            expected_meta_uuid: Some(sp_mu),
                            target_intent_part_uuid: None,
                            resuming: true,
                        },
                        vt,
                        Some(sp_pu),
                    )
                }
            };

            assert!(
                state.claim_replace_slot(MemberRole::Parity).is_ok(),
                "{tag}"
            );
            let job = ReplaceJob::new(Rc::clone(&state), params).unwrap();
            let (acc_tx, acc_rx) = mpsc::channel();
            exe.spawn(async move {
                job.run(target, move |r| {
                    let _ = acc_tx.send(r);
                })
                .await;
            })
            .detach();

            // Drive until `on_accept` fires (prep_and_swap complete; rebuild parked at gate).
            let accept_deadline = Instant::now() + Duration::from_secs(15);
            let accept_res = loop {
                assert!(Instant::now() < accept_deadline, "{tag}: accept timed out");
                while exe.try_tick() {}
                if let Ok(r) = acc_rx.try_recv() {
                    break r;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut *doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            };
            accept_res.unwrap_or_else(|e| panic!("{tag}: prep_and_swap failed: {e}"));
            while exe.try_tick() {}

            // Discover the spare's exact payload UUID & P2 meta offset from its GPT now.
            let sp_layout = find_member_gpt_layout(&spare_path)
                .unwrap()
                .expect("prepared spare must carry GPT layout");
            let new_pu = sp_layout.payload_part_uuid;
            if let Some(exp) = expected_new_pu_opt {
                assert_eq!(new_pu, exp, "{tag}: spare payload UUID mismatch");
            }
            let new_intent_path =
                pool_intent_path(&pools_dir, &array_guid.to_hex(), &new_pu.to_hex());
            assert!(
                rstate_file.exists(),
                "{tag}: rebuild.state must exist mid-rebuild"
            );
            assert!(
                new_intent_path.exists(),
                "{tag}: new intent file must exist mid-rebuild"
            );

            // Inject deterministic outcome fault while rebuild is parked at gate.
            match outcome {
                Outcome::CommitOk => {
                    gate.release();
                }
                Outcome::CommitErr => {
                    // Seal host config memfd read-only AND truncate spare memfd to
                    // `meta_start` + F_SEAL_GROW so P1 payload writes succeed during
                    // rebuild while P2 config writes fail with EPERM in Phase 1!
                    unsafe {
                        assert_eq!(
                            libc::fcntl(
                                host_memfd.as_raw_fd(),
                                libc::F_ADD_SEALS,
                                libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                            ),
                            0
                        );
                    }
                    let meta_start = sp_layout.meta_start.expect("parity spare has P2");
                    let sp_file = std::fs::File::from(spare_memfd.try_clone().unwrap());
                    sp_file.set_len(meta_start).unwrap();
                    unsafe {
                        assert_eq!(
                            libc::fcntl(
                                spare_memfd.as_raw_fd(),
                                libc::F_ADD_SEALS,
                                libc::F_SEAL_GROW,
                            ),
                            0
                        );
                    }
                    gate.release();
                }
                Outcome::StepFailed => {
                    // Seal spare memfd read-only so rebuild_step write fails fatally.
                    unsafe {
                        assert_eq!(
                            libc::fcntl(
                                spare_memfd.as_raw_fd(),
                                libc::F_ADD_SEALS,
                                libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                            ),
                            0
                        );
                    }
                    gate.release();
                }
                Outcome::Cancelled => {
                    assert!(state.jobs.sync_parity.request_cancel(), "{tag}");
                    gate.release();
                }
            }

            // Drive until parity replace job finishes.
            let finish_deadline = Instant::now() + Duration::from_secs(30);
            loop {
                assert!(
                    Instant::now() < finish_deadline,
                    "{tag}: parity replace timed out"
                );
                while exe.try_tick() {}
                if !state.jobs.sync_parity.running() {
                    break;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut *doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            }
            while exe.try_tick() {}

            let (final_doc, final_seqno) = state.config.current();
            let parity_member = final_doc
                .members_of(MemberRole::Parity)
                .next()
                .expect("parity-0 member");
            let completed = state
                .peek
                .array_status()
                .last_job(OpKind::SyncParity)
                .cloned()
                .expect("completed parity sync job");

            match outcome {
                Outcome::CommitOk => {
                    assert_eq!(completed.terminal, JobTerminalState::Succeeded, "{tag}");
                    assert!(
                        crate::disk::checkpoints::read_checkpoints(&rstate_file)
                            .unwrap()
                            .is_none_or(|c| c.entries.is_empty()),
                        "{tag}: rebuild checkpoint entry must be removed"
                    );
                    assert!(new_intent_path.exists(), "{tag}: active intent must remain");
                    if matches!(mode, Mode::SelfReplace) {
                        assert!(
                            old_intent_path.exists(),
                            "{tag}: self_replace shares intent"
                        );
                    } else {
                        assert!(
                            !old_intent_path.exists(),
                            "{tag}: stale old intent must be removed"
                        );
                    }
                    assert_eq!(state.config.disk_replica_count(), 1, "{tag}");
                    assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                    assert!(state.config.contains_disk_replica(new_pu), "{tag}");
                    assert!(final_seqno > init_seqno, "{tag}");
                    assert_eq!(parity_member.part_uuid, new_pu, "{tag}");
                    assert_eq!(parity_member.state, MemberState::Ok, "{tag}");
                    assert_eq!(
                        parity_member.meta_part_uuid, sp_layout.meta_part_uuid,
                        "{tag}"
                    );
                }
                Outcome::CommitErr => {
                    assert!(
                        matches!(
                            &completed.terminal,
                            JobTerminalState::Failed { message }
                                if message.contains("config commit failed")
                        ),
                        "{tag}: unexpected terminal {:?}",
                        completed.terminal
                    );
                    assert!(
                        rstate_file.exists(),
                        "{tag}: rebuild.state MUST remain on CommitErr (including self_replace!)"
                    );
                    assert!(
                        new_intent_path.exists(),
                        "{tag}: intent must remain on CommitErr"
                    );
                    assert!(old_intent_path.exists(), "{tag}: old intent must remain");
                    assert_eq!(
                        state.config.disk_replica_count(),
                        0,
                        "{tag}: failed commit must roll back added disk replica"
                    );
                    assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                    assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                    assert_eq!(final_seqno, init_seqno, "{tag}");
                    assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                    assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                }
                Outcome::StepFailed => {
                    assert!(
                        matches!(completed.terminal, JobTerminalState::Failed { .. }),
                        "{tag}: expected Failed, got {:?}",
                        completed.terminal
                    );
                    assert!(
                        crate::disk::checkpoints::read_checkpoints(&rstate_file)
                            .unwrap()
                            .is_none_or(|c| c.entries.is_empty()),
                        "{tag}: rebuild checkpoint entry must be cleaned"
                    );
                    if matches!(mode, Mode::SelfReplace) {
                        assert!(
                            old_intent_path.exists(),
                            "{tag}: pre-existing self-replace intent must not be unlinked"
                        );
                    } else {
                        assert!(
                            !new_intent_path.exists(),
                            "{tag}: new intent must be cleaned"
                        );
                        assert!(
                            old_intent_path.exists(),
                            "{tag}: old intent stays untouched"
                        );
                    }
                    assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
                    assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                    assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                    assert_eq!(final_seqno, init_seqno, "{tag}");
                    assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                    assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                }
                Outcome::Cancelled => {
                    assert_eq!(completed.terminal, JobTerminalState::Cancelled, "{tag}");
                    assert!(
                        crate::disk::checkpoints::read_checkpoints(&rstate_file)
                            .unwrap()
                            .is_none_or(|c| c.entries.is_empty()),
                        "{tag}: rebuild checkpoint entry must be cleaned"
                    );
                    if matches!(mode, Mode::SelfReplace) {
                        assert!(
                            old_intent_path.exists(),
                            "{tag}: pre-existing self-replace intent must not be unlinked"
                        );
                    } else {
                        assert!(
                            !new_intent_path.exists(),
                            "{tag}: new intent must be cleaned"
                        );
                        assert!(
                            old_intent_path.exists(),
                            "{tag}: old intent stays untouched"
                        );
                    }
                    assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
                    assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                    assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                    assert_eq!(final_seqno, init_seqno, "{tag}");
                    assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                    assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                }
            }

            // Keep `host_memfd` and `spare_memfd` alive until after reactor cleanup.
            reactor.cancel_and_drain();
            drop(host_memfd);
            drop(spare_memfd);
        }
    }
}

#[test]
fn prepare_parity_intent_rolls_back_created_file_and_preserves_preexisting_on_failure() {
    let fx = create_gpt_fixture_sized("rep_intent_p7", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let resolved = state.resolve("parity-0").unwrap();
    let dummy_spare = fx._dir.path().join("dummy_sp.img");
    make_sparse(&dummy_spare, 4 << 20);
    let spare_uring = UringDev::open(&dummy_spare, reactor.clone()).unwrap();

    let make_job = |self_replace: bool| {
        ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: dummy_spare.clone(),
                self_replace,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap()
    };

    // 1. Fresh path + post-create format error (`region_size = 0` fails `IntentLog::create`
    //    strictly AFTER `ensure_external_intent_file` creates and sizes the file):
    //    zero leaked `intent_*.img` must remain on disk.
    let fresh_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let fresh_intent_path = pool_intent_path(
        &state.boot.intent_log_dir,
        &state.boot.array_guid.to_hex(),
        &fresh_pu.to_hex(),
    );
    assert!(!fresh_intent_path.exists());
    let bad_iparams = IntentParams::new(
        *state.boot.array_guid.as_bytes(),
        *fresh_pu.as_bytes(),
        0, // invalid region_size -> passes device_len_required, fails IntentLog::create
        4,
    );
    let err1 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job(false);
        let dev = spare_uring.clone();
        async move {
            job.prepare_parity_intent(&dev, &bad_iparams, fresh_pu, None)
                .await
                .map(|_| ())
        }
    });
    assert!(
        err1.is_err(),
        "format_parity_intent with invalid params must fail"
    );
    assert!(
        !fresh_intent_path.exists(),
        "post-create_new format failure must unlink newly created {}",
        fresh_intent_path.display()
    );

    // 2. Pre-existing intent file + open failure (held flock): MUST NOT be unlinked
    //    and its contents MUST remain intact.
    let existing_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let existing_intent_path = pool_intent_path(
        &state.boot.intent_log_dir,
        &state.boot.array_guid.to_hex(),
        &existing_pu.to_hex(),
    );
    let good_iparams = IntentParams::new(
        *state.boot.array_guid.as_bytes(),
        *existing_pu.as_bytes(),
        16 << 10,
        4,
    );
    format_host_intent_file(&existing_intent_path, &good_iparams).unwrap();
    let orig_bytes = std::fs::read(&existing_intent_path).unwrap();
    let held_lock = open_exclusive_backing::<ReadWrite>(&existing_intent_path).unwrap();
    let err2 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job(false);
        let dev = spare_uring.clone();
        async move {
            job.prepare_parity_intent(&dev, &good_iparams, existing_pu, None)
                .await
                .map(|_| ())
        }
    });
    assert!(
        err2.is_err(),
        "open_exclusive_backing on flocked pre-existing intent must fail"
    );
    drop(held_lock);
    assert!(
        existing_intent_path.exists(),
        "pre-existing intent file must not be unlinked on open failure"
    );
    assert_eq!(std::fs::read(&existing_intent_path).unwrap(), orig_bytes);

    // 3. Pre-existing intent file + format failure: MUST NOT be unlinked.
    let bad_existing_iparams = IntentParams::new(
        *state.boot.array_guid.as_bytes(),
        *existing_pu.as_bytes(),
        0,
        4,
    );
    let err3 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_job(false);
        let dev = spare_uring.clone();
        async move {
            job.prepare_parity_intent(&dev, &bad_existing_iparams, existing_pu, None)
                .await
                .map(|_| ())
        }
    });
    assert!(err3.is_err(), "format failure must propagate");
    assert!(
        existing_intent_path.exists(),
        "pre-existing intent file must not be unlinked on format failure"
    );
    assert_eq!(std::fs::read(&existing_intent_path).unwrap(), orig_bytes);

    // 4. `prep_and_swap` failure after `prepare_parity_intent` (induced by placing a
    //    non-empty directory at `rebuild.state` so `persist_rebuild_state` fails):
    //    fresh spare cleans up its newly created `intent_*.img`, while pre-existing
    //    `old_intent_path` (self_replace) stays intact.
    state.core.fail_disk(DiskRef::Parity(0));
    let rstate_dir = checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
    std::fs::create_dir_all(&rstate_dir).unwrap();
    std::fs::write(rstate_dir.join("blocker"), b"x").unwrap();

    let pool_dir = state
        .boot
        .intent_log_dir
        .join(state.boot.array_guid.to_hex());
    let list_intents = || -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&pool_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
            })
            .collect();
        v.sort();
        v
    };
    let intents_before = list_intents();

    let fresh_spare = fx._dir.path().join("fresh_sp_p7.img");
    make_sparse(&fresh_spare, 4 << 20);
    let fresh_backing = open_exclusive_backing::<ReadWrite>(&fresh_spare).unwrap();
    let fresh_vt = VerifiedTarget::for_existing_member(fresh_spare.clone(), fresh_backing).unwrap();
    let fresh_job = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "parity-0".into(),
            resolved,
            spare_path_buf: fresh_spare,
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    )
    .unwrap();
    let swap_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        fresh_job.prep_and_swap(fresh_vt).await.map(|_| ())
    });
    assert!(
        swap_err.is_err(),
        "prep_and_swap must fail when rebuild.state is a non-empty directory"
    );
    assert_eq!(
        list_intents(),
        intents_before,
        "failed prep_and_swap must not leak newly created intent_*.img"
    );

    reactor.cancel_and_drain();
}

#[test]
fn replace_parity_reuses_same_spare_intent_partition_and_rejects_foreign_owner() {
    use crate::disk::gpt::{
        FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES,
        FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, generate_gpt_uuid, guid_to_gpt_bytes,
        write_gpt_layout,
    };
    use crate::disk::member_format::intent_params_with_epoch;
    use ferraid_core::intent::IntentParams;
    use ferraid_core::meta::IntentPartUuid;
    use std::os::unix::fs::FileExt;

    let fx = create_gpt_fixture_on_disk_intent("rep_same_intent", "reppool", 16 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let resolved = state.resolve("parity-0").unwrap();
    let array_guid = state.boot.array_guid;
    let spare_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let spare_meta_pu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let foreign_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let intent_uuid = IntentPartUuid::try_from(generate_guid().unwrap()).unwrap();

    let dev_len = 16u64 << 20;
    let lbs = 512u64;
    let spare_path = fx._dir.path().join("parity_with_intent.img");
    make_sparse(&spare_path, dev_len);
    let p_off = 1u64 << 20;
    let p_len = state.boot.parity_cover;
    let m_off = p_off + p_len;
    let m_len = 1u64 << 20;
    let i_off = m_off + m_len;
    let i_len = 8u64 << 20;
    let write_spare_gpt = |intent_type: [u8; 16]| {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spare_path)
            .unwrap();
        write_gpt_layout(
            &f,
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[
                GptPartition {
                    part_num: 1,
                    type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(spare_pu.as_guid()),
                    first_lba: p_off / lbs,
                    last_lba: (p_off + p_len) / lbs - 1,
                    attributes: 0,
                    name: "ferraid-parity".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(spare_meta_pu.as_guid()),
                    first_lba: m_off / lbs,
                    last_lba: (m_off + m_len) / lbs - 1,
                    attributes: 0,
                    name: "ferraid-meta".into(),
                },
                GptPartition {
                    part_num: 3,
                    type_guid: intent_type,
                    part_uuid: guid_to_gpt_bytes(intent_uuid.as_guid()),
                    first_lba: i_off / lbs,
                    last_lba: (i_off + i_len) / lbs - 1,
                    attributes: 0,
                    name: "ferraid-intent".into(),
                },
            ],
        )
        .unwrap();
        f.sync_all().unwrap();
    };
    write_spare_gpt(FERRAID_INTENT_TYPE_GUID_BYTES);

    let make_resuming_job = |target_intent: IntentPartUuid| {
        ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: spare_path.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: Some(spare_pu),
                expected_meta_uuid: Some(spare_meta_pu),
                target_intent_part_uuid: Some(target_intent),
                resuming: true,
            },
        )
        .unwrap()
    };

    // 1. Blank dedicated intent partition on the spare is reused as OnDisk via
    //    `prepare_spare_disk` + `prepare_parity_intent(..., Some(...))` with zero host file created,
    //    and `prepare_parity_intent(..., None)` fails cleanly with an internal error on OnDisk.
    let spare_uring = UringDev::open(&spare_path, reactor.clone()).unwrap();
    let good_iparams = IntentParams::new(*array_guid.as_bytes(), *spare_pu.as_bytes(), 16 << 10, 4);
    let expected_host_intent = pool_intent_path(
        &state.boot.intent_log_dir,
        &state.boot.array_guid.to_hex(),
        &spare_pu.to_hex(),
    );
    let missing_arg_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_resuming_job(intent_uuid);
        let dev = spare_uring.clone();
        let ip = good_iparams.clone();
        async move {
            job.prepare_parity_intent(&dev, &ip, spare_pu, None)
                .await
                .map(|_| ())
        }
    })
    .unwrap_err();
    assert!(
        missing_arg_err.contains("requires a prepared same-disk intent"),
        "unexpected OnDisk None error: {missing_arg_err}"
    );

    let (log, got_uuid, loc, got_path, created, _guard) =
        drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_resuming_job(intent_uuid);
            let dev = spare_uring.clone();
            let ip = good_iparams.clone();
            async move {
                job.prepare_parity_intent(
                    &dev,
                    &ip,
                    spare_pu,
                    Some((intent_uuid, i_off, i_len, true)),
                )
                .await
            }
        })
        .unwrap();
    assert_eq!(got_uuid, Some(intent_uuid));
    assert_eq!(loc, IntentLocation::OnDisk);
    assert_eq!(got_path, None);
    assert!(!created);
    assert!(!expected_host_intent.exists());
    drop(log);
    drop(spare_uring);

    // Fail parity-0 so `prep_and_swap` exercises the full `prepare_spare_disk` +
    // `prepare_parity_intent` pipeline on an `IntentPlacement::OnDisk` pool.
    state.core.fail_disk(DiskRef::Parity(0));

    // 2. Formatting that partition for a foreign parity owner fails loudly before claim.
    let slice = FileDev::open(&spare_path, true)
        .unwrap()
        .slice(i_off, i_len)
        .unwrap();
    let foreign_ip = intent_params_with_epoch(
        *array_guid.as_bytes(),
        *foreign_pu.as_bytes(),
        16 << 10,
        4,
        0,
    );
    smol::block_on(ferraid_core::intent::IntentLog::create(slice, foreign_ip)).unwrap();
    let foreign_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_resuming_job(intent_uuid);
        let vt = VerifiedTarget::for_existing_member(
            spare_path.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        )
        .unwrap();
        async move { job.prep_and_swap(vt).await.map(|_| ()) }
    })
    .unwrap_err();
    assert!(
        foreign_err.contains("is owned by parity member"),
        "unexpected foreign intent owner error: {foreign_err}"
    );

    // 3. A matching FERRAID_INTENT_TYPE_GUID partition on a *different* physical disk
    //    is rejected during replace — dedicated intent MUST reside on the spare itself.
    let cross_disk_uuid = IntentPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let other_disk = fx._dir.path().join("other_intent_disk.img");
    make_sparse(&other_disk, dev_len);
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&other_disk)
            .unwrap();
        write_gpt_layout(
            &f,
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 1,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: guid_to_gpt_bytes(cross_disk_uuid.as_guid()),
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "ferraid-intent-other".into(),
            }],
        )
        .unwrap();
        f.sync_all().unwrap();
    }
    let cross_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_resuming_job(cross_disk_uuid);
        let vt = VerifiedTarget::for_existing_member(
            spare_path.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        )
        .unwrap();
        async move { job.prep_and_swap(vt).await.map(|_| ()) }
    })
    .unwrap_err();
    assert!(
        cross_err.contains("refusing to reformat mid-rebuild"),
        "expected same-disk refusal for cross-disk intent, got: {cross_err}"
    );

    // 4. Wrong GPT type on spare P3 is rejected by `prepare_spare_disk`.
    write_spare_gpt(FERRAID_PARITY_TYPE_GUID_BYTES);
    let wrong_type_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_resuming_job(intent_uuid);
        let vt = VerifiedTarget::for_existing_member(
            spare_path.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        )
        .unwrap();
        async move { job.prep_and_swap(vt).await.map(|_| ()) }
    })
    .unwrap_err();
    assert!(
        wrong_type_err.contains("refusing to reformat mid-rebuild"),
        "expected wrong GPT type refusal, got: {wrong_type_err}"
    );

    // 5. Restoring valid GPT + blank P3 succeeds end-to-end via `prep_and_swap`
    //    reusing same-disk P3 with zero host `intent_*.img` created.
    write_spare_gpt(FERRAID_INTENT_TYPE_GUID_BYTES);
    {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&spare_path)
            .unwrap();
        let zeros = vec![0u8; 8192];
        f.write_all_at(&zeros, i_off).unwrap();
        f.sync_all().unwrap();
    }
    let (prepared, _clear_guard) = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
        let job = make_resuming_job(intent_uuid);
        let vt = VerifiedTarget::for_existing_member(
            spare_path.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        )
        .unwrap();
        async move { job.prep_and_swap(vt).await }
    })
    .unwrap();
    assert_eq!(prepared.new_intent_part_uuid, Some(intent_uuid));
    assert_eq!(prepared.intent_location, IntentLocation::OnDisk);
    assert_eq!(prepared.new_intent_path, None);
    assert!(!prepared.intent_created);
    assert!(!expected_host_intent.exists());

    reactor.cancel_and_drain();
}

#[test]
fn prep_and_swap_cleans_artifacts_on_fresh_cursor_error_and_preserves_on_resume() {
    let fx = create_gpt_fixture_sized("rep_cursor_err", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let resolved = state.resolve("parity-0").unwrap();
    let rstate_path = checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
    let pool_dir = state
        .boot
        .intent_log_dir
        .join(state.boot.array_guid.to_hex());
    let list_intents = || -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&pool_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
            })
            .collect();
        v.sort();
        v
    };
    let intents_before = list_intents();

    // Fail `parity-0` so `check_target_failed()` passes, and start an active
    // core-level rebuild on `data-0` so `replace_disk_at_cursor(Parity(0), ...)`
    // deterministically returns Err("another rebuild is in progress") AFTER
    // `prepare_spare_disk`, `prepare_parity_intent`, and `persist_rebuild_state` ran.
    state.core.fail_disk(DiskRef::Parity(0));
    state.core.fail_disk(DiskRef::Data(0));
    let d0_dummy_path = fx._dir.path().join("d0_blocking_rebuild.img");
    make_sparse(&d0_dummy_path, state.boot.vdevs[0].size_bytes);
    let d0_dummy_dev = MeteredUringDev::with_telemetry(
        UringDev::open(&d0_dummy_path, reactor.clone())
            .unwrap()
            .slice(0, state.boot.vdevs[0].size_bytes)
            .unwrap(),
        Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
        IoClass::Data,
    );
    state
        .core
        .replace_data_disk(0, d0_dummy_dev)
        .expect("blocking core rebuild on data-0 must start");

    let spare_fresh = fx._dir.path().join("fresh_cursor_err.img");
    make_sparse(&spare_fresh, 4 << 20);
    let vt_fresh = VerifiedTarget::for_existing_member(
        spare_fresh.clone(),
        open_exclusive_backing::<ReadWrite>(&spare_fresh).unwrap(),
    )
    .unwrap();
    let fresh_job = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "parity-0".into(),
            resolved,
            spare_path_buf: spare_fresh.clone(),
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: false,
        },
    )
    .unwrap();
    let err_fresh = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        fresh_job.prep_and_swap(vt_fresh).await.map(|_| ())
    })
    .unwrap_err();
    assert!(
        err_fresh.contains("another rebuild or parity sync is in progress"),
        "unexpected non-resuming cursor error: {err_fresh}"
    );
    assert!(
        find_member_gpt_layout(&spare_fresh).unwrap().is_some(),
        "prepare_spare_disk must have run before replace_disk_at_cursor failed"
    );
    assert!(
        crate::disk::checkpoints::read_checkpoints(&rstate_path)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty()),
        "non-resuming replace_disk_at_cursor error must clean rebuild checkpoint entry"
    );
    assert_eq!(
        list_intents(),
        intents_before,
        "non-resuming replace_disk_at_cursor error must clean newly created intent_*.img"
    );

    // Resuming path: pre-create a valid `rebuild.state` and host intent for a spare GPT
    // and verify `replace_disk_at_cursor` failure PRESERVES both artifacts.
    let spare_res = fx._dir.path().join("resume_cursor_err.img");
    make_sparse(&spare_res, 4 << 20);
    let (res_part_uuid, res_meta_uuid) = {
        let b = open_exclusive_backing::<ReadWrite>(&spare_res).unwrap();
        let has_c = state.config.current().0.config_placement.has_disk_config();
        let plan = plan_gpt_member(
            &spare_res,
            b.as_backing_ref(),
            MemberRole::Parity,
            has_c,
            false,
            "reppool",
        )
        .unwrap();
        let fmt = commit_gpt_member(&spare_res, &b, &plan).unwrap();
        (fmt.part_uuid, fmt.meta_part_uuid)
    };
    let res_intent_path = pool_intent_path(
        &state.boot.intent_log_dir,
        &state.boot.array_guid.to_hex(),
        &res_part_uuid.to_hex(),
    );
    let res_iparams = ferraid_core::intent::IntentParams::new(
        *state.boot.array_guid.as_bytes(),
        *res_part_uuid.as_bytes(),
        state.core.layout().region_size(),
        (state.core.parity_cover() + state.core.layout().region_size() - 1)
            / state.core.layout().region_size(),
    );
    format_host_intent_file(&res_intent_path, &res_iparams).unwrap();
    let st = TaskCheckpoints::single(
        PoolGuid::try_from(state.boot.array_guid).unwrap(),
        TaskCheckpoint {
            task_kind: TaskKind::ReplaceParity,
            clean_pause: false,
            phase: 0,
            old_part_uuid: PayloadPartUuid::try_from(resolved.1).unwrap(),
            new_part_uuid: res_part_uuid,
            new_meta_part_uuid: res_meta_uuid,
            new_intent_part_uuid: None,
            cursor_bytes: 0,
            parity_epoch: 0,
        },
    );
    write_checkpoints(&rstate_path, &st).unwrap();
    let vt_res = VerifiedTarget::for_existing_member(
        spare_res.clone(),
        open_exclusive_backing::<ReadWrite>(&spare_res).unwrap(),
    )
    .unwrap();
    let res_job = ReplaceJob::new(
        Rc::clone(&state),
        ReplaceParams {
            disk: "parity-0".into(),
            resolved,
            spare_path_buf: spare_res.clone(),
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: Some(res_part_uuid),
            expected_meta_uuid: res_meta_uuid,
            target_intent_part_uuid: None,
            resuming: true,
        },
    )
    .unwrap();
    let err_res = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        res_job.prep_and_swap(vt_res).await.map(|_| ())
    })
    .unwrap_err();
    assert!(
        err_res.contains("another rebuild or parity sync is in progress"),
        "unexpected resuming cursor error: {err_res}"
    );
    assert!(
        find_member_gpt_layout(&spare_res).unwrap().is_some(),
        "resuming spare GPT must remain intact"
    );
    assert!(
        rstate_path.exists(),
        "resuming replace_disk_at_cursor error must preserve rebuild.state"
    );
    assert!(
        res_intent_path.exists(),
        "resuming replace_disk_at_cursor error must preserve existing intent_*.img"
    );

    reactor.cancel_and_drain();
}

#[test]
fn replace_parity_with_larger_spare_updates_usable_bytes_and_preserves_data_size() {
    let fx = create_gpt_fixture_sized("rep_cap_upgrade", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
    let initial_cover = state.boot.parity_cover;
    assert_eq!(initial_cover, 1 << 20);

    let run_replace = |state: &Rc<CoordState>,
                       exe: &Rc<smol::LocalExecutor<'static>>,
                       reactor: &UringReactor,
                       channel: &Arc<DoorbellChannel<CoordMsg>>,
                       doorbell_buf: &mut Box<u64>,
                       disk: &str,
                       spare_path: PathBuf,
                       expected_payload_uuid: Option<PayloadPartUuid>,
                       expected_meta_uuid: Option<MetaPartUuid>,
                       resuming: bool| {
        let resolved = state.resolve(disk).unwrap();
        let role = resolved.2;
        let op_kind = match role {
            MemberRole::Data => OpKind::Rebuild,
            MemberRole::Parity => OpKind::SyncParity,
        };
        let backing = open_exclusive_backing::<ReadWrite>(&spare_path).unwrap();
        let target = VerifiedTarget::for_existing_member(spare_path.clone(), backing).unwrap();
        assert!(state.claim_replace_slot(role).is_ok());
        let job = ReplaceJob::new(
            Rc::clone(state),
            ReplaceParams {
                disk: disk.into(),
                resolved,
                spare_path_buf: spare_path,
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid,
                expected_meta_uuid,
                target_intent_part_uuid: None,
                resuming,
            },
        )
        .unwrap();
        let (acc_tx, acc_rx) = mpsc::channel();
        exe.spawn(async move {
            job.run(target, move |r| {
                let _ = acc_tx.send(r);
            })
            .await;
        })
        .detach();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut accepted = false;
        loop {
            assert!(Instant::now() < deadline, "replace {disk} timed out");
            while exe.try_tick() {}
            if !accepted && let Ok(res) = acc_rx.try_recv() {
                res.unwrap_or_else(|e| panic!("replace {disk} rejected: {e}"));
                accepted = true;
            }
            if accepted && !state.replace_job_slot(role).running() {
                break;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut **doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
        while exe.try_tick() {}
        let completed = state
            .peek
            .array_status()
            .last_job(op_kind)
            .cloned()
            .expect("completed replace job");
        assert_eq!(completed.terminal, JobTerminalState::Succeeded);
    };

    // 1. Replace failed parity-0 (1 MiB usable) with an 8 MiB fresh spare (5 MiB usable).
    state.core.fail_disk(DiskRef::Parity(0));
    let bigger_parity = fx._dir.path().join("p0_bigger.img");
    make_sparse(&bigger_parity, 8 << 20);
    run_replace(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "parity-0",
        bigger_parity.clone(),
        None,
        None,
        false,
    );

    let sp_layout = find_member_gpt_layout(&bigger_parity)
        .unwrap()
        .expect("bigger parity GPT layout");
    assert_eq!(sp_layout.payload_len, 5 << 20);
    let (doc_after_p, _) = state.config.current();
    doc_after_p
        .validate()
        .expect("upgraded parity meta must validate");
    let p0_meta = doc_after_p
        .members_of(MemberRole::Parity)
        .next()
        .expect("parity-0");
    assert_eq!(p0_meta.part_uuid, sp_layout.payload_part_uuid);
    assert_eq!(p0_meta.usable_bytes, 5 << 20);
    assert!(p0_meta.usable_bytes > initial_cover);

    // 2. Replacing failed parity-0 with a reused GPT carrying a 512-ragged
    //    payload `(6 MiB + 512 B)` on a 4096-aligned pool commits `6 MiB`
    //    (aligned down to `io_align`, never invalidating `ArrayMeta::validate`).
    {
        use crate::disk::gpt::{
            FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
            generate_gpt_uuid, guid_to_gpt_bytes, write_gpt_layout,
        };

        state.core.fail_disk(DiskRef::Parity(0));
        let ragged_parity = fx._dir.path().join("p0_ragged.img");
        let dev_len = 10u64 << 20;
        let lbs = 512u64;
        make_sparse(&ragged_parity, dev_len);
        let ragged_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let ragged_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let p_off = 1u64 << 20;
        let p_len = (6u64 << 20) + 512;
        let m_off = 8u64 << 20;
        let m_len = 1u64 << 20;
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&ragged_parity)
                .unwrap();
            write_gpt_layout(
                &f,
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &[
                    GptPartition {
                        part_num: 1,
                        type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(ragged_pu.as_guid()),
                        first_lba: p_off / lbs,
                        last_lba: (p_off + p_len) / lbs - 1,
                        attributes: 0,
                        name: "ferraid-parity".into(),
                    },
                    GptPartition {
                        part_num: 2,
                        type_guid: FERRAID_META_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(ragged_mu.as_guid()),
                        first_lba: m_off / lbs,
                        last_lba: (m_off + m_len) / lbs - 1,
                        attributes: 0,
                        name: "ferraid-meta".into(),
                    },
                ],
            )
            .unwrap();
            f.sync_all().unwrap();
        }
        run_replace(
            &state,
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "parity-0",
            ragged_parity.clone(),
            Some(ragged_pu),
            Some(ragged_mu),
            true,
        );
        let (doc_ragged, _) = state.config.current();
        doc_ragged
            .validate()
            .expect("aligned ragged parity meta must validate");
        let p0_ragged = doc_ragged
            .members_of(MemberRole::Parity)
            .next()
            .expect("parity-0");
        assert_eq!(p0_ragged.part_uuid, ragged_pu);
        assert_eq!(p0_ragged.usable_bytes, 6 << 20);
    }

    // 3. Replacing failed data-0 (1 MiB usable) with an 8 MiB spare MUST
    //    keep `data-0.usable_bytes == 1 MiB` (live vdev size invariant).
    state.core.fail_disk(DiskRef::Data(0));
    let bigger_data = fx._dir.path().join("d0_bigger.img");
    make_sparse(&bigger_data, 8 << 20);
    run_replace(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "data-0",
        bigger_data,
        None,
        None,
        false,
    );
    let (doc_after_d, _) = state.config.current();
    doc_after_d
        .validate()
        .expect("data replace meta must validate");
    let d0_meta = doc_after_d
        .members_of(MemberRole::Data)
        .next()
        .expect("data-0");
    assert_eq!(d0_meta.usable_bytes, initial_cover);

    reactor.cancel_and_drain();
}

#[test]
fn replace_job_failed_spare_flush_holds_flushed_cursor_across_pause_resume_and_shutdown() {
    use crate::disk::checkpoints::read_checkpoints;
    use std::os::fd::FromRawFd;

    let fx = create_gpt_fixture_sized("rep_flush_hold", "reppool", 4 << 20, 16 << 10);
    let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);

    state.core.fail_disk(DiskRef::Data(0));
    let (doc, _) = state.config.current();
    let old_d0 = doc.members_of(MemberRole::Data).next().unwrap().clone();
    let spare_path = fx._dir.path().join("d0_spare_flush_test.img");
    let spare_len = state.boot.vdevs[0].size_bytes;
    make_sparse(&spare_path, spare_len);
    let good_dev = UringDev::from_exclusive(
        open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        reactor.clone(),
    );

    // Open a regular file through `open_exclusive_backing`, then atomically
    // `dup2` an eventfd onto its fd so `io_uring` `fdatasync` fails with
    // EINVAL while `File::drop` still owns and closes the fd cleanly.
    let bad_path = fx._dir.path().join("bad_flush_backing.img");
    make_sparse(&bad_path, 4096);
    let bad_backing = open_exclusive_backing::<ReadWrite>(&bad_path).unwrap();
    let bad_raw_fd = bad_backing.as_file().as_raw_fd();
    let bad_dev = UringDev::from_exclusive(bad_backing, reactor.clone());
    let raw_efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    assert!(raw_efd >= 0, "eventfd creation failed");
    let _efd_owner = unsafe { OwnedFd::from_raw_fd(raw_efd) };
    assert_eq!(
        unsafe { libc::dup3(raw_efd, bad_raw_fd, libc::O_CLOEXEC) },
        bad_raw_fd,
        "dup3 onto bad_dev fd failed"
    );

    let new_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let job = Rc::new(
        ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved: (
                    DiskRef::Data(0),
                    old_d0.part_uuid.as_guid(),
                    MemberRole::Data,
                ),
                spare_path_buf: spare_path,
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap(),
    );
    let member_dev = job.metered_payload(&good_dev, 0, spare_len).unwrap();
    state
        .core
        .replace_data_disk_at_cursor(0, member_dev, 0)
        .unwrap();

    let mk_prepared = |dev: UringDev| PreparedSpare {
        dev,
        fanout_meta: None,
        new_intent_part_uuid: None,
        intent_location: IntentLocation::External,
        new_intent_path: None,
        intent_created: false,
        new_part_uuid: new_pu,
        new_meta_part_uuid: None,
        new_payload_len: spare_len,
    };

    let mut pump_until = |cond: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out pumping coordinator");
            while exe.try_tick() {}
            if cond() {
                break;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut *doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
    };

    let read_entry = || {
        read_checkpoints(&job.state.checkpoints_file())
            .unwrap()
            .expect("checkpoints.state present")
            .entries
            .into_iter()
            .find(|e| e.old_part_uuid == old_d0.part_uuid)
            .expect("data-0 checkpoint entry")
    };

    // 1. Seed initial durable checkpoint at 0; failed periodic flush must hold 0.
    let t_init = {
        let job_c = Rc::clone(&job);
        let good_p = mk_prepared(good_dev.clone());
        let bad_p = mk_prepared(bad_dev.clone());
        exe.spawn(async move {
            assert!(job_c.write_checkpoint(&good_p, 0, false).await);
            assert!(
                !job_c
                    .flush_and_checkpoint(&bad_p, 256 << 10, false)
                    .await
                    .persisted_all_targets
            );
        })
    };
    pump_until(&|| t_init.is_finished());
    assert_eq!(job.flushed_cursor.get(), 0);
    assert_eq!(read_entry().cursor_bytes, 0);

    // 2. Drive `drive_rebuild` with failing spare flush gated via `TestRebuildGate`:
    //    request Pause while step 1 is in-flight so `after_step` executes
    //    `CheckpointAction::Pause` deterministically, then trigger shutdown.
    assert!(state.jobs.try_begin(&state.jobs.rebuild).is_some());
    state.jobs.rebuild.set_test_step_gate(Some((
        TestRebuildGate::new_with_steps(1),
        channel.doorbell(),
    )));
    let outcome_slot: Rc<RefCell<Option<StepJobOutcome<ReplaceReport>>>> =
        Rc::new(RefCell::new(None));
    let drive_bad = {
        let job_c = Rc::clone(&job);
        let bad_p = mk_prepared(bad_dev.clone());
        let out_c = Rc::clone(&outcome_slot);
        exe.spawn(async move {
            *out_c.borrow_mut() = Some(job_c.drive_rebuild(&bad_p).await);
        })
    };

    while exe.try_tick() {}
    let ver_before_pause = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.rebuild.request_pause());
    pump_until(&|| state.peek.snapshot().snapshot_version > ver_before_pause);
    assert!(!drive_bad.is_finished());
    assert_eq!(
        job.flushed_cursor.get(),
        0,
        "failed spare flush on pause must hold flushed_cursor"
    );
    let e_pause = read_entry();
    assert_eq!(e_pause.cursor_bytes, 0);
    assert!(!e_pause.clean_pause);

    state.shutdown_flag.set(true);
    state.jobs.wake_all_for_shutdown();
    pump_until(&|| drive_bad.is_finished());
    let interrupted_cursor = match outcome_slot.borrow_mut().take().unwrap() {
        StepJobOutcome::Interrupted(Some(r)) => r.cursor(),
        other => panic!("expected Interrupted(Some(_)), got {other:?}"),
    };
    assert!(interrupted_cursor >= (256 << 10));

    // Shutdown checkpoint with failing spare flush STILL holds `flushed_cursor == 0`.
    let t_sd = {
        let job_c = Rc::clone(&job);
        let bad_p = mk_prepared(bad_dev);
        exe.spawn(async move {
            let res = job_c
                .flush_and_checkpoint(&bad_p, interrupted_cursor, true)
                .await;
            assert!(!res.persisted_all_targets);
            assert_eq!(res.cadence_cursor, 0);
            assert!(!res.wrote_clean_pause);
        })
    };
    pump_until(&|| t_sd.is_finished());
    let e_sd = read_entry();
    assert_eq!(e_sd.cursor_bytes, 0);
    assert!(!e_sd.clean_pause);

    // 3. Healthy spare clean-pause sets `clean_pause = true` and advances
    //    `flushed_cursor`; resuming (`take_resumed_from_pause`) writes
    //    `flushed_cursor.get()` (not live `last_cursor`) with `clean_pause = false`.
    state.shutdown_flag.set(false);
    assert!(state.jobs.rebuild.request_resume());
    state.jobs.rebuild.set_test_step_gate(Some((
        TestRebuildGate::new_with_steps(1),
        channel.doorbell(),
    )));
    let drive_good = {
        let job_c = Rc::clone(&job);
        let good_p = mk_prepared(good_dev);
        let out_c = Rc::clone(&outcome_slot);
        exe.spawn(async move {
            *out_c.borrow_mut() = Some(job_c.drive_rebuild(&good_p).await);
        })
    };
    while exe.try_tick() {}
    assert!(state.jobs.rebuild.request_pause());
    pump_until(&|| read_entry().clean_pause);
    let paused_cursor = state.core.data_rebuild_report().unwrap().progress.cursor;
    assert!(paused_cursor > interrupted_cursor);
    assert_eq!(job.flushed_cursor.get(), paused_cursor);
    assert_eq!(read_entry().cursor_bytes, paused_cursor);

    // Pin `flushed_cursor` to a strictly smaller sentinel and gate to 1 step
    // before resuming: proves `take_resumed_from_pause()` writes `flushed_cursor`.
    let sentinel_flushed = 64u64 << 10;
    assert!(sentinel_flushed < paused_cursor);
    job.flushed_cursor.set(sentinel_flushed);
    state.jobs.rebuild.set_test_step_gate(Some((
        TestRebuildGate::new_with_steps(1),
        channel.doorbell(),
    )));
    assert!(state.jobs.rebuild.request_resume());
    pump_until(&|| !read_entry().clean_pause);
    assert_eq!(read_entry().cursor_bytes, sentinel_flushed);

    state.shutdown_flag.set(true);
    state.jobs.wake_all_for_shutdown();
    pump_until(&|| drive_good.is_finished());

    state.jobs.rebuild.abort();
    reactor.cancel_and_drain();
}

#[test]
fn job_lifecycle_events_emit_guid_for_single_target_and_none_for_multi_target() {
    use ferraid_core::array::{ClearReport, ScrubReport};
    use ferraid_proto::rpc::JobAction;
    use ferraid_proto::status::EventKind;

    let fx = create_gpt_fixture_sized("rep_events", "reppool", 4 << 20, 16 << 10);
    let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);

    let g1 = Guid([0xA1; 16]);
    let g2 = Guid([0xB2; 16]);
    let g_new = Guid([0xC3; 16]);
    let prog = |kind| Progress {
        kind,
        unit: OpUnit::Bytes,
        cursor: 0,
        total: 4096,
        done: true,
    };
    let clear_rep = ClearReport {
        progress: prog(OpKind::Clear),
        active_disks: 0,
        promoted_disks: 1,
        failed_disks: 0,
    };
    let sync_rep = ParitySyncReport {
        progress: prog(OpKind::SyncParity),
        read_errors: 0,
        active_disks: 0,
        promoted_disks: 1,
        failed_disks: 0,
        active_slot_mask: 0,
    };
    let rebuild_rep = DataRebuildReport {
        target: DiskRef::Data(0),
        progress: prog(OpKind::Rebuild),
        read_errors: 0,
    };
    let scrub_rep = ScrubReport {
        progress: prog(OpKind::Scrub),
        clean_bytes: 4096,
        repaired_bytes: 0,
        repaired_parity: 0,
        aborted: false,
        repairs: Default::default(),
    };

    let mut cursor = state.peek.events(None, None).1;
    let mut check_lifecycle = |op: OpKind,
                               job: &crate::coordinator::jobs::BackgroundJob,
                               target: Option<JobTarget>,
                               initial: LiveJobSnapshot,
                               outcome: JobOutcome,
                               expected_disk: Option<&str>,
                               expected_start_guid: Option<Guid>,
                               expected_finish_guid: Option<Guid>| {
        assert!(state.jobs.try_begin(job).is_some());
        state.publish_job_started(job, target, initial);
        state
            .jobs
            .apply_control(op, JobAction::Pause, &state.peek)
            .unwrap();
        state
            .jobs
            .apply_control(op, JobAction::Resume, &state.peek)
            .unwrap();
        let done = job.complete(outcome, JobTerminalState::Succeeded);
        state.finish_job(job, done);

        let (ev, latest, _) = state.peek.events(Some(cursor), None);
        cursor = latest;
        let kinds: Vec<_> = ev.into_iter().map(|e| e.kind).collect();
        let disk = expected_disk.map(str::to_string);
        assert_eq!(
            kinds,
            vec![
                EventKind::JobStarted {
                    op,
                    disk: disk.clone(),
                    guid: expected_start_guid,
                },
                EventKind::JobPaused {
                    op,
                    disk: disk.clone(),
                    guid: expected_start_guid,
                },
                EventKind::JobResumed {
                    op,
                    disk: disk.clone(),
                    guid: expected_start_guid,
                },
                EventKind::JobFinished {
                    op,
                    disk,
                    guid: expected_finish_guid,
                    error: None,
                    aborted: false,
                },
            ]
        );
    };

    // Single-target & multi-target Clear (including 1-disk Clear JobFinished guid).
    check_lifecycle(
        OpKind::Clear,
        &state.jobs.clear,
        Some(JobTarget {
            disk: "data-2".into(),
            guid: Some(g1),
        }),
        LiveJobSnapshot::Clear(clear_rep),
        JobOutcome::Clear {
            disks: "data-2".into(),
            report: clear_rep,
        },
        Some("data-2"),
        Some(g1),
        Some(g1),
    );
    check_lifecycle(
        OpKind::Clear,
        &state.jobs.clear,
        Some(JobTarget {
            disk: "data-2,data-3".into(),
            guid: None,
        }),
        LiveJobSnapshot::Clear(clear_rep),
        JobOutcome::Clear {
            disks: "data-2,data-3".into(),
            report: clear_rep,
        },
        Some("data-2,data-3"),
        None,
        None,
    );

    // Single-target & multi-target SyncParity (newly added).
    for (disk, guid) in [("parity-1", Some(g2)), ("parity-1,parity-2", None)] {
        check_lifecycle(
            OpKind::SyncParity,
            &state.jobs.sync_parity,
            Some(JobTarget {
                disk: disk.into(),
                guid,
            }),
            LiveJobSnapshot::SyncParity(sync_rep),
            JobOutcome::SyncParity {
                disks: disk.into(),
                guid: None,
                dev_path: None,
                report: sync_rep,
            },
            Some(disk),
            guid,
            guid,
        );
    }

    // Parity replacement emits `new_part_guid` override on Succeeded.
    check_lifecycle(
        OpKind::SyncParity,
        &state.jobs.sync_parity,
        Some(JobTarget {
            disk: "parity-0".into(),
            guid: Some(g1),
        }),
        LiveJobSnapshot::SyncParity(sync_rep),
        JobOutcome::SyncParity {
            disks: "parity-0".into(),
            guid: Some(g_new),
            dev_path: Some("/dev/spare-p".into()),
            report: sync_rep,
        },
        Some("parity-0"),
        Some(g1),
        Some(g_new),
    );

    // Rebuild preserves `new_part_guid` override on Succeeded.
    check_lifecycle(
        OpKind::Rebuild,
        &state.jobs.rebuild,
        Some(JobTarget {
            disk: "data-0".into(),
            guid: Some(g1),
        }),
        LiveJobSnapshot::Rebuild(rebuild_rep),
        JobOutcome::Rebuild {
            disk: "data-0".into(),
            guid: Some(g_new),
            dev_path: "/dev/spare".into(),
            report: rebuild_rep,
        },
        Some("data-0"),
        Some(g1),
        Some(g_new),
    );

    // Diskless Scrub emits `disk: None, guid: None`.
    check_lifecycle(
        OpKind::Scrub,
        &state.jobs.scrub,
        None,
        LiveJobSnapshot::Scrub(scrub_rep.clone()),
        JobOutcome::Scrub { report: scrub_rep },
        None,
        None,
        None,
    );

    reactor.cancel_and_drain();
}

#[test]
fn sync_parity_cancel_allowed_for_replacement_and_rejected_for_newly_added() {
    use ferraid_proto::rpc::{JobAction, RpcErrorCode};

    let fx = create_gpt_fixture_sized("rep_cancel_sync", "reppool", 4 << 20, 16 << 10);
    let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);
    let sync_rep = ParitySyncReport {
        progress: Progress {
            kind: OpKind::SyncParity,
            unit: OpUnit::Bytes,
            cursor: 0,
            total: 4096,
            done: false,
        },
        read_errors: 0,
        active_disks: 1,
        promoted_disks: 0,
        failed_disks: 0,
        active_slot_mask: 1,
    };

    // 1. Parity replacement claims `jobs.sync_parity` with `cancellable = true`.
    assert!(state.claim_replace_slot(MemberRole::Parity).is_ok());
    state.publish_job_started(
        &state.jobs.sync_parity,
        Some(JobTarget {
            disk: "parity-0".into(),
            guid: Some(Guid([0x11; 16])),
        }),
        LiveJobSnapshot::SyncParity(sync_rep),
    );
    let active = state
        .jobs
        .sync_parity
        .op_progress(state.boot.region_size)
        .expect("active parity replace progress");
    assert!(active.cancellable);
    // Mutual exclusion blocks concurrent data rebuild while parity replace runs.
    assert!(state.claim_replace_slot(MemberRole::Data).is_err());
    // Cancel succeeds on parity replacement.
    assert!(
        state
            .jobs
            .apply_control(OpKind::SyncParity, JobAction::Cancel, &state.peek)
            .is_ok()
    );
    assert!(state.jobs.sync_parity.is_cancelled());
    let done = state.jobs.sync_parity.complete(
        JobOutcome::SyncParity {
            disks: "parity-0".into(),
            guid: Some(Guid([0x11; 16])),
            dev_path: Some("/dev/spare".into()),
            report: sync_rep,
        },
        JobTerminalState::Cancelled,
    );
    state.finish_job(&state.jobs.sync_parity, done);

    // 2. Subsequent newly-added parity sync resets `cancellable = false` and
    //    rejects `Cancel` with `InvalidRequest`.
    assert!(state.jobs.try_begin(&state.jobs.sync_parity).is_some());
    state.publish_job_started(
        &state.jobs.sync_parity,
        Some(JobTarget {
            disk: "parity-1".into(),
            guid: Some(Guid([0x22; 16])),
        }),
        LiveJobSnapshot::SyncParity(sync_rep),
    );
    let active_added = state
        .jobs
        .sync_parity
        .op_progress(state.boot.region_size)
        .expect("active added sync progress");
    assert!(!active_added.cancellable);
    let err = state
        .jobs
        .apply_control(OpKind::SyncParity, JobAction::Cancel, &state.peek)
        .unwrap_err();
    assert!(
        matches!(
            err,
            crate::coordinator::mailbox::CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ref message,
            } if message.contains("newly added parity")
        ),
        "expected InvalidRequest explaining newly added parity sync, got {err:?}"
    );
    state.jobs.sync_parity.abort();
    reactor.cancel_and_drain();
}

#[test]
fn replace_drive_rebuild_retries_failed_periodic_and_pause_checkpoints_and_preserves_resume_clear()
{
    use crate::coordinator::jobs::TestRebuildGate;
    use crate::disk::checkpoints::read_checkpoints;
    use std::sync::atomic::{AtomicBool, Ordering};

    let fx = create_gpt_fixture_sized("rep_cad_err", "reppool", 8 << 20, 64 << 10);
    let mut opts = StartOptions::for_pool("reppool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
    opts.rebuild_checkpoint_bytes = Some(64 << 10);
    let gate1 = TestRebuildGate::new_with_steps(1);
    opts.test_rebuild_gate = Some(gate1.clone());

    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let (state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    state.core.fail_disk(DiskRef::Data(0));
    let (doc, _) = state.config.current();
    let old_d0 = doc.members_of(MemberRole::Data).next().unwrap().clone();
    let spare_path = fx._dir.path().join("d0_cadence_spare.img");
    let spare_len = state.boot.vdevs[0].size_bytes;
    make_sparse(&spare_path, spare_len);
    let spare_dev = UringDev::from_exclusive(
        open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
        reactor.clone(),
    );

    assert!(state.claim_replace_slot(MemberRole::Data).is_ok());
    let new_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let job = Rc::new(
        ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved: (
                    DiskRef::Data(0),
                    old_d0.part_uuid.as_guid(),
                    MemberRole::Data,
                ),
                spare_path_buf: spare_path,
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap(),
    );
    let member_dev = job.metered_payload(&spare_dev, 0, spare_len).unwrap();
    state
        .core
        .replace_data_disk_at_cursor(0, member_dev, 0)
        .unwrap();
    let prepared = PreparedSpare {
        dev: spare_dev,
        fanout_meta: None,
        new_intent_part_uuid: None,
        intent_location: IntentLocation::External,
        new_intent_path: None,
        intent_created: false,
        new_part_uuid: new_pu,
        new_meta_part_uuid: None,
        new_payload_len: spare_len,
    };

    // Obstruct `checkpoints.state` with a non-empty directory so `write_checkpoint`
    // fails while `core.flush_all()` and `prepared.dev.flush()` both succeed (`clean = true`,
    // `ok = false`).
    let cp_file = job.state.checkpoints_file();
    let _ = std::fs::remove_file(&cp_file);
    std::fs::create_dir_all(cp_file.join("blocker")).unwrap();

    let job_task = {
        let job_c = Rc::clone(&job);
        exe.spawn(async move { job_c.drive_rebuild(&prepared).await })
    };

    let mut pump_until = |label: &str, cond: &dyn Fn() -> bool| {
        let timeout = Duration::from_secs(10);
        let deadline = Instant::now() + timeout;
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let db = channel.doorbell();
        let _wd = smol::spawn(async move {
            smol::Timer::after(timeout).await;
            while !done_bg.load(Ordering::Relaxed) {
                db.ring();
                smol::Timer::after(Duration::from_millis(100)).await;
            }
        });
        struct Guard(Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let _g = Guard(done);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for {label}");
            while exe.try_tick() {}
            if cond() {
                break;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut *doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
    };

    // 1. Step 1: Periodic checkpoint write fails -> `cadence.mark_attempt_failed()`.
    let ver0 = state.peek.snapshot().snapshot_version;
    pump_until("replace periodic checkpoint failure", &|| {
        state.peek.snapshot().snapshot_version > ver0
    });
    assert!(job.flushed_cursor.get() > 0);

    // 2. Step 2: Pause checkpoint write fails with `clean = true, ok = false` ->
    //    hits `if clean { cadence.mark_paused(); } cadence.mark_attempt_failed();`.
    let gate2 = TestRebuildGate::new_held();
    state
        .jobs
        .rebuild
        .set_test_step_gate(Some((gate2.clone(), channel.doorbell())));
    let ver1 = state.peek.snapshot().snapshot_version;
    gate1.release();
    while exe.try_tick() {}
    assert!(state.jobs.rebuild.request_pause());
    pump_until("replace pause checkpoint failure", &|| {
        state.peek.snapshot().snapshot_version > ver1
    });

    // 3. Remove the obstructing directory and resume: `cadence.mark_paused()` ensures
    //    `take_resumed_from_pause()` writes `clean_pause = false` before step 3!
    std::fs::remove_dir_all(&cp_file).unwrap();
    let gate3 = TestRebuildGate::new_with_steps(1);
    state
        .jobs
        .rebuild
        .set_test_step_gate(Some((gate3.clone(), channel.doorbell())));
    let ver2 = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.rebuild.request_resume());
    pump_until(
        "replace resume clears clean_pause after mark_paused",
        &|| {
            state.peek.snapshot().snapshot_version > ver2
                && read_checkpoints(&cp_file)
                    .ok()
                    .flatten()
                    .and_then(|c| {
                        c.entries
                            .into_iter()
                            .find(|e| e.old_part_uuid == old_d0.part_uuid)
                    })
                    .is_some_and(|e| !e.clean_pause)
        },
    );

    // Release gate and let rebuild complete cleanly.
    state.jobs.rebuild.set_test_step_gate(None);
    gate3.release();
    pump_until("replace drive_rebuild completes", &|| {
        job_task.is_finished()
    });
    state.jobs.rebuild.abort();
    reactor.cancel_and_drain();
}
