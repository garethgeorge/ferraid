use super::super::config::{MirrorOutcomeAction, resolve_config_update_outcome};
use super::assemble::{
    BootCheckpointMembers, BootMirrorOutcome, aligned_vdev_size_or_warn, drive_boot_mirror_op,
    generate_boot_id, resolve_boot_checkpoints_loaded,
};
use super::*;
use crate::disk::assemble::{MemberDisk, MirrorReplicaTag};
use crate::disk::checkpoints::{checkpoints_path, read_checkpoints};
use ferraid_core::checkpoints::BootCheckpointGeometry;
use ferraid_core::config_store::{ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId};

#[test]
fn aligned_vdev_size_or_warn_reports_hidden_unaligned_tail() {
    assert_eq!(
        aligned_vdev_size_or_warn("data-0", 8192, 4096),
        (8192, None)
    );

    let (exposed, warn) = aligned_vdev_size_or_warn("data-0", 8192 + 512, 4096);
    assert_eq!(exposed, 8192);
    let msg = warn.expect("unaligned tail must emit warning");
    assert!(msg.contains("data-0"), "got: {msg}");
    assert!(msg.contains("512"), "got: {msg}");
    assert!(msg.contains("8704"), "got: {msg}");
    assert!(msg.contains("8192"), "got: {msg}");
    assert!(msg.contains("4096"), "got: {msg}");
}

#[test]
fn generate_boot_id_returns_distinct_nonzero_random_values() {
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..32 {
        let id = generate_boot_id().expect("getrandom / fill_random_bytes for boot_id");
        assert_ne!(id, 0, "boot_id must never be zero");
        assert!(seen.insert(id), "random 64-bit boot_ids must not collide");
    }
}

#[test]
fn boot_waiter_covers_ready_err_disconnect_timeout_and_wake_fd() {
    // 1. wait() Ok(Ok), Ok(Err), and sender-dropped Disconnected.
    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    tx.send(Ok(RecoveryOutcome {
        was_clean: true,
        recovered_regions: 0,
    }));
    assert!(waiter.wait().unwrap().was_clean);

    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    tx.send(Err(BootError::new(
        BootPhase::Recovery,
        anyhow::anyhow!("rec fail"),
    )));
    let rec_err = waiter.wait().unwrap_err();
    let boot_err = rec_err
        .downcast_ref::<BootError>()
        .expect("expected BootError");
    assert_eq!(boot_err.phase, BootPhase::Recovery);
    assert!(
        format!("{rec_err:#}").contains("rec fail"),
        "unexpected BootError: {rec_err:#}"
    );

    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    drop(tx);
    let disc_err = waiter.wait().unwrap_err();
    let disc_boot_err = disc_err
        .downcast_ref::<BootError>()
        .expect("expected BootError on disconnect");
    assert_eq!(disc_boot_err.phase, BootPhase::Recovery);
    assert!(
        format!("{disc_err:#}").contains("coordinator died during recovery"),
        "unexpected disconnect BootError: {disc_err:#}"
    );

    // 2. wait_timeout_or_wake(): fast-path Ready & Disconnected, Timeout,
    //    poll Ready, poll Woken via pipe, bad wake_fd POLLNVAL.
    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    tx.send(Ok(RecoveryOutcome {
        was_clean: true,
        recovered_regions: 0,
    }));
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_millis(50), -1),
        BootWaitEvent::Ready(Ok(_))
    ));

    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    drop(tx);
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_millis(50), -1),
        BootWaitEvent::Ready(Err(_))
    ));

    let (_tx, waiter) = test_boot_waiter_pair().unwrap();
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_millis(20), -1),
        BootWaitEvent::Timeout
    ));

    // Pipe wake_fd triggers Woken.
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    assert_eq!(
        unsafe { libc::write(fds[1], [1u8].as_ptr() as *const libc::c_void, 1) },
        1
    );
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_secs(1), fds[0]),
        BootWaitEvent::Woken
    ));
    unsafe {
        libc::close(fds[0]);
        libc::close(fds[1]);
    }

    // Delayed sender wakes poll(2) on doorbell.
    let (tx, waiter) = test_boot_waiter_pair().unwrap();
    let bg = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        tx.send(Ok(RecoveryOutcome {
            was_clean: false,
            recovered_regions: 1,
        }));
    });
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_secs(2), -1),
        BootWaitEvent::Ready(Ok(out)) if !out.was_clean
    ));
    bg.join().unwrap();

    // Closed/bad wake_fd returns Timeout rather than looping forever.
    let (_tx, waiter) = test_boot_waiter_pair().unwrap();
    assert!(matches!(
        waiter.wait_timeout_or_wake(Duration::from_millis(20), 9999),
        BootWaitEvent::Timeout
    ));
}

#[test]
fn drive_boot_mirror_op_handles_host_eject_seqno_advance_and_fatal() {
    use crate::disk::member_format::generate_guid;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    let dir = crate::test_support::tempdir();
    let d0_cfg = dir.path().join("d0_cfg.img");
    let h0_cfg = dir.path().join("h0_cfg.img");
    let h1_cfg = dir.path().join("h1_cfg.img");
    for p in [&d0_cfg, &h0_cfg, &h1_cfg] {
        crate::test_support::make_sparse(p, ferraid_core::format::config_page::CONFIG_MIN_BYTES);
    }

    let reactor = UringReactor::new(16).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let mut driver = BootDriver {
        exe: &exe,
        reactor: &reactor,
        channel: &channel,
        doorbell_buf: &mut doorbell_buf,
    };

    let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let d0_mu = ferraid_core::meta::MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("bootmir").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4096,
                Some(d0_mu),
            ),
            MemberMeta::new_parity(p0_pu, ParityKind::P, MemberState::Ok, 4096, 0, None, None),
        ],
    };

    let open_u = |p: &std::path::Path| UringDev::open(p, reactor.clone()).unwrap();
    driver
        .drive(ConfigMirror::format(
            vec![
                (open_u(&d0_cfg), ReplicaId::Disk(d0_mu)),
                (open_u(&h0_cfg), ReplicaId::Host(0)),
                (open_u(&h1_cfg), ReplicaId::Host(1)),
            ],
            meta,
        ))
        .unwrap()
        .unwrap();
    let d0_dev = open_u(&d0_cfg);
    let h0_dev = open_u(&h0_cfg);
    let h1_dev = open_u(&h1_cfg);
    let h0_tag = h0_cfg.clone();
    let h1_tag = h1_cfg.clone();
    let (mirror, _rep) = driver
        .drive(async move {
            ConfigMirror::assemble_tagged(
                vec![
                    (
                        d0_dev,
                        ReplicaId::Disk(d0_mu),
                        MirrorReplicaTag::Disk(d0_pu),
                    ),
                    (h0_dev, ReplicaId::Host(0), MirrorReplicaTag::Host(h0_tag)),
                    (h1_dev, ReplicaId::Host(1), MirrorReplicaTag::Host(h1_tag)),
                ],
                Some(&array_guid),
            )
            .await
        })
        .unwrap()
        .unwrap();

    let dev_err = |index, id, errno, transient| {
        (
            Some(FailedReplica { index, id }),
            ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io { errno, transient }),
        )
    };

    // 0. Transient host error on Committed/Aborted keeps all replicas intact.
    let mut mirror = mirror;
    assert!(matches!(
        resolve_config_update_outcome(
            &mut mirror,
            "transient-committed",
            ConfigUpdateOutcome::Committed {
                seqno: 1,
                value: 11u32,
                durable_replicas: 2,
                failed: vec![dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true)],
            },
            |_, _| panic!("transient error must not eject"),
        ),
        Ok(MirrorOutcomeAction::Committed {
            seqno: 1,
            value: 11
        })
    ));
    assert!(
        resolve_config_update_outcome::<UringDev, u32>(
            &mut mirror,
            "transient-aborted",
            ConfigUpdateOutcome::Aborted {
                failed: vec![dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true)],
            },
            |_, _| panic!("transient error must not eject"),
        )
        .is_err()
    );
    assert_eq!(mirror.total_replicas(), 3);

    // 1. Aborted with fatal host Dev error drops h0 and succeeds on retry.
    let mut degraded: Option<String> = None;
    let mut attempts = 0usize;
    let (mirror, val) =
        drive_boot_mirror_op(&mut driver, mirror, &mut degraded, "eject-test", move |m| {
            attempts += 1;
            let a = attempts;
            async move {
                if a == 1 {
                    (
                        m,
                        BootMirrorOutcome::Update(ConfigUpdateOutcome::Aborted {
                            failed: vec![(
                                Some(FailedReplica {
                                    index: 1,
                                    id: ReplicaId::Host(0),
                                }),
                                ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                    errno: libc::EIO,
                                    transient: false,
                                }),
                            )],
                        }),
                    )
                } else {
                    (
                        m,
                        BootMirrorOutcome::Update(ConfigUpdateOutcome::Committed {
                            seqno: 2,
                            value: 42u32,
                            durable_replicas: 2,
                            failed: Vec::new(),
                        }),
                    )
                }
            }
        })
        .unwrap();
    assert_eq!(val, 42);
    assert!(
        degraded
            .as_deref()
            .is_some_and(|s| s.contains(&h0_cfg.display().to_string()))
    );

    // 2. Committed with durable_replicas >= 1 and a failed host drops h1 without retrying.
    let mut degraded2: Option<String> = None;
    let (mirror, val) = drive_boot_mirror_op(
        &mut driver,
        mirror,
        &mut degraded2,
        "committed-drop",
        move |mut m| async move {
            let seqno = m
                .update(|doc| doc.array_name = PoolName::new("bootmir2").unwrap())
                .await
                .unwrap();
            (
                m,
                BootMirrorOutcome::Update(ConfigUpdateOutcome::Committed {
                    seqno,
                    value: 7u32,
                    durable_replicas: 1,
                    failed: vec![(
                        Some(FailedReplica {
                            index: 1,
                            id: ReplicaId::Host(1),
                        }),
                        ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                            errno: libc::EIO,
                            transient: false,
                        }),
                    )],
                }),
            )
        },
    )
    .unwrap();
    assert_eq!(val, 7);
    assert!(
        degraded2
            .as_deref()
            .is_some_and(|s| s.contains(&h1_cfg.display().to_string()))
    );

    // 3. InDoubt (durable_replicas == 0) MUST fail boot fencing rather than returning Ok.
    let Err(err) = drive_boot_mirror_op(
        &mut driver,
        mirror,
        &mut degraded,
        "in-doubt-op",
        |m| async move {
            (
                m,
                BootMirrorOutcome::Update(ConfigUpdateOutcome::<u32>::InDoubt {
                    seqno: 3,
                    failed: vec![(
                        Some(FailedReplica {
                            index: 0,
                            id: ReplicaId::Disk(d0_mu),
                        }),
                        ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                            errno: libc::EIO,
                            transient: false,
                        }),
                    )],
                }),
            )
        },
    ) else {
        panic!("expected InDoubt to return Err");
    };
    assert!(err.to_string().contains("in-doubt-op"));
    assert!(err.to_string().contains("zero durable replicas"));

    // 4. roll_forward fatal error bails cleanly with op_label.
    let d0_dev2 = open_u(&d0_cfg);
    let (mirror2, _) = driver
        .drive(async move {
            ConfigMirror::assemble_tagged(
                vec![(
                    d0_dev2,
                    ReplicaId::Disk(d0_mu),
                    MirrorReplicaTag::Disk(d0_pu),
                )],
                Some(&array_guid),
            )
            .await
        })
        .unwrap()
        .unwrap();
    let Err(err) = drive_boot_mirror_op(
        &mut driver,
        mirror2,
        &mut degraded,
        "fatal-op",
        |m| async move {
            (
                m,
                BootMirrorOutcome::RollForward(Result::<u32, _>::Err((
                    None,
                    ConfigStoreError::NoValidConfig,
                ))),
            )
        },
    ) else {
        panic!("expected fatal-op error");
    };
    assert!(err.to_string().contains("fatal-op"));

    // 5. Aborted with fatal disk + transient host ejects only the dead disk and retries.
    let (d0_dev3, h0_dev3) = (open_u(&d0_cfg), open_u(&h0_cfg));
    let (mirror3, _) = driver
        .drive(async move {
            ConfigMirror::assemble_tagged(
                vec![
                    (
                        d0_dev3,
                        ReplicaId::Disk(d0_mu),
                        MirrorReplicaTag::Disk(d0_pu),
                    ),
                    (h0_dev3, ReplicaId::Host(0), MirrorReplicaTag::Host(h0_cfg)),
                ],
                Some(&array_guid),
            )
            .await
        })
        .unwrap()
        .unwrap();
    let mut degraded3: Option<String> = None;
    let mut disk_attempts = 0usize;
    let (mirror3, val3) = drive_boot_mirror_op(
        &mut driver,
        mirror3,
        &mut degraded3,
        "disk-eject-aborted",
        move |m| {
            disk_attempts += 1;
            let a = disk_attempts;
            async move {
                let out = if a == 1 {
                    ConfigUpdateOutcome::Aborted {
                        failed: vec![
                            dev_err(0, ReplicaId::Disk(d0_mu), libc::EIO, false),
                            dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true),
                        ],
                    }
                } else {
                    ConfigUpdateOutcome::Committed {
                        seqno: 3,
                        value: 99u32,
                        durable_replicas: 1,
                        failed: Vec::new(),
                    }
                };
                (m, BootMirrorOutcome::Update(out))
            }
        },
    )
    .unwrap();
    assert_eq!(val3, 99);
    assert!(degraded3.is_none());
    assert_eq!((mirror3.total_replicas(), mirror3.host_count()), (1, 1));
    reactor.cancel_and_drain();
}

fn resolve_boot_checkpoints(
    intent_dir: &std::path::Path,
    meta: &ArrayMeta,
    boot_dirty_regions: Option<&[u64]>,
    geom: BootCheckpointGeometry,
    members: &BootCheckpointMembers<'_>,
) -> Result<(
    Option<ReplaceParams>,
    Vec<ClearTargetPlan>,
    Vec<SyncParityTargetPlan>,
)> {
    let cp_path = checkpoints_path(intent_dir, &meta.array_guid.to_hex());
    let loaded = read_checkpoints(&cp_path)?;
    let r =
        resolve_boot_checkpoints_loaded(&cp_path, loaded, meta, boot_dirty_regions, geom, members)?;
    Ok((r.resume_rebuild, r.clear_data_plans, r.sync_parity_plans))
}

#[test]
fn resolve_boot_checkpoints_handles_missing_mismatch_invalid_clean_pause_clear_and_sync_parity() {
    use crate::disk::checkpoints::{checkpoints_path, read_checkpoints, write_checkpoints};
    use crate::disk::member_format::generate_guid;
    use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    let dir = crate::test_support::tempdir();
    let intent_dir = dir.path().join("intents");
    let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let other_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let sp_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid,
        array_name: PoolName::new("respool").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4096,
                None,
            ),
            MemberMeta::new_parity(p0_pu, ParityKind::P, MemberState::Ok, 4096, 0, None, None),
        ],
    };
    let cp_path = checkpoints_path(&intent_dir, &array_guid.to_hex());
    let geom = BootCheckpointGeometry {
        region_size: 16384,
        io_align: 4096,
        existing_cover: 65536,
        parity_cover: 65536,
    };
    let empty_members = BootCheckpointMembers::default();

    // 1. No checkpoints.state -> Ok((None, [], [])).
    let (rb, cl, sp) =
        resolve_boot_checkpoints(&intent_dir, &meta, None, geom, &empty_members).unwrap();
    assert!(rb.is_none() && cl.is_empty() && sp.is_empty());

    // 2. Mismatched array_guid -> unlinks checkpoints.state.
    let mut entry = TaskCheckpoint {
        task_kind: TaskKind::RebuildData,
        clean_pause: false,
        phase: 0,
        old_part_uuid: d0_pu,
        new_part_uuid: sp_pu,
        new_meta_part_uuid: None,
        new_intent_part_uuid: None,
        cursor_bytes: 0,
        parity_epoch: 0,
    };
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(other_guid, entry.clone()),
    )
    .unwrap();
    assert!(
        resolve_boot_checkpoints(&intent_dir, &meta, None, geom, &empty_members)
            .unwrap()
            .0
            .is_none()
    );
    assert!(
        read_checkpoints(&cp_path)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty())
    );

    // 3. Missing old_part_uuid -> clears checkpoints.state entries.
    entry.old_part_uuid = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, entry.clone()),
    )
    .unwrap();
    assert!(
        resolve_boot_checkpoints(&intent_dir, &meta, None, geom, &empty_members)
            .unwrap()
            .0
            .is_none()
    );
    assert!(
        read_checkpoints(&cp_path)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty())
    );

    // 4. Target member is Ok (Invalid) -> clears checkpoints.state entries.
    entry.old_part_uuid = d0_pu;
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, entry.clone()),
    )
    .unwrap();
    assert!(
        resolve_boot_checkpoints(&intent_dir, &meta, None, geom, &empty_members)
            .unwrap()
            .0
            .is_none()
    );
    assert!(
        read_checkpoints(&cp_path)
            .unwrap()
            .is_none_or(|c| c.entries.is_empty())
    );

    // 5. Failed target with missing spare candidate + clean_pause == true ->
    //    retains checkpoints.state AND flips clean_pause = false on disk!
    let mut failed_meta = meta.clone();
    failed_meta.members[0].state = MemberState::Failed;
    entry.clean_pause = true;
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, entry.clone()),
    )
    .unwrap();
    assert!(
        resolve_boot_checkpoints(&intent_dir, &failed_meta, None, geom, &empty_members)
            .unwrap()
            .0
            .is_none()
    );
    let reloaded = read_checkpoints(&cp_path)
        .unwrap()
        .expect("missing spare must keep checkpoints.state");
    assert!(
        !reloaded.entries[0].clean_pause,
        "R/W boot must flip clean_pause = false on disk before guest I/O"
    );

    // 6. self_replace (new_part_uuid == old_part_uuid) matches the already-opened
    //    Failed member in `data`/`parity` (not `resume_candidates`), setting self_replace=true.
    let mut self_entry = TaskCheckpoint {
        task_kind: TaskKind::RebuildData,
        clean_pause: false,
        phase: 0,
        old_part_uuid: d0_pu,
        new_part_uuid: d0_pu,
        new_meta_part_uuid: None,
        new_intent_part_uuid: None,
        cursor_bytes: 8192,
        parity_epoch: 0,
    };
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, self_entry.clone()),
    )
    .unwrap();
    let self_path = dir.path().join("d0.img");
    crate::test_support::make_sparse(&self_path, 4096);
    let reactor = UringReactor::new(4).unwrap();
    let self_dev = UringDev::open(&self_path, reactor.clone()).unwrap();
    let self_member = MemberDisk {
        member: failed_meta.members[0].clone(),
        path: self_path.clone(),
        dev: Some(self_dev),
        meta_dev: None,
        intent_part: None,
        payload_len: 4096,
        absent_ok: false,
    };
    let self_members = BootCheckpointMembers {
        data: std::slice::from_ref(&self_member),
        data_clearing: &[false],
        ..Default::default()
    };
    let self_plan_no_witness =
        resolve_boot_checkpoints(&intent_dir, &failed_meta, None, geom, &self_members)
            .unwrap()
            .0
            .expect("self_replace checkpoint with matching member disk must resume");
    assert!(self_plan_no_witness.self_replace);
    assert!(self_plan_no_witness.resuming);
    assert_eq!(self_plan_no_witness.resolved.1, d0_pu.as_guid());
    assert_eq!(self_plan_no_witness.expected_payload_uuid, Some(d0_pu));
    assert_eq!(
        self_plan_no_witness.start_bytes, 0,
        "unclean data rebuild without boot_dirty_regions witness must RestartFromZero"
    );
    assert!(self_plan_no_witness.recompute_regions.is_empty());
    assert_eq!(self_plan_no_witness.spare_path_buf, self_path);
    assert_eq!(
        read_checkpoints(&cp_path).unwrap().unwrap().entries[0].cursor_bytes,
        0,
        "RestartFromZero without witness must atomically rewind cursor_bytes to 0 on disk"
    );

    // Restore cursor_bytes = 8192 before exercising witness-present resume paths.
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, self_entry.clone()),
    )
    .unwrap();

    let self_plan_dirty = resolve_boot_checkpoints(
        &intent_dir,
        &failed_meta,
        Some(&[0, 1]),
        geom,
        &self_members,
    )
    .unwrap()
    .0
    .expect("self_replace checkpoint with dirty witness must recompute then resume");
    assert!(self_plan_dirty.self_replace);
    assert_eq!(self_plan_dirty.start_bytes, 8192);
    assert_eq!(self_plan_dirty.recompute_regions, vec![0]);

    let self_plan_clean =
        resolve_boot_checkpoints(&intent_dir, &failed_meta, Some(&[]), geom, &self_members)
            .unwrap()
            .0
            .expect("self_replace checkpoint with empty dirty witness must resume at cursor");
    assert!(self_plan_clean.self_replace);
    assert_eq!(self_plan_clean.start_bytes, 8192);
    assert!(self_plan_clean.recompute_regions.is_empty());

    // self_replace without the device present retains checkpoints.state.
    self_entry.cursor_bytes = 12288;
    write_checkpoints(&cp_path, &TaskCheckpoints::single(array_guid, self_entry)).unwrap();
    assert!(
        resolve_boot_checkpoints(&intent_dir, &failed_meta, None, geom, &empty_members)
            .unwrap()
            .0
            .is_none()
    );
    assert!(
        cp_path.exists(),
        "missing self_replace disk must keep checkpoints.state"
    );

    // 7. SyncParity entry with clean_pause == true resumes at cursor AND
    //    clears clean_pause = false on disk; missing checkpoint falls back to 0.
    let q_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let mut sync_meta = meta.clone();
    sync_meta.members.push(MemberMeta::new_parity(
        q_pu,
        ParityKind::Q,
        MemberState::Syncing,
        65536,
        0,
        None,
        None,
    ));
    let q_path = dir.path().join("q.img");
    crate::test_support::make_sparse(&q_path, 65536);
    let q_dev = UringDev::open(&q_path, reactor.clone()).unwrap();
    let p0_path = dir.path().join("p0.img");
    crate::test_support::make_sparse(&p0_path, 65536);
    let p0_dev = UringDev::open(&p0_path, reactor).unwrap();
    let parity_disks = vec![
        MemberDisk {
            member: sync_meta.members[1].clone(),
            path: p0_path,
            dev: Some(p0_dev),
            meta_dev: None,
            intent_part: None,
            payload_len: 65536,
            absent_ok: false,
        },
        MemberDisk {
            member: sync_meta.members[2].clone(),
            path: q_path,
            dev: Some(q_dev),
            meta_dev: None,
            intent_part: None,
            payload_len: 65536,
            absent_ok: false,
        },
    ];
    let sync_members = BootCheckpointMembers {
        parity: &parity_disks,
        parity_syncing: &[false, true],
        ..Default::default()
    };
    let sync_entry = TaskCheckpoint {
        task_kind: TaskKind::SyncParity,
        clean_pause: true,
        phase: 0,
        old_part_uuid: q_pu,
        new_part_uuid: q_pu,
        new_meta_part_uuid: None,
        new_intent_part_uuid: None,
        cursor_bytes: 32768,
        parity_epoch: 0,
    };
    write_checkpoints(&cp_path, &TaskCheckpoints::single(array_guid, sync_entry)).unwrap();
    let (_, _, plans) =
        resolve_boot_checkpoints(&intent_dir, &sync_meta, Some(&[0, 1]), geom, &sync_members)
            .unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].parity_idx, 1);
    assert_eq!(plans[0].dref(), DiskRef::Parity(1));
    assert_eq!(plans[0].start_bytes, 32768);
    assert!(plans[0].recompute_regions.is_empty());
    let after = read_checkpoints(&cp_path).unwrap().unwrap();
    assert!(
        !after.entries[0].clean_pause,
        "SyncParity clean_pause must be flipped false on R/W boot"
    );

    // RestartFromZero (parity_epoch mismatch) MUST atomically rewind
    // `cursor_bytes = 0`, `clean_pause = false`, and update `parity_epoch`
    // on disk strictly before boot recovery / guest I/O.
    let stale_epoch_entry = TaskCheckpoint {
        task_kind: TaskKind::SyncParity,
        clean_pause: true,
        phase: 0,
        old_part_uuid: q_pu,
        new_part_uuid: q_pu,
        new_meta_part_uuid: None,
        new_intent_part_uuid: None,
        cursor_bytes: 32768,
        parity_epoch: 99,
    };
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(array_guid, stale_epoch_entry),
    )
    .unwrap();
    let (_, _, reset_plans) =
        resolve_boot_checkpoints(&intent_dir, &sync_meta, Some(&[0, 1]), geom, &sync_members)
            .unwrap();
    assert_eq!(reset_plans.len(), 1);
    assert_eq!(reset_plans[0].start_bytes, 0);
    let rewound = read_checkpoints(&cp_path).unwrap().unwrap();
    assert_eq!(rewound.entries.len(), 1);
    assert_eq!(
        rewound.entries[0].cursor_bytes, 0,
        "RestartFromZero must rewind stale cursor_bytes to 0 on disk"
    );
    assert!(
        !rewound.entries[0].clean_pause,
        "RestartFromZero must clear clean_pause on disk"
    );
    assert_eq!(
        rewound.entries[0].parity_epoch, 0,
        "RestartFromZero must update persisted parity_epoch on disk"
    );

    // Missing/corrupt checkpoints.state falls back safely to start_bytes = 0.
    std::fs::write(&cp_path, b"corrupt-bytes").unwrap();
    let (_, _, fallback_plans) =
        resolve_boot_checkpoints(&intent_dir, &sync_meta, Some(&[0, 1]), geom, &sync_members)
            .unwrap();
    assert_eq!(fallback_plans.len(), 1);
    assert_eq!(fallback_plans[0].start_bytes, 0);
}

#[test]
fn resolve_rebuild_checkpoint_opts_precedence_and_validation() {
    let g = 1 << 20;
    // Explicit overrides env and clamps to min.
    assert_eq!(
        resolve_u64_opt_with_env(
            Some(2 << 20),
            FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
            Some("8388608".into()),
            DEFAULT_REBUILD_CHECKPOINT_BYTES,
            g,
        ),
        2 << 20
    );
    assert_eq!(
        resolve_u64_opt_with_env(
            Some(0),
            FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
            Some("8388608".into()),
            DEFAULT_REBUILD_CHECKPOINT_BYTES,
            g,
        ),
        g
    );
    // Env applies when explicit is None (with whitespace trimming and min clamp).
    assert_eq!(
        resolve_u64_opt_with_env(
            None,
            FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
            Some(" 4194304 \n".into()),
            DEFAULT_REBUILD_CHECKPOINT_BYTES,
            g,
        ),
        4 << 20
    );
    assert_eq!(
        resolve_u64_opt_with_env(
            None,
            FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
            Some("0".into()),
            DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
            1,
        ),
        1
    );
    // Invalid or missing env falls back to default.
    assert_eq!(
        resolve_u64_opt_with_env(
            None,
            FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
            Some("not-a-number".into()),
            DEFAULT_REBUILD_CHECKPOINT_BYTES,
            g,
        ),
        DEFAULT_REBUILD_CHECKPOINT_BYTES
    );
    assert_eq!(
        resolve_u64_opt_with_env(
            None,
            FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
            None,
            DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
            1,
        ),
        DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS
    );
}

#[test]
fn boot_roll_forward_drops_failed_host_replica_while_disk_replica_survives() {
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::disk::host_config::create_or_ensure_config_img;
    use crate::disk::member_format::generate_guid;
    use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
        MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::sync::Arc;

    let dir = crate::test_support::tempdir();
    let d0_cfg = dir.path().join("d0_rf.img");
    let h0_cfg = dir.path().join("h0_rf.img");
    create_or_ensure_config_img(&d0_cfg).unwrap();
    create_or_ensure_config_img(&h0_cfg).unwrap();

    let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
    let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let d0_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let p0_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("rfdrop").unwrap(),
        region_size: 64 << 10,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                1 << 20,
                Some(d0_mu),
            ),
            MemberMeta::new_parity(
                p0_pu,
                ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                Some(p0_mu),
                None,
            ),
        ],
    };
    smol::block_on(ConfigMirror::format(
        vec![
            (
                FileDev::open_locked(&d0_cfg).unwrap(),
                ReplicaId::Disk(d0_mu),
            ),
            (FileDev::open_locked(&h0_cfg).unwrap(), ReplicaId::Host(0)),
        ],
        meta,
    ))
    .unwrap();

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    reactor
        .arm_doorbell(
            channel.eventfd_raw(),
            &mut *doorbell_buf as *mut u64 as *mut u8,
        )
        .unwrap();
    let mut driver = BootDriver {
        exe: &exe,
        reactor: &reactor,
        channel: &channel,
        doorbell_buf: &mut doorbell_buf,
    };

    let d0_dev = UringDev::open(&d0_cfg, reactor.clone()).unwrap();
    let h0_dev = UringDev::open(&h0_cfg, reactor.clone()).unwrap();
    let h0_tag_path = h0_cfg.clone();
    let (mirror, _) = driver
        .drive(async move {
            ConfigMirror::assemble_tagged(
                vec![
                    (
                        d0_dev,
                        ReplicaId::Disk(d0_mu),
                        MirrorReplicaTag::Disk(d0_pu),
                    ),
                    (
                        h0_dev,
                        ReplicaId::Host(0),
                        MirrorReplicaTag::Host(h0_tag_path),
                    ),
                ],
                Some(&array_guid),
            )
            .await
        })
        .unwrap()
        .unwrap();
    assert_eq!(mirror.total_replicas(), 2);

    let mut degraded: Option<String> = None;
    let mut attempts = 0usize;
    let (mirror, val) = drive_boot_mirror_op(
        &mut driver,
        mirror,
        &mut degraded,
        "roll forward config",
        move |m| {
            attempts += 1;
            let a = attempts;
            async move {
                if a == 1 {
                    (
                        m,
                        BootMirrorOutcome::RollForward(Err((
                            Some(FailedReplica {
                                index: 1,
                                id: ReplicaId::Host(0),
                            }),
                            ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                errno: libc::EIO,
                                transient: false,
                            }),
                        ))),
                    )
                } else {
                    (m, BootMirrorOutcome::RollForward(Ok(123u32)))
                }
            }
        },
    )
    .unwrap();

    assert_eq!(val, 123);
    assert_eq!(mirror.total_replicas(), 1);
    assert_eq!(mirror.host_count(), 0);
    assert!(
        degraded
            .as_deref()
            .is_some_and(|s| s.contains(&h0_cfg.display().to_string())),
        "expected degraded host path in {degraded:?}"
    );
    reactor.cancel_and_drain();
}
