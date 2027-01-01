//! Deterministic host-tier coordinator state-machine fuzzer (`ChaCha8Rng`).
//!
//! Spawns real `ferraid-coord` instances (`UringReactor` + `smol::LocalExecutor`)
//! over small sparse temporary images (4 MiB data/parity, 4 KiB alignment, 16 KiB
//! region) and randomly interleaves guest I/O (checked against a byte shadow
//! oracle), `fail`, un-reconciled `core.fail_disk`, `reattach` (self-reattach),
//! `replace`, `scrub` / `verify`, `pause` / `resume` / `cancel`, and host
//! config-replica fault injection (sealed memfd symlink).

use std::fs::{self, File};
use std::os::unix::fs::symlink;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberRole, MemberState, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{ConfirmFlags, JobAction, PlanAction};
use ferraid_proto::status::{ArrayState, CompletedJob, JobOutcome, JobTerminalState};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use super::boot::StartOptions;
use super::mailbox::{CoordMsg, DoorbellChannel, ExecuteOutcome};
use super::tests::{
    build_inprocess_coord_state, create_gpt_fixture_sized, create_sealable_memfd, flush_vdev,
    read_vdev, stop_clean, write_vdev,
};
use super::{CoordHandle, spawn_with_options};
use crate::disk::checkpoints::checkpoints_path;
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::host_config::{CONFIG_IMG_FILENAME, pool_intent_path};
use crate::disk::member_format::{
    commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
    plan_gpt_member,
};
use crate::io::uring_dev::UringReactor;
use crate::test_support::{make_sparse, tempdir};

const DISK_LEN: u64 = 4 << 20;
const REGION_SIZE: u64 = 16 << 10;
const BLOCK: usize = 4096;

fn base_seed() -> u64 {
    ferraid_core::test_seed::env_seed("FERRAID_TEST_SEED").unwrap_or(0xC00D_F022_2026)
}

fn replace_op_kind(label: &str) -> OpKind {
    if label.starts_with("parity-") {
        OpKind::SyncParity
    } else {
        OpKind::Rebuild
    }
}

fn wait_job_done(handle: &CoordHandle, op: OpKind) -> Option<CompletedJob> {
    for _ in 0..3000 {
        let st = handle.status().unwrap();
        if st.op(op).is_none() {
            return st.last_job(op).cloned();
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("job {op:?} did not complete in time");
}

fn verify_shadow(handle: &CoordHandle, shadows: &[Vec<u8>; 2], checked_slots: &[usize]) {
    for &v in checked_slots {
        let (rc, bytes) = read_vdev(handle, v, 0, shadows[v].len() as u32);
        assert!(rc >= 0, "read vdev {v} failed with {rc}");
        assert_eq!(
            bytes.as_deref(),
            Some(shadows[v].as_slice()),
            "shadow mismatch vdev {v}"
        );
    }
}

fn run_one_seed(seed: u64, ops: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let fx = create_gpt_fixture_sized("coord_fuzz", "cfuzz", DISK_LEN, REGION_SIZE);
    let mut disk_paths: [PathBuf; 3] = [fx.d0.clone(), fx.d1.clone(), fx.p0.clone()];
    let labels = ["data-0", "data-1", "parity-0"];

    // Optional sealed-memfd host replica injected on half of seeds (disks still hold P2 replicas).
    let mut host_dir_for_boot = fx.pools_dir.clone();
    let mut memfd_guard = None;
    if rng.random_bool(0.5) {
        let h2 = fx._dir.path().join("pools_memfd");
        let pdir = h2.join(fx.array_guid.to_hex());
        fs::create_dir_all(&pdir).unwrap();
        let memfd = create_sealable_memfd("cfuzz-host");
        let cfg_bytes = fs::read(&fx.cfg_img).unwrap();
        let mut f = File::from(memfd.try_clone().unwrap());
        std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
        f.sync_all().unwrap();
        symlink(
            format!("/proc/self/fd/{}", memfd.as_raw_fd()),
            pdir.join(CONFIG_IMG_FILENAME),
        )
        .unwrap();
        host_dir_for_boot = h2;
        memfd_guard = Some(memfd);
    }

    let make_opts = || {
        let mut opts = StartOptions::for_pool("cfuzz");
        opts.host_config_dir = Some(host_dir_for_boot.clone());
        opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
        opts
    };

    let boot = spawn_with_options(make_opts()).unwrap();
    let _out = boot.waiter.wait().unwrap();
    let handle = boot.handle.clone();

    let shadow_len = (fx.p1_len as usize).min(64 * 1024);
    let mut shadows: [Vec<u8>; 2] = [vec![0u8; shadow_len], vec![0u8; shadow_len]];
    let mut last_seqno = handle.status().unwrap().config_seqno;
    let mut host2_sealed = false;
    let mut spare_counter = 0usize;

    for step in 0..ops {
        let st = handle.status().unwrap();
        assert!(
            st.config_seqno >= last_seqno,
            "seed {seed:#x} step {step}: config_seqno regressed {} -> {}",
            last_seqno,
            st.config_seqno
        );
        last_seqno = st.config_seqno;

        let failed_labels: Vec<String> = st
            .members
            .iter()
            .filter(|m| m.health == DiskHealth::Failed)
            .map(|m| m.label())
            .collect();
        let rebuilding = st.op(OpKind::Rebuild).is_some() || st.op(OpKind::SyncParity).is_some();

        let action = rng.random_range(0..100u8);
        match action {
            // Guest write + shadow update (40%).
            0..=39 => {
                let v = rng.random_range(0..2usize);
                let n_blocks = (shadow_len / BLOCK).max(1);
                let blk = rng.random_range(0..n_blocks);
                let fill: u8 = rng.random();
                let off = (blk * BLOCK) as u64;
                let rc = write_vdev(&handle, v, off, fill, BLOCK);
                let missing_data = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Data && m.health != DiskHealth::Healthy)
                    .count();
                let healthy_parity = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Parity && m.health == DiskHealth::Healthy)
                    .count();
                let v_is_healthy = st
                    .members
                    .iter()
                    .any(|m| m.label() == labels[v] && m.health == DiskHealth::Healthy);
                if !v_is_healthy && missing_data > healthy_parity {
                    assert!(
                        rc < 0,
                        "seed {seed:#x} step {step}: uncovered write to failed vdev {v} must fail, got {rc}"
                    );
                } else {
                    assert_eq!(
                        rc, BLOCK as i32,
                        "seed {seed:#x} step {step}: write to vdev {v} (healthy={v_is_healthy}, missing_data={missing_data}, healthy_parity={healthy_parity}) must succeed, got {rc}"
                    );
                    shadows[v][blk * BLOCK..(blk + 1) * BLOCK].fill(fill);
                }
            }
            // Guest read + shadow verification (15%).
            40..=54 => {
                if failed_labels.len() <= 1 && !rebuilding {
                    let v = rng.random_range(0..2usize);
                    let (rc, bytes) = read_vdev(&handle, v, 0, shadow_len as u32);
                    assert!(
                        rc >= 0,
                        "seed {seed:#x} step {step}: read vdev {v} failed ({rc}), failed={failed_labels:?}"
                    );
                    assert_eq!(bytes.as_deref(), Some(shadows[v].as_slice()));
                }
            }
            // Guest flush (5%).
            55..=59 => {
                let v = rng.random_range(0..2usize);
                let rc = flush_vdev(&handle, v);
                let missing_data = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Data && m.health != DiskHealth::Healthy)
                    .count();
                let healthy_parity = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Parity && m.health == DiskHealth::Healthy)
                    .count();
                let v_is_healthy = st
                    .members
                    .iter()
                    .any(|m| m.label() == labels[v] && m.health == DiskHealth::Healthy);
                if !v_is_healthy && missing_data > healthy_parity {
                    assert!(
                        rc < 0,
                        "seed {seed:#x} step {step}: uncovered flush on failed vdev {v} must fail, got {rc}"
                    );
                } else {
                    assert!(
                        rc >= 0,
                        "seed {seed:#x} step {step}: flush on vdev {v} (healthy={v_is_healthy}, missing_data={missing_data}, healthy_parity={healthy_parity}) must succeed, got {rc}"
                    );
                }
            }
            // Fail one healthy disk if array is currently healthy (8%).
            60..=67 => {
                if failed_labels.is_empty() && !rebuilding {
                    let idx = rng.random_range(0..3usize);
                    let res = handle.fail(labels[idx].into());
                    assert!(
                        res.is_ok(),
                        "seed {seed:#x} step {step}: fail {} failed: {res:?}",
                        labels[idx]
                    );
                }
            }
            // Replace or self-reattach failed disk (12%).
            68..=79 => {
                if let Some(target_label) = failed_labels.first()
                    && !rebuilding
                {
                    let idx = labels.iter().position(|&l| l == target_label).unwrap();
                    let rep_op = replace_op_kind(target_label);
                    if rng.random_bool(0.4) {
                        // Self-reattach must succeed when target is failed & idle.
                        handle.reattach(target_label.clone()).unwrap_or_else(|e| {
                            panic!(
                                "seed {seed:#x} step {step}: reattach {target_label} failed: {e}"
                            )
                        });
                        let rep = wait_job_done(&handle, rep_op).expect("reattach job report");
                        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                    } else {
                        // Replace with fresh sparse spare must succeed when target is failed & idle.
                        spare_counter += 1;
                        let spare = fx
                            ._dir
                            .path()
                            .join(format!("fuzz_sp_{seed:x}_{spare_counter}.img"));
                        make_sparse(&spare, DISK_LEN);
                        handle
                            .replace(target_label.clone(), spare.clone())
                            .unwrap_or_else(|e| {
                                panic!(
                                    "seed {seed:#x} step {step}: replace {target_label} failed: {e}"
                                )
                            });
                        // Optionally exercise pause/resume/cancel mid-flight.
                        let rep = match rng.random_range(0..4u8) {
                            1 => {
                                let _ = handle.job_control_rpc(rep_op, JobAction::Pause);
                                let _ = handle.job_control_rpc(rep_op, JobAction::Resume);
                                let rep =
                                    wait_job_done(&handle, rep_op).expect("replace job report");
                                assert!(
                                    matches!(
                                        rep.terminal,
                                        JobTerminalState::Succeeded | JobTerminalState::Cancelled
                                    ),
                                    "unexpected rebuild outcome: {rep:?}"
                                );
                                rep
                            }
                            2 => {
                                let _ = handle.job_control_rpc(rep_op, JobAction::Cancel);
                                let rep = wait_job_done(&handle, rep_op)
                                    .expect("cancel replace job report");
                                assert!(
                                    matches!(
                                        rep.terminal,
                                        JobTerminalState::Succeeded | JobTerminalState::Cancelled
                                    ),
                                    "unexpected cancel rebuild outcome: {rep:?}"
                                );
                                rep
                            }
                            _ => {
                                let rep =
                                    wait_job_done(&handle, rep_op).expect("replace job report");
                                assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                                rep
                            }
                        };
                        if rep.terminal == JobTerminalState::Succeeded {
                            disk_paths[idx] = spare;
                        }
                    }
                }
            }
            // Verify / Scrub + optional pause/resume/cancel (12%).
            80..=91 => {
                if failed_labels.is_empty() && !rebuilding {
                    let verify_only = rng.random_bool(0.5);
                    let op = if verify_only {
                        OpKind::Verify
                    } else {
                        OpKind::Scrub
                    };
                    handle.scrub_or_verify(verify_only).unwrap_or_else(|e| {
                        panic!("seed {seed:#x} step {step}: start {op:?} failed: {e}")
                    });
                    if rng.random_bool(0.35) {
                        let _ = handle.job_control_rpc(op, JobAction::Pause);
                        let _ = handle.job_control_rpc(op, JobAction::Resume);
                    }
                    let cancelled = rng.random_bool(0.25);
                    if cancelled {
                        let _ = handle.job_control_rpc(op, JobAction::Cancel);
                    }
                    let rep = wait_job_done(&handle, op).unwrap_or_else(|| {
                        panic!("seed {seed:#x} step {step}: missing {op:?} report")
                    });
                    if cancelled {
                        assert!(
                            matches!(
                                rep.terminal,
                                JobTerminalState::Succeeded | JobTerminalState::Cancelled
                            ),
                            "seed {seed:#x} step {step}: unexpected {op:?} outcome: {rep:?}"
                        );
                    } else {
                        assert_eq!(
                            rep.terminal,
                            JobTerminalState::Succeeded,
                            "seed {seed:#x} step {step}: uncancelled {op:?} must succeed: {rep:?}"
                        );
                    }
                }
            }
            // Inject sealed-memfd write fault on secondary host replica once (8%).
            _ => {
                if let Some(ref memfd) = memfd_guard
                    && !host2_sealed
                {
                    unsafe {
                        libc::fcntl(
                            memfd.as_raw_fd(),
                            libc::F_ADD_SEALS,
                            libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                        );
                    }
                    host2_sealed = true;
                }
            }
        }
    }

    // Repair any remaining failed member so final verify checks full redundancy.
    let st = handle.status().unwrap();
    for m in st.members.iter().filter(|m| m.health == DiskHealth::Failed) {
        let label = m.label();
        let idx = labels.iter().position(|&l| l == label).unwrap();
        spare_counter += 1;
        let spare = fx
            ._dir
            .path()
            .join(format!("fuzz_final_{seed:x}_{spare_counter}.img"));
        make_sparse(&spare, DISK_LEN);
        let plan = handle
            .preview_plan_rpc(PlanAction::DiskReplace {
                disk: label.clone(),
                new_dev: spare.display().to_string(),
            })
            .unwrap()
            .unwrap();
        let exec = handle
            .execute_rpc(
                PlanAction::DiskReplace {
                    disk: label.clone(),
                    new_dev: spare.display().to_string(),
                },
                plan.target_fingerprint,
                plan.config_seqno,
                ConfirmFlags::default(),
            )
            .unwrap()
            .unwrap();
        let rep_op = replace_op_kind(&label);
        assert!(matches!(
            exec,
            ExecuteOutcome::Accepted { job } if job.kind == rep_op && job.job_id >= 1
        ));
        let rep = wait_job_done(&handle, rep_op).expect("replace job report");
        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
        disk_paths[idx] = spare;
    }

    // Verify shadow + clean read-only verify + clean shutdown + reboot shadow check.
    verify_shadow(&handle, &shadows, &[0, 1]);
    handle.settle().unwrap();
    handle
        .scrub_or_verify(true)
        .unwrap_or_else(|e| panic!("seed {seed:#x}: final verify failed to start: {e}"));
    let rep = wait_job_done(&handle, OpKind::Verify).expect("verify report");
    assert_eq!(
        rep.terminal,
        JobTerminalState::Succeeded,
        "seed {seed:#x}: final verify did not succeed: {rep:?}"
    );
    match &rep.outcome {
        JobOutcome::Verify { report } => {
            assert_eq!(
                report.mismatched_bytes, 0,
                "seed {seed:#x}: parity mismatch after fuzz"
            );
        }
        other => panic!("seed {seed:#x}: expected JobOutcome::Verify, got {other:?}"),
    }
    let final_seq = handle.status().unwrap().config_seqno;
    assert!(final_seq >= last_seqno);
    stop_clean(boot);

    // Reboot using a clean host config dir (if memfd host was sealed and fell behind,
    // remove the stale symlink or re-boot from fresh host dir with surviving disks).
    let reboot_host_dir = if host2_sealed {
        let clean = fx._dir.path().join("pools_reboot");
        let pdir = clean.join(fx.array_guid.to_hex());
        fs::create_dir_all(&pdir).unwrap();
        // Copy current config from disk replica via fresh import/local path or allow_foreign.
        clean
    } else {
        host_dir_for_boot
    };
    let mut reboot_opts = StartOptions::for_pool("cfuzz");
    reboot_opts.host_config_dir = Some(reboot_host_dir);
    reboot_opts.allow_foreign = host2_sealed;
    reboot_opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
    let reboot = spawn_with_options(reboot_opts).unwrap();
    let _out2 = reboot.waiter.wait().unwrap();
    assert_eq!(reboot.handle.status().unwrap().state, ArrayState::Healthy);
    verify_shadow(&reboot.handle, &shadows, &[0, 1]);
    stop_clean(reboot);
}

#[test]
fn sim_coordinator_state_machine() {
    let master = base_seed();
    for i in 0..6u64 {
        run_one_seed(
            master.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            30,
        );
    }
}

fn pump_until<T>(
    exe: &smol::LocalExecutor<'_>,
    reactor: &UringReactor,
    channel: &DoorbellChannel<CoordMsg>,
    doorbell_buf: &mut Box<u64>,
    timeout: Duration,
    label: &str,
    mut poll: impl FnMut() -> Option<T>,
) -> T {
    let deadline = Instant::now() + timeout;
    loop {
        assert!(Instant::now() < deadline, "{label} timed out");
        while exe.try_tick() {}
        if let Some(val) = poll() {
            return val;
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

/// Regression fuzz guard for `c0f56e4`-class race: unreconciled runtime
/// `core.fail_disk` followed immediately by `DiskReattach` persists `Failed`,
/// drops the stale replica, rebuilds cleanly, and restores healthy state.
#[test]
fn coordinator_unreconciled_fail_reattach_matrix() {
    let targets = [
        ("data-0", DiskRef::Data(0)),
        ("data-1", DiskRef::Data(1)),
        ("parity-0", DiskRef::Parity(0)),
    ];
    for (label, dref) in targets {
        let fx = create_gpt_fixture_sized("coord_unrec", "unrecfuzz", DISK_LEN, REGION_SIZE);
        let mut opts = StartOptions::for_pool("unrecfuzz");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());

        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        let (_, guid, _) = state.resolve(label).unwrap();
        let pu = PayloadPartUuid::try_new(guid).unwrap();
        let (init_doc, init_seqno) = state.config.current();
        assert_eq!(state.config.disk_replica_count(), 3);
        assert!(state.config.contains_disk_replica(pu));
        assert_eq!(init_doc.member(pu).unwrap().state, MemberState::Ok);

        state.core.fail_disk(dref);
        let (done_tx, done_rx) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskReattach { disk: label.into() },
            false,
            done_tx,
        );

        let res = pump_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            Duration::from_secs(30),
            &format!("reattach {label}"),
            || done_rx.try_recv().ok(),
        );
        let rep_op = replace_op_kind(label);
        assert!(matches!(
            res,
            Ok(ExecuteOutcome::Accepted { job }) if job.kind == rep_op && job.job_id >= 1
        ));

        pump_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            Duration::from_secs(60),
            &format!("rebuild {label}"),
            || (!state.jobs.rebuild.running() && !state.jobs.sync_parity.running()).then_some(()),
        );
        while exe.try_tick() {}

        let (final_doc, final_seqno) = state.config.current();
        assert!(final_seqno >= init_seqno + 2);
        assert_eq!(state.core.disk_health(dref), Some(DiskHealth::Healthy));
        assert_eq!(final_doc.member(pu).unwrap().state, MemberState::Ok);
        assert!(state.config.contains_disk_replica(pu));
        assert_eq!(state.config.disk_replica_count(), 3);
        reactor.cancel_and_drain();
    }
}

/// Systemic total-config-commit-failure fuzz suite (`--host-only-config`
/// backed by a single sealable `memfd`): drives randomized `fail`, `replace`,
/// and `reattach` (`self_replace`) transitions into total config-commit failure
/// and verifies replica-count, `ArrayMeta`, `JobTerminalState`, shadow oracle,
/// and `rebuild.state` invariants.
#[test]
fn sim_coordinator_total_config_commit_failure() {
    let master = base_seed().wrapping_add(0x5EED_DEAD_C0DE);
    let labels = ["data-0", "data-1", "parity-0"];

    for i in 0..6u64 {
        let seed = master.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_sparse(p, DISK_LEN);
        }

        let array_guid = generate_guid().unwrap();
        let mut members = Vec::with_capacity(3);
        let has_cfg = ConfigPlacement::Host.has_disk_config();
        for (slot, path) in [&d0, &d1].iter().enumerate() {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Data,
                has_cfg,
                false,
                "cfuzzh",
            )
            .unwrap();
            let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
            members.push(MemberMeta::new_data(
                fmt.part_uuid,
                DataSlot::new(slot as u8).unwrap(),
                MemberState::Ok,
                fmt.usable_bytes,
                None,
            ));
        }
        let parity_cover = members[0].usable_bytes;
        let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
        let p_plan = plan_gpt_member(
            &p0,
            p_lock.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            false,
            "cfuzzh",
        )
        .unwrap();
        let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
        drop(p_lock);
        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *p_fmt.part_uuid.as_bytes(),
            REGION_SIZE,
            parity_cover,
            0,
        );
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
            &iparams,
        )
        .unwrap();
        members.push(MemberMeta::new_parity(
            p_fmt.part_uuid,
            ParityKind::P,
            MemberState::Ok,
            parity_cover,
            0,
            None,
            None,
        ));

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("cfuzzh").unwrap(),
            region_size: REGION_SIZE,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };

        let host_pool_dir = pools_dir.join(array_guid.to_hex());
        fs::create_dir_all(&host_pool_dir).unwrap();
        let boot_cfg_img = host_pool_dir.join(CONFIG_IMG_FILENAME);
        make_sparse(
            &boot_cfg_img,
            ferraid_core::format::config_page::CONFIG_MIN_BYTES,
        );
        smol::block_on(ConfigMirror::format(
            vec![(
                FileDev::open(&boot_cfg_img, true).unwrap(),
                ReplicaId::Host(0),
            )],
            meta,
        ))
        .unwrap();

        let mut opts = StartOptions::for_pool("cfuzzh");
        opts.host_config_dir = Some(pools_dir.clone());
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());

        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let boot_state =
            build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // Swap the single host config replica to a sealable memfd carrying the
        // identical formatted config image so sealing induces true total commit failure.
        let host_memfd = create_sealable_memfd("cfuzz-single-host");
        {
            let cfg_bytes = fs::read(&boot_cfg_img).unwrap();
            let mut f = File::from(host_memfd.try_clone().unwrap());
            std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
            f.sync_all().unwrap();
        }
        let cfg_link = dir.path().join("single_host_memfd.img");
        symlink(
            format!("/proc/self/fd/{}", host_memfd.as_raw_fd()),
            &cfg_link,
        )
        .unwrap();
        let memfd_uring = crate::io::uring_dev::UringDev::open(&cfg_link, reactor.clone()).unwrap();
        let pool_guid = PoolGuid::try_from(array_guid).unwrap();
        let tag_path = cfg_link.clone();
        let (init_doc, init_seqno) = boot_state.config.current();
        let (memfd_mirror, _) = {
            let (tx, rx) = mpsc::channel();
            exe.spawn(async move {
                let res = ConfigMirror::assemble_tagged(
                    vec![(
                        memfd_uring,
                        ReplicaId::Host(0),
                        crate::disk::assemble::MirrorReplicaTag::Host(tag_path),
                    )],
                    Some(&pool_guid),
                )
                .await
                .unwrap();
                let _ = tx.send(res);
            })
            .detach();
            pump_until(
                &exe,
                &reactor,
                &channel,
                &mut doorbell_buf,
                Duration::from_secs(15),
                "assemble memfd mirror",
                || rx.try_recv().ok(),
            )
        };
        let state = {
            let bs = Rc::try_unwrap(boot_state).ok().expect("sole Rc");
            Rc::new(super::CoordState {
                config: Rc::new(super::config::ConfigManager::new(
                    memfd_mirror,
                    None,
                    init_doc,
                    init_seqno,
                )),
                ..bs
            })
        };
        state.publish_snapshot();

        // Run initial recovery so parity is consistent before guest writes.
        {
            let st_rec = Rc::clone(&state);
            let (tx, rx) = mpsc::channel();
            exe.spawn(async move {
                let res = st_rec.core.recover().await;
                let _ = tx.send(res);
            })
            .detach();
            pump_until(
                &exe,
                &reactor,
                &channel,
                &mut doorbell_buf,
                Duration::from_secs(30),
                "initial recover",
                || rx.try_recv().ok(),
            )
            .unwrap();
        }

        let drive_fut = |exe: &Rc<smol::LocalExecutor<'static>>,
                         reactor: &UringReactor,
                         channel: &Arc<DoorbellChannel<CoordMsg>>,
                         doorbell_buf: &mut Box<u64>,
                         rx: &mpsc::Receiver<
            Result<ExecuteOutcome, super::mailbox::CoordRpcError>,
        >| {
            pump_until(
                exe,
                reactor,
                channel,
                doorbell_buf,
                Duration::from_secs(30),
                "action",
                || rx.try_recv().ok(),
            )
        };

        let do_io = |exe: &Rc<smol::LocalExecutor<'static>>,
                     reactor: &UringReactor,
                     channel: &Arc<DoorbellChannel<CoordMsg>>,
                     doorbell_buf: &mut Box<u64>,
                     state: &Rc<super::CoordState>,
                     vdev: usize,
                     op: super::mailbox::VdevOp| {
            let core = Rc::clone(&state.core);
            let (tx, rx) = mpsc::channel();
            exe.spawn(async move {
                let res = super::guest_io::handle_io(&core, vdev, op).await;
                let _ = tx.send(res);
            })
            .detach();
            pump_until(
                exe,
                reactor,
                channel,
                doorbell_buf,
                Duration::from_secs(15),
                "io",
                || rx.try_recv().ok(),
            )
        };

        let shadow_len = (parity_cover as usize).min(64 * 1024);
        let mut shadows: [Vec<u8>; 2] = [vec![0u8; shadow_len], vec![0u8; shadow_len]];
        let n_blocks = (shadow_len / BLOCK).max(1);
        for _ in 0..8 {
            let v = rng.random_range(0..2usize);
            let blk = rng.random_range(0..n_blocks);
            let fill: u8 = rng.random();
            let mut buf = ferraid_core::blockdev::AlignedBuf::new(BLOCK);
            buf.as_mut_slice().fill(fill);
            let (rc, _) = do_io(
                &exe,
                &reactor,
                &channel,
                &mut doorbell_buf,
                &state,
                v,
                super::mailbox::VdevOp::Write {
                    off: (blk * BLOCK) as u64,
                    data: buf,
                },
            );
            assert_eq!(rc, BLOCK as i32);
            shadows[v][blk * BLOCK..(blk + 1) * BLOCK].fill(fill);
        }

        let rstate_path = checkpoints_path(&pools_dir, &array_guid.to_hex());
        assert!(!rstate_path.exists());

        let target_idx = (i as usize) % labels.len();
        let target_label = labels[target_idx];
        // Deterministically exercise Mode A (i = 0, 1: both reattach and replace)
        // and Mode B (i = 2..6: all 3 roles + both reattach and replace).
        let fail_before_seal = i >= 2;
        let do_reattach = i % 2 == 0;
        let seal_host = || unsafe {
            assert_eq!(
                libc::fcntl(
                    host_memfd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                ),
                0
            );
        };

        if !fail_before_seal {
            // Mode A: Seal BEFORE `fail` -> `fail` hits total config-commit failure,
            // and subsequent `replace`/`reattach` fails cleanly in `ensure_member_failed_persisted`
            // without leaking `rebuild.state` or dropping the last host replica.
            let seq_before = state.config.current().1;
            seal_host();

            let (tx, rx) = mpsc::channel();
            state.dispatch_action(
                PlanAction::DiskFail {
                    disk: target_label.into(),
                },
                false,
                tx,
            );
            assert!(
                drive_fut(&exe, &reactor, &channel, &mut doorbell_buf, &rx).is_err(),
                "seed {seed:#x}: fail on sealed single host replica must return Err"
            );
            assert_eq!(state.config.current().1, seq_before);
            assert_eq!(state.config.disk_replica_count(), 0);
            assert_eq!(state.config.host_replica_count(), 1);
            assert!(!rstate_path.exists());

            let (tx2, rx2) = mpsc::channel();
            if do_reattach {
                state.dispatch_action(
                    PlanAction::DiskReattach {
                        disk: target_label.into(),
                    },
                    false,
                    tx2,
                );
            } else {
                let spare = dir.path().join(format!("sp_fail_{seed:x}.img"));
                make_sparse(&spare, DISK_LEN);
                state.dispatch_action(
                    PlanAction::DiskReplace {
                        disk: target_label.into(),
                        new_dev: spare.display().to_string(),
                    },
                    false,
                    tx2,
                );
            }
            assert!(drive_fut(&exe, &reactor, &channel, &mut doorbell_buf, &rx2).is_err());
            assert_eq!(state.config.current().1, seq_before);
            assert_eq!(state.config.disk_replica_count(), 0);
            assert_eq!(state.config.host_replica_count(), 1);
            assert!(
                !rstate_path.exists(),
                "seed {seed:#x}: failed ensure_member_failed_persisted must not leave rebuild.state"
            );
        } else {
            // Mode B: Persist `fail` cleanly, THEN seal host config replica so rebuild
            // completes all data/parity reconstruction and hits total config-commit failure
            // in `commit_config_adding_replica` (covering BOTH `replace` and `reattach` / `self_replace`!).
            let (tx, rx) = mpsc::channel();
            state.dispatch_action(
                PlanAction::DiskFail {
                    disk: target_label.into(),
                },
                false,
                tx,
            );
            drive_fut(&exe, &reactor, &channel, &mut doorbell_buf, &rx).unwrap();
            let seq_after_fail = state.config.current().1;
            seal_host();

            // Interleave guest I/O while degraded & config-sealed.
            for (v, shadow_v) in shadows.iter_mut().enumerate() {
                let (rc, data) = do_io(
                    &exe,
                    &reactor,
                    &channel,
                    &mut doorbell_buf,
                    &state,
                    v,
                    super::mailbox::VdevOp::Read {
                        off: 0,
                        buf: ferraid_core::blockdev::UnfilledBuf::new(shadow_len),
                    },
                );
                assert!(rc >= 0);
                assert_eq!(
                    data.unwrap().as_filled().unwrap().as_slice(),
                    shadow_v.as_slice()
                );

                let mut wbuf = ferraid_core::blockdev::AlignedBuf::new(BLOCK);
                wbuf.as_mut_slice().fill(0x5A);
                let (wrc, _) = do_io(
                    &exe,
                    &reactor,
                    &channel,
                    &mut doorbell_buf,
                    &state,
                    v,
                    super::mailbox::VdevOp::Write { off: 0, data: wbuf },
                );
                // With P=1 healthy parity covering a single failed data disk,
                // degraded writes succeed and update parity; writes to healthy
                // data disks succeed even when parity-0 is failed.
                assert_eq!(
                    wrc, BLOCK as i32,
                    "seed {seed:#x}: write to vdev {v} (target={target_label}) must succeed"
                );
                shadow_v[..BLOCK].fill(0x5A);
            }

            let (tx2, rx2) = mpsc::channel();
            if do_reattach {
                state.dispatch_action(
                    PlanAction::DiskReattach {
                        disk: target_label.into(),
                    },
                    false,
                    tx2,
                );
            } else {
                let spare = dir.path().join(format!("sp_commit_err_{seed:x}.img"));
                make_sparse(&spare, DISK_LEN);
                state.dispatch_action(
                    PlanAction::DiskReplace {
                        disk: target_label.into(),
                        new_dev: spare.display().to_string(),
                    },
                    false,
                    tx2,
                );
            }
            let rep_op = replace_op_kind(target_label);
            assert!(matches!(
                drive_fut(&exe, &reactor, &channel, &mut doorbell_buf, &rx2),
                Ok(ExecuteOutcome::Accepted { job }) if job.kind == rep_op && job.job_id >= 1
            ));

            // Drive until replace finishes.
            pump_until(
                &exe,
                &reactor,
                &channel,
                &mut doorbell_buf,
                Duration::from_secs(60),
                "replace",
                || {
                    (!state.jobs.rebuild.running() && !state.jobs.sync_parity.running())
                        .then_some(())
                },
            );
            while exe.try_tick() {}

            let st = state.peek.array_status();
            let rep = st.last_job(rep_op).expect("replace job report");
            assert!(
                matches!(
                    &rep.terminal,
                    JobTerminalState::Failed { message }
                        if message.contains("config commit failed")
                ),
                "seed {seed:#x} ({target_label}, reattach={do_reattach}): expected commit failure, got {rep:?}"
            );
            assert_eq!(
                state.config.current().1,
                seq_after_fail,
                "seed {seed:#x}: failed commit must not advance config_seqno"
            );
            assert_eq!(state.config.disk_replica_count(), 0);
            assert_eq!(
                state.config.host_replica_count(),
                1,
                "seed {seed:#x}: last host replica must never be dropped"
            );
            let m = st
                .members
                .iter()
                .find(|m| m.label() == target_label)
                .unwrap();
            assert_eq!(
                m.state,
                MemberState::Failed,
                "seed {seed:#x}: ArrayMeta state must stay Failed on commit error"
            );
            assert!(
                rstate_path.exists(),
                "seed {seed:#x} ({target_label}, reattach={do_reattach}): rebuild.state MUST remain after total config-commit failure"
            );

            // Verify shadow reads still match 100% after failed commit!
            for (v, shadow) in shadows.iter().enumerate() {
                let (rc, data) = do_io(
                    &exe,
                    &reactor,
                    &channel,
                    &mut doorbell_buf,
                    &state,
                    v,
                    super::mailbox::VdevOp::Read {
                        off: 0,
                        buf: ferraid_core::blockdev::UnfilledBuf::new(shadow_len),
                    },
                );
                assert!(rc >= 0);
                assert_eq!(
                    data.unwrap().as_filled().unwrap().as_slice(),
                    shadow.as_slice()
                );
            }
        }

        reactor.cancel_and_drain();
        drop(host_memfd);
    }
}
