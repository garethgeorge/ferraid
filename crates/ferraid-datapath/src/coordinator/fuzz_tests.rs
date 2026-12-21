//! Deterministic host-tier coordinator state-machine fuzzer (`ChaCha8Rng`).
//!
//! Spawns real `ferraid-coord` instances (`UringReactor` + `smol::LocalExecutor`)
//! over small sparse temporary images (4 MiB data/parity, 4 KiB granule, 16 KiB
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
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{MemberRole, MemberState, PayloadPartUuid};
use ferraid_proto::rpc::{ConfirmFlags, JobAction, PlanAction};
use ferraid_proto::status::{ArrayState, CompletedJob, JobTerminalState};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use super::boot::{StartOptions, assemble_core};
use super::jobs::JobRegistry;
use super::mailbox::{AuthorizedAction, CoordMsg, DoorbellChannel, ExecuteOutcome};
use super::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
use super::tests::{
    create_gpt_fixture_sized, create_sealable_memfd, flush_vdev, read_vdev, stop_clean,
    wait_rebuild_done, write_vdev,
};
use super::{CoordHandle, CoordState, config, spawn_with_options};
use crate::disk::host_config::CONFIG_IMG_FILENAME;
use crate::io::uring_dev::UringReactor;
use crate::test_support::make_sparse;

const DISK_LEN: u64 = 4 << 20;
const REGION_SIZE: u64 = 16 << 10;
const BLOCK: usize = 4096;

fn base_seed() -> u64 {
    std::env::var("FERRAID_TEST_SEED")
        .ok()
        .and_then(|s| {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).ok()
            } else {
                t.parse::<u64>().ok()
            }
        })
        .unwrap_or(0xC00D_F022_2026)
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

    // Optional sealed-memfd secondary host replica injected on half of seeds.
    let mut extra_host_dir: Option<PathBuf> = None;
    let mut memfd_guard = None;
    if rng.random_bool(0.5) {
        let h2 = fx._dir.path().join("pools_h2");
        let pdir = h2.join(fx.array_guid.to_hex());
        fs::create_dir_all(&pdir).unwrap();
        let memfd = create_sealable_memfd("cfuzz-host2");
        let cfg_bytes = fs::read(&fx.cfg_img).unwrap();
        let mut f = File::from(memfd.try_clone().unwrap());
        std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
        f.sync_all().unwrap();
        symlink(
            format!("/proc/self/fd/{}", memfd.as_raw_fd()),
            pdir.join(CONFIG_IMG_FILENAME),
        )
        .unwrap();
        extra_host_dir = Some(h2);
        memfd_guard = Some(memfd);
    }

    let make_opts = || {
        let mut opts = StartOptions::for_pool("cfuzz");
        opts.host_config_dirs = match &extra_host_dir {
            Some(h2) => vec![fx.pools_dir.clone(), h2.clone()],
            None => vec![fx.pools_dir.clone()],
        };
        opts
    };

    let boot = spawn_with_options(disk_paths.to_vec(), make_opts()).unwrap();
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
        let rebuilding = st.op(OpKind::Rebuild).is_some();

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
                let v_is_failed = st
                    .members
                    .iter()
                    .any(|m| m.label() == labels[v] && m.health == DiskHealth::Failed);
                if v_is_failed && failed_labels.len() > 1 {
                    assert!(rc < 0, "write to failed vdev {v} with >1 failed must fail");
                } else if rc >= 0 {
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
                let _ = flush_vdev(&handle, v);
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
                    if rng.random_bool(0.4) {
                        // Self-reattach.
                        if handle.reattach(target_label.clone()).is_ok() {
                            let rep = wait_rebuild_done(&handle);
                            assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                        }
                    } else {
                        // Replace with fresh sparse spare.
                        spare_counter += 1;
                        let spare = fx
                            ._dir
                            .path()
                            .join(format!("fuzz_sp_{seed:x}_{spare_counter}.img"));
                        make_sparse(&spare, DISK_LEN);
                        if handle.replace(target_label.clone(), spare.clone()).is_ok() {
                            disk_paths[idx] = spare;
                            // Optionally exercise pause/resume/cancel mid-flight.
                            match rng.random_range(0..4u8) {
                                1 => {
                                    let _ =
                                        handle.job_control_rpc(OpKind::Rebuild, JobAction::Pause);
                                    let _ =
                                        handle.job_control_rpc(OpKind::Rebuild, JobAction::Resume);
                                    let rep = wait_rebuild_done(&handle);
                                    assert!(
                                        matches!(
                                            rep.terminal,
                                            JobTerminalState::Succeeded
                                                | JobTerminalState::Cancelled
                                        ),
                                        "unexpected rebuild outcome: {rep:?}"
                                    );
                                }
                                2 => {
                                    let _ =
                                        handle.job_control_rpc(OpKind::Rebuild, JobAction::Cancel);
                                    let rep = wait_rebuild_done(&handle);
                                    assert!(
                                        matches!(
                                            rep.terminal,
                                            JobTerminalState::Succeeded
                                                | JobTerminalState::Cancelled
                                        ),
                                        "unexpected cancel rebuild outcome: {rep:?}"
                                    );
                                }
                                _ => {
                                    let rep = wait_rebuild_done(&handle);
                                    assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                                }
                            }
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
                    if handle.scrub_or_verify(verify_only).is_ok() {
                        if rng.random_bool(0.35) {
                            let _ = handle.job_control_rpc(op, JobAction::Pause);
                            let _ = handle.job_control_rpc(op, JobAction::Resume);
                        }
                        if rng.random_bool(0.25) {
                            let _ = handle.job_control_rpc(op, JobAction::Cancel);
                        }
                        let _ = wait_job_done(&handle, op);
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
        assert!(matches!(
            exec,
            ExecuteOutcome::Accepted {
                job: Some(OpKind::Rebuild)
            }
        ));
        disk_paths[idx] = spare;
        let rep = wait_rebuild_done(&handle);
        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
    }

    // Verify shadow + clean read-only verify + clean shutdown + reboot shadow check.
    verify_shadow(&handle, &shadows, &[0, 1]);
    handle.settle().unwrap();
    if handle.scrub_or_verify(true).is_ok() {
        let rep = wait_job_done(&handle, OpKind::Verify).expect("verify report");
        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
        if let ferraid_proto::status::JobOutcome::Verify { report } = &rep.outcome {
            assert_eq!(
                report.mismatched_granules, 0,
                "seed {seed:#x}: parity mismatch after fuzz"
            );
        }
    }
    let final_seq = handle.status().unwrap().config_seqno;
    assert!(final_seq >= last_seqno);
    stop_clean(boot);

    // Reboot using primary host dir + surviving disks (if host2 was sealed, it may lag).
    let mut reboot_opts = StartOptions::for_pool("cfuzz");
    reboot_opts.host_config_dirs = vec![fx.pools_dir.clone()];
    let reboot = spawn_with_options(disk_paths.to_vec(), reboot_opts).unwrap();
    let _out2 = reboot.waiter.wait().unwrap();
    assert_eq!(reboot.handle.status().unwrap().state, ArrayState::Healthy);
    verify_shadow(&reboot.handle, &shadows, &[0, 1]);
    stop_clean(reboot);
}

#[test]
fn coordinator_state_machine_fuzz() {
    let master = base_seed();
    for i in 0..6u64 {
        run_one_seed(
            master.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            30,
        );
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
        opts.host_config_dirs = vec![fx.pools_dir.clone()];

        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());

        let boot = assemble_core(
            &[fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            &opts,
            &reactor,
            &exe,
            &channel,
            &mut doorbell_buf,
        )
        .unwrap();

        let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
        let granule_size = boot.core.layout().granule_size();
        let region_size = boot.core.layout().region_size();
        let boot_host_paths = boot.config.host_paths();
        let placeholder_metadata = config::compute_metadata_status(
            boot.info.meta.config_placement,
            boot.config.disk_replica_count(),
            &boot_host_paths,
            &boot.boot_ctx.intent_log_dir,
        );
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            boot.boot_ctx.boot_id,
            boot.boot_ctx.started_at,
            &boot.info.meta,
            boot.info.seqno,
            boot.core.stats(),
            granule_size,
            region_size,
            boot.boot_ctx.parity_cover,
            placeholder_metadata,
            boot.boot_ctx.read_only,
        ));
        let transitions = TransitionTracker::new(
            ArrayState::Healthy,
            boot.core.failed_disk_count(),
            n_parity,
            boot.core.intent_degraded_count(),
        );
        let jobs = JobRegistry::new(granule_size, region_size);
        jobs.recovery.abort();
        let state = Rc::new(CoordState {
            core: boot.core,
            exe: Rc::clone(&exe),
            reactor: reactor.clone(),
            doorbell: channel.doorbell(),
            inflight: Rc::new(std::cell::Cell::new(0usize)),
            config: boot.config,
            members: std::cell::RefCell::new(boot.members),
            jobs,
            transitions,
            boot: boot.boot_ctx,
            peek,
            dev_telemetry: boot.dev_telemetry,
            shutdown_flag: Rc::new(std::cell::Cell::new(false)),
            attached_vdevs: std::cell::RefCell::new(Vec::new()),
            user_recovery_unavailable: std::cell::Cell::new(false),
        });

        let (_, guid, _) = state.resolve(label).unwrap();
        let pu = PayloadPartUuid::try_new(guid).unwrap();
        let (_, init_seqno) = state.config.current();

        state.core.fail_disk(dref);
        let (done_tx, done_rx) = mpsc::channel();
        state.dispatch_authorized_action(
            AuthorizedAction::DiskReattach { disk: label.into() },
            done_tx,
        );

        let deadline = Instant::now() + Duration::from_secs(30);
        let res = loop {
            assert!(Instant::now() < deadline, "reattach {label} timed out");
            while exe.try_tick() {}
            if let Ok(r) = done_rx.try_recv() {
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
        assert!(matches!(
            res,
            Ok(ExecuteOutcome::Accepted {
                job: Some(OpKind::Rebuild)
            })
        ));

        let rb_deadline = Instant::now() + Duration::from_secs(60);
        loop {
            assert!(Instant::now() < rb_deadline, "rebuild {label} timed out");
            while exe.try_tick() {}
            if !state.jobs.rebuild.running() {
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
        assert!(final_seqno >= init_seqno + 2);
        assert_eq!(final_doc.member(pu).unwrap().state, MemberState::Ok);
        assert!(state.config.contains_disk_replica(pu));
        assert_eq!(state.config.disk_replica_count(), 3);
        reactor.cancel_and_drain();
    }
}
