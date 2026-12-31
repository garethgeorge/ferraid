use super::*;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{FileExt, symlink};
use std::os::unix::io::{FromRawFd, OwnedFd};
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;

use crate::disk::probe::ScanConfig;
use crate::test_support::{AttachedSet, make_sparse, tempdir};

use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy, OpKind};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode};
use ferraid_proto::status::{
    CompletedJob, FailureReason, JobOutcome, JobTerminalState, MetadataStatus, PoolWarning,
};

use crate::disk::checkpoints::{checkpoints_path, read_checkpoints, write_checkpoints};
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::gpt::{
    DEFAULT_META_PARTITION_BYTES, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
    generate_gpt_uuid, write_gpt_layout,
};
use crate::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, host_config_path, pool_intent_path,
    read_verified_config_img,
};
use crate::disk::member_format::{
    commit_gpt_member, find_member_gpt_layout, format_host_intent_file, generate_guid,
    intent_params_with_epoch, open_parity_intent, plan_gpt_member,
};

fn send_io(handle: &CoordHandle, vdev: usize, op: VdevOp) -> IoReply {
    let bridge = QueueBridge::new().unwrap();
    handle.send(CoordMsg::Io {
        vdev,
        tag: 0,
        op,
        reply: bridge.clone(),
    });
    let mut counter = 0u64;
    let rc = unsafe {
        libc::read(
            bridge.eventfd_raw(),
            &mut counter as *mut u64 as *mut libc::c_void,
            8,
        )
    };
    assert_eq!(rc, 8, "QueueBridge eventfd read");
    bridge.drain().pop().expect("one IoReply")
}

pub(super) fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
    let mut buf = AlignedBuf::new(len);
    buf.as_mut_slice().fill(fill);
    send_io(handle, vdev, VdevOp::Write { off, data: buf }).result
}

pub(super) fn read_vdev(
    handle: &CoordHandle,
    vdev: usize,
    off: u64,
    len: u32,
) -> (i32, Option<Vec<u8>>) {
    let reply = send_io(
        handle,
        vdev,
        VdevOp::Read {
            off,
            buf: AlignedBuf::new(len as usize),
        },
    );
    let bytes = (reply.result >= 0)
        .then(|| reply.data.map(|b| b.as_slice().to_vec()))
        .flatten();
    (reply.result, bytes)
}

pub(super) fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
    send_io(handle, vdev, VdevOp::Flush).result
}

pub(super) fn stop_clean(boot: CoordinatorBoot) {
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

fn stop_unclean(boot: CoordinatorBoot) {
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

fn wait_job_kind_done(handle: &CoordHandle, kind: OpKind) -> CompletedJob {
    for _ in 0..6000 {
        let st = handle.status().unwrap();
        if st.op(kind).is_none()
            && let Some(last) = st.last_job(kind)
        {
            return last.clone();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("{} did not finish in time", kind.name());
}

pub(super) fn wait_rebuild_done(handle: &CoordHandle) -> CompletedJob {
    wait_job_kind_done(handle, OpKind::Rebuild)
}

pub(super) struct GptFixture {
    pub(super) _dir: TempDir,
    pub(super) pools_dir: PathBuf,
    pub(super) cfg_img: PathBuf,
    pub(super) d0: PathBuf,
    pub(super) d1: PathBuf,
    pub(super) p0: PathBuf,
    pub(super) array_guid: Guid,
    pub(super) p0_guid: Guid,
    pub(super) p1_start: u64,
    pub(super) p1_len: u64,
    pub(super) region_size: u64,
}

impl GptFixture {
    pub(super) fn scan(&self) -> ScanConfig {
        ScanConfig::only_dir(self._dir.path())
    }
}

fn create_gpt_fixture_impl(
    _tag: &str,
    name: &str,
    disk_len: u64,
    region: u64,
    parity_kinds: &[ParityKind],
) -> GptFixture {
    assert!(!parity_kinds.is_empty());
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let q0 = (parity_kinds.len() >= 2).then(|| dir.path().join("q0.img"));

    for p in [&d0, &d1, &p0] {
        make_sparse(p, disk_len);
    }
    if let Some(ref q) = q0 {
        make_sparse(q, disk_len);
    }

    let array_guid = generate_guid().unwrap();

    let mut members = Vec::with_capacity(2 + parity_kinds.len());
    let mut mirror_replicas = Vec::new();
    let has_cfg = ConfigPlacement::OnDisk.has_disk_config();
    for (i, path) in [&d0, &d1].iter().enumerate() {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan =
            plan_gpt_member(path, lock.as_backing_ref(), MemberRole::Data, has_cfg, name).unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        let meta_slice = fmt.meta_slice.unwrap();
        let meta_pu = fmt.meta_part_uuid.unwrap();
        mirror_replicas.push((meta_slice, ReplicaId::Disk(meta_pu)));
        members.push(MemberMeta::new_data(
            fmt.part_uuid,
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            fmt.usable_bytes,
            fmt.meta_part_uuid,
        ));
    }

    let parity_cover = members[0].usable_bytes;
    let mut p0_guid = None;
    let mut p1_start = 0;
    let mut p1_len = 0;
    let parity_paths: Vec<&PathBuf> = std::iter::once(&p0).chain(q0.iter()).collect();
    for (&kind, path) in parity_kinds.iter().zip(parity_paths) {
        let p_lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let p_plan = plan_gpt_member(
            path,
            p_lock.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            name,
        )
        .unwrap();
        let p_fmt = commit_gpt_member(path, &p_lock, &p_plan).unwrap();
        let p_guid = p_fmt.part_uuid;
        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *p_guid.as_bytes(),
            region,
            parity_cover,
            0,
        );
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_guid.to_hex()),
            &iparams,
        )
        .unwrap();
        assert_eq!(members[0].usable_bytes, p_fmt.usable_bytes);
        assert_eq!(members[1].usable_bytes, p_fmt.usable_bytes);
        if p0_guid.is_none() {
            p0_guid = Some(p_guid.as_guid());
            p1_start = p_fmt.payload_start;
            p1_len = p_fmt.usable_bytes;
        }
        let p_meta_pu = p_fmt.meta_part_uuid.unwrap();
        mirror_replicas.push((p_fmt.meta_slice.unwrap(), ReplicaId::Disk(p_meta_pu)));
        members.push(MemberMeta::new_parity(
            p_guid,
            kind,
            MemberState::Ok,
            p_fmt.usable_bytes,
            0,
            p_fmt.meta_part_uuid,
            None,
        ));
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size: region,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    meta.validate().unwrap();

    let cfg_img = host_config_path(&pools_dir.join(array_guid.to_hex()));
    create_or_ensure_config_img(&cfg_img).unwrap();
    mirror_replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(mirror_replicas, meta)).unwrap();

    GptFixture {
        _dir: dir,
        pools_dir,
        cfg_img,
        d0,
        d1,
        p0,
        array_guid,
        p0_guid: p0_guid.unwrap(),
        p1_start,
        p1_len,
        region_size: region,
    }
}

pub(super) fn create_gpt_fixture_sized(
    tag: &str,
    name: &str,
    disk_len: u64,
    region: u64,
) -> GptFixture {
    create_gpt_fixture_impl(tag, name, disk_len, region, &[ParityKind::P])
}

fn create_gpt_fixture(tag: &str, name: &str) -> GptFixture {
    create_gpt_fixture_sized(tag, name, 20 << 20, 64 << 10)
}

fn create_gpt_fixture_2p(tag: &str, name: &str) -> GptFixture {
    create_gpt_fixture_impl(
        tag,
        name,
        20 << 20,
        64 << 10,
        &[ParityKind::P, ParityKind::Q],
    )
}

fn read_file_range(path: &Path, off: u64, len: usize) -> Vec<u8> {
    let f = File::open(path).unwrap();
    let mut buf = vec![0u8; len];
    f.read_exact_at(&mut buf, off).unwrap();
    buf
}

#[test]
fn guest_read_reuses_caller_buffer_on_both_success_and_error() {
    let fx = create_gpt_fixture("read_buf_recycle", "rbpool");
    let mut opts = StartOptions::for_pool("rbpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    assert_eq!(write_vdev(&boot.handle, 0, 0, 0xAB, 8192), 8192);

    // 1. Success path: coordinator writes directly into caller's AlignedBuf
    //    and returns the EXACT same allocation pointer.
    let read_buf = AlignedBuf::new(8192);
    let expected_ptr = read_buf.as_ptr();
    let ok_reply = send_io(
        &boot.handle,
        0,
        VdevOp::Read {
            off: 0,
            buf: read_buf,
        },
    );
    assert_eq!(ok_reply.result, 8192);
    let returned_ok = ok_reply
        .data
        .expect("READ success must return caller buffer");
    assert_eq!(returned_ok.as_ptr(), expected_ptr);
    assert_eq!(returned_ok.as_slice(), &[0xAB; 8192]);

    // 2. Error path (out-of-range offset): coordinator MUST still return the
    //    exact same buffer so the ublk queue recycles it into ScratchPool.
    let err_reply = send_io(
        &boot.handle,
        0,
        VdevOp::Read {
            off: fx.p1_len + 4096,
            buf: returned_ok,
        },
    );
    assert!(err_reply.result < 0);
    let returned_err = err_reply
        .data
        .expect("READ error must STILL return caller buffer for recycling");
    assert_eq!(returned_err.as_ptr(), expected_ptr);

    stop_clean(boot);
}

#[test]
fn gpt_symmetric_regular_file_boot_io_restart_and_replace() {
    let fx = create_gpt_fixture("gpt_io", "gptpool");
    let file_len = fs::metadata(&fx.d0).unwrap().len();
    let p1_end = fx.p1_start + fx.p1_len;

    let d0_head_before = read_file_range(&fx.d0, 0, fx.p1_start as usize);
    let d0_tail_before = read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize);
    let d1_head_before = read_file_range(&fx.d1, 0, fx.p1_start as usize);
    let d1_tail_before = read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize);

    let mut opts = StartOptions::for_pool("gptpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let boot = spawn_with_options(opts.clone()).unwrap();
    let outcome = boot.waiter.wait().unwrap();
    assert!(!outcome.was_clean);
    assert!(outcome.recovered_regions > 0);

    let st = boot.handle.status().unwrap();
    assert_eq!(st.metadata.config_placement, ConfigPlacement::OnDisk);
    assert_eq!(
        st.metadata,
        MetadataStatus {
            config_placement: ConfigPlacement::OnDisk,
            disk_copies: 3,
            host_config_paths: vec![fx.cfg_img.display().to_string()],
            intent_dir: Some(fx.pools_dir.display().to_string()),
        }
    );
    assert!(!st.read_only);
    assert!(st.intent_degraded_members.is_empty());
    assert!(st.warnings.is_empty());
    assert_eq!(st.state, ArrayState::Healthy);

    assert_eq!(write_vdev(&boot.handle, 0, 0, 0xA5, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 4096, 0x5A, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    let (r0, b0) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(r0, 8192);
    assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
    let (r1, b1) = read_vdev(&boot.handle, 1, 4096, 8192);
    assert_eq!(r1, 8192);
    assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
    stop_clean(boot);

    assert_eq!(
        read_file_range(&fx.d0, 0, fx.p1_start as usize),
        d0_head_before
    );
    assert_eq!(
        read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize),
        d0_tail_before
    );
    assert_eq!(
        read_file_range(&fx.d1, 0, fx.p1_start as usize),
        d1_head_before
    );
    assert_eq!(
        read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize),
        d1_tail_before
    );

    let boot2 = spawn_with_options(opts.clone()).unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(outcome2.was_clean);
    assert_eq!(outcome2.recovered_regions, 0);

    // Failing data member `data-1` prunes its Partition 2 from ConfigManager fanout (3 -> 2 disk copies).
    boot2.handle.fail("data-1".into()).unwrap();
    assert_eq!(
        boot2.handle.status().unwrap().metadata,
        MetadataStatus {
            config_placement: ConfigPlacement::OnDisk,
            disk_copies: 2,
            host_config_paths: vec![fx.cfg_img.display().to_string()],
            intent_dir: Some(fx.pools_dir.display().to_string()),
        }
    );
    let (rd, bd) = read_vdev(&boot2.handle, 1, 4096, 8192);
    assert_eq!(rd, 8192);
    assert_eq!(bd.unwrap(), vec![0x5A; 8192]);

    let dirty_spare = fx._dir.path().join("dirty_spare.img");
    make_sparse(&dirty_spare, file_len);
    {
        let f = OpenOptions::new().write(true).open(&dirty_spare).unwrap();
        f.write_all_at(b"XFSB", 0).unwrap();
    }
    let err = boot2
        .handle
        .replace("data-1".into(), dirty_spare)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("not blank"),
        "preflight must reject non-blank spare: {err:#}"
    );

    // Replacing `data-1` formats symmetric P1+P2 and rejoins ConfigMirror!
    let d1_spare = fx._dir.path().join("d1_spare.img");
    make_sparse(&d1_spare, file_len);
    boot2
        .handle
        .replace("data-1".into(), d1_spare.clone())
        .unwrap();
    let d1_rep = wait_rebuild_done(&boot2.handle);
    assert_eq!(
        d1_rep.terminal,
        JobTerminalState::Succeeded,
        "d1 rebuild failed: {d1_rep:?}"
    );
    assert_eq!(
        boot2.handle.status().unwrap().metadata,
        MetadataStatus {
            config_placement: ConfigPlacement::OnDisk,
            disk_copies: 3,
            host_config_paths: vec![fx.cfg_img.display().to_string()],
            intent_dir: Some(fx.pools_dir.display().to_string()),
        }
    );

    let spare_layout = find_member_gpt_layout(&d1_spare)
        .unwrap()
        .expect("GPT on data spare");
    assert_eq!(spare_layout.partition_count, 2);
    let spare_fdev = FileDev::open(&d1_spare, false).unwrap();
    let spare_p2 = spare_fdev
        .slice(
            spare_layout.meta_start.unwrap(),
            spare_layout.meta_len.unwrap(),
        )
        .unwrap();
    let spare_rep = smol::block_on(inspect_config_device(&spare_p2)).unwrap();
    assert!(
        spare_rep.slots.iter().any(|s| matches!(
            s,
            SlotInspectStatus::Valid(d) if d.meta.array_guid.as_guid() == fx.array_guid
        )),
        "expected valid ConfigPage on replaced data spare Partition 2: {spare_rep:?}"
    );

    boot2.handle.fail("parity-0".into()).unwrap();
    let p0_spare = fx._dir.path().join("p0_spare.img");
    make_sparse(&p0_spare, file_len);
    boot2
        .handle
        .replace("parity-0".into(), p0_spare.clone())
        .unwrap();
    let p0_rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
    assert_eq!(
        p0_rep.terminal,
        JobTerminalState::Succeeded,
        "p0 rebuild failed: {p0_rep:?}"
    );
    stop_clean(boot2);

    let boot3 = spawn_with_options(opts).unwrap();
    let outcome3 = boot3.waiter.wait().unwrap();
    assert!(outcome3.was_clean);
    assert_eq!(outcome3.recovered_regions, 0);
    let (_, b0) = read_vdev(&boot3.handle, 0, 0, 8192);
    assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
    let (_, b1) = read_vdev(&boot3.handle, 1, 4096, 8192);
    assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
    stop_clean(boot3);
}

#[test]
fn gpt_foreign_pool_refused_unless_allow_foreign() {
    let fx = create_gpt_fixture("gpt_foreign", "traveler");
    let empty_host_dir = fx._dir.path().join("empty_pools");
    fs::create_dir_all(&empty_host_dir).unwrap();

    let err = match spawn_with_options({
        let mut opts = StartOptions::for_pool("traveler");
        opts.host_config_dir = Some(empty_host_dir.clone());
        opts.scan = fx.scan();
        opts.allow_foreign = false;
        opts
    }) {
        Ok(_) => panic!("foreign pool must be refused without allow_foreign"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("FOREIGN") && msg.contains("ferraid pool import traveler"),
        "unexpected foreign refusal error: {msg}"
    );
    assert!(
        !empty_host_dir
            .join(fx.array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME)
            .exists()
    );

    let boot = spawn_with_options({
        let mut opts = StartOptions::for_pool("traveler");
        opts.host_config_dir = Some(empty_host_dir);
        opts.scan = fx.scan();
        opts.allow_foreign = true;
        opts
    })
    .unwrap();
    boot.waiter.wait().unwrap();
    stop_clean(boot);
}

#[test]
fn degraded_rw_parity_epoch_fence_vs_read_only() {
    let fx = create_gpt_fixture("gpt_fence", "fencepool");
    let mut base_opts = StartOptions::for_pool("fencepool");
    base_opts.host_config_dir = Some(fx.pools_dir.clone());
    base_opts.scan = fx.scan();

    let boot = spawn_with_options(base_opts.clone()).unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x11, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    stop_clean(boot);

    let without_p0 = AttachedSet::new(&[&fx.d0, &fx.d1]);
    let ro_boot = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: true,
        scan: without_p0.scan(),
        ..base_opts.clone()
    })
    .unwrap();
    assert!(ro_boot.read_only);
    let ro_outcome = ro_boot.waiter.wait().unwrap();
    assert_eq!(ro_outcome.recovered_regions, 0);

    let ro_st = ro_boot.handle.status().unwrap();
    assert!(ro_st.read_only);
    assert_eq!(ro_st.config_seqno, 1, "read-only must NOT commit config");
    let p0_st = ro_st
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(p0_st.state, MemberState::Ok);
    assert_eq!(p0_st.health, DiskHealth::Absent);
    assert_eq!(p0_st.failure_reason, Some(FailureReason::AbsentOnBoot));

    let (r, bytes) = read_vdev(&ro_boot.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(bytes.unwrap(), vec![0x11; 8192]);
    assert_eq!(write_vdev(&ro_boot.handle, 0, 0, 0x99, 8192), -libc::EROFS);
    fn assert_ro_invalid_state<T>(res: Result<T, anyhow::Error>, op: &str) {
        let err = res
            .err()
            .unwrap_or_else(|| panic!("{op} must fail read-only"));
        let rpc_err = err
            .downcast_ref::<CoordRpcError>()
            .unwrap_or_else(|| panic!("{op} must return CoordRpcError, got: {err:#}"));
        assert!(
            matches!(
                rpc_err,
                CoordRpcError::Error {
                    code: RpcErrorCode::InvalidState,
                    message,
                } if message.to_ascii_lowercase().contains("read-only")
            ),
            "{op} returned unexpected CoordRpcError: {rpc_err:?}"
        );
    }
    assert_ro_invalid_state(ro_boot.handle.fail("data-0".into()), "fail");
    assert_ro_invalid_state(ro_boot.handle.scrub(), "scrub");
    assert_ro_invalid_state(ro_boot.handle.reattach("parity-0".into()), "reattach");
    assert_ro_invalid_state(
        ro_boot.handle.replace("parity-0".into(), fx.p0.clone()),
        "replace",
    );
    stop_clean(ro_boot);

    let host_cfg = read_verified_config_img(&fx.cfg_img).unwrap();
    assert_eq!(host_cfg.seqno, 1);
    let host_p0 = host_cfg
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(host_p0.state, MemberState::Ok);
    assert_eq!(host_p0.parity_epoch(), 0);

    let rejoin_boot = spawn_with_options(base_opts.clone()).unwrap();
    let rejoin_out = rejoin_boot.waiter.wait().unwrap();
    assert!(
        rejoin_out.was_clean,
        "replug after --read-only must stay clean"
    );
    assert_eq!(rejoin_out.recovered_regions, 0);
    stop_clean(rejoin_boot);

    let rw_deg = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: false,
        scan: without_p0.scan(),
        ..base_opts.clone()
    })
    .unwrap();
    rw_deg.waiter.wait().unwrap();

    let fenced_cfg = read_verified_config_img(&fx.cfg_img).unwrap();
    assert_eq!(fenced_cfg.seqno, 2);
    let fenced_p0 = fenced_cfg
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(fenced_p0.state, MemberState::Failed);
    assert_eq!(fenced_p0.parity_epoch(), 1);

    assert_eq!(write_vdev(&rw_deg.handle, 0, 0, 0x22, 8192), 8192);
    assert_eq!(flush_vdev(&rw_deg.handle, 0), 0);
    stop_clean(rw_deg);

    {
        let intent_file =
            pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &fx.p0_guid.to_hex());
        let p0_intent_fdev = FileDev::open(&intent_file, false).unwrap();
        let exp1 = intent_params_with_epoch(
            *fx.array_guid.as_bytes(),
            fx.p0_guid.0,
            fx.region_size,
            fx.p1_len,
            1,
        );
        let opened = smol::block_on(open_parity_intent(
            p0_intent_fdev,
            *fx.array_guid.as_bytes(),
            Some(&exp1),
        ))
        .unwrap();
        assert!(
            opened.is_none(),
            "stale epoch 0 intent log must be fenced when expecting epoch 1"
        );
    }

    let stale_return = spawn_with_options(base_opts.clone()).unwrap();
    stale_return.waiter.wait().unwrap();
    let st_ret = stale_return.handle.status().unwrap();
    assert_eq!(st_ret.config_seqno, 2);
    let p0_ret = st_ret
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(p0_ret.state, MemberState::Failed);
    assert_eq!(p0_ret.health, DiskHealth::Failed);

    stale_return.handle.reattach("parity-0".into()).unwrap();
    let reattach_rep = wait_job_kind_done(&stale_return.handle, OpKind::SyncParity);
    assert_eq!(
        reattach_rep.terminal,
        JobTerminalState::Succeeded,
        "reattach p0 failed: {reattach_rep:?}"
    );
    stop_clean(stale_return);

    let verify_boot = spawn_with_options(base_opts).unwrap();
    let verify_out = verify_boot.waiter.wait().unwrap();
    assert!(verify_out.was_clean);
    assert_eq!(verify_out.recovered_regions, 0);
    verify_boot.handle.fail("data-0".into()).unwrap();
    let (rr, rbytes) = read_vdev(&verify_boot.handle, 0, 0, 8192);
    assert_eq!(rr, 8192);
    assert_eq!(rbytes.unwrap(), vec![0x22; 8192]);
    stop_clean(verify_boot);
}

struct ExternalFixture {
    _dir: TempDir,
    pools_dir: PathBuf,
    cfg_img: PathBuf,
    d0: PathBuf,
    d1: PathBuf,
    p0: PathBuf,
    array_guid: Guid,
    disk_len: u64,
}

impl ExternalFixture {
    fn scan(&self) -> ScanConfig {
        ScanConfig::only_dir(self._dir.path())
    }
}

fn write_test_gpt_linux_p1(path: &Path, disk_len: u64, label: &str) -> crate::disk::gpt::GptTable {
    let lbs: u64 = 512;
    let first_lba = (1 << 20) / lbs;
    let last_lba = (disk_len - (1 << 20)) / lbs - 1;
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let spec = GptPartition {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid().unwrap(),
        first_lba,
        last_lba,
        attributes: 0,
        name: label.into(),
    };
    write_gpt_layout(&f, disk_len, lbs, generate_gpt_uuid().unwrap(), &[spec]).unwrap()
}

fn create_external_fixture(_tag: &str, name: &str) -> ExternalFixture {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let disk_len: u64 = 4 << 20;
    for p in [&d0, &d1, &p0] {
        make_sparse(p, disk_len);
    }
    let d0_tbl = write_test_gpt_linux_p1(&d0, disk_len, "d0");
    let d1_tbl = write_test_gpt_linux_p1(&d1, disk_len, "d1");
    let p0_tbl = write_test_gpt_linux_p1(&p0, disk_len, "p0");
    let usable_len = d0_tbl
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap()
        .len_bytes(512);
    let d0 = fs::canonicalize(&d0).unwrap();
    let d1 = fs::canonicalize(&d1).unwrap();
    let p0 = fs::canonicalize(&p0).unwrap();

    let array_guid = generate_guid().unwrap();
    let make_member = |role: MemberRole, slot: u8, tbl: &crate::disk::gpt::GptTable| {
        let part_uuid = tbl
            .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
            .unwrap()
            .payload_part_uuid()
            .unwrap();
        match role {
            MemberRole::Data => MemberMeta::new_data(
                part_uuid,
                DataSlot::new(slot).unwrap(),
                MemberState::Ok,
                usable_len,
                None,
            ),
            MemberRole::Parity => MemberMeta::new_parity(
                part_uuid,
                ParityKind::try_from(slot).unwrap(),
                MemberState::Ok,
                usable_len,
                0,
                None,
                None,
            ),
        }
    };

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size: 64 << 10,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            make_member(MemberRole::Data, 0, &d0_tbl),
            make_member(MemberRole::Data, 1, &d1_tbl),
            make_member(MemberRole::Parity, 0, &p0_tbl),
        ],
    };
    meta.validate().unwrap();

    let cfg_img = host_config_path(&pools_dir.join(array_guid.to_hex()));
    create_or_ensure_config_img(&cfg_img).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![(FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0))],
        meta,
    ))
    .unwrap();

    ExternalFixture {
        _dir: dir,
        pools_dir,
        cfg_img,
        d0,
        d1,
        p0,
        array_guid,
        disk_len,
    }
}

pub(super) fn create_sealable_memfd(name: &str) -> OwnedFd {
    let cname = std::ffi::CString::new(name).unwrap();
    let fd = unsafe {
        libc::syscall(
            libc::SYS_memfd_create,
            cname.as_ptr(),
            libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
        )
    };
    assert!(
        fd >= 0,
        "memfd_create failed: {}",
        std::io::Error::last_os_error()
    );
    unsafe { OwnedFd::from_raw_fd(fd as i32) }
}

#[test]
fn external_boot_single_copy_warning_and_intent_degraded() {
    let fx = create_external_fixture("external_all", "extpool");
    let meta_dir = fx.pools_dir.join(fx.array_guid.to_hex());

    let boot = spawn_with_options({
        let mut opts = StartOptions::for_pool("extpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts
    })
    .unwrap();
    let orig_p0_guid = boot
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap()
        .part_uuid;
    let out = boot.waiter.wait().unwrap();
    assert!(!out.was_clean);
    assert!(out.recovered_regions > 0);
    assert!(
        pool_intent_path(
            &fx.pools_dir,
            &fx.array_guid.to_hex(),
            &orig_p0_guid.to_hex()
        )
        .is_file()
    );

    let st = boot.handle.status().unwrap();
    assert_eq!(st.metadata.config_placement, ConfigPlacement::Host);
    assert!(
        st.warnings
            .contains(&PoolWarning::SingleConfigCopy { parity_count: 1 })
    );
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0xCC, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    stop_clean(boot);

    for p in [&fx.d0, &fx.d1, &fx.p0] {
        assert!(
            find_member_gpt_layout(p)
                .unwrap()
                .is_some_and(|l| l.meta_part_uuid.is_none()),
            "host-only placement must not allocate Partition 2 on {}",
            p.display()
        );
    }

    let boot2 = spawn_with_options({
        let mut opts = StartOptions::for_pool("extpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts
    })
    .unwrap();
    let out2 = boot2.waiter.wait().unwrap();
    assert!(out2.was_clean);
    assert_eq!(out2.recovered_regions, 0);
    assert!(
        boot2
            .handle
            .status()
            .unwrap()
            .warnings
            .contains(&PoolWarning::SingleConfigCopy { parity_count: 1 })
    );

    boot2.handle.fail("parity-0".into()).unwrap();
    let p0_new = fx._dir.path().join("p0_new.img");
    make_sparse(&p0_new, fx.disk_len);
    boot2
        .handle
        .replace("parity-0".into(), p0_new.clone())
        .unwrap();
    let rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
    assert_eq!(
        rep.terminal,
        JobTerminalState::Succeeded,
        "Host-placement p0 replace failed: {rep:?}"
    );
    let cur_p0_guid = boot2
        .handle
        .status()
        .unwrap()
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap()
        .guid;
    stop_clean(boot2);
    let _ = (&meta_dir, &fx.cfg_img);
    assert!(
        find_member_gpt_layout(&p0_new)
            .unwrap()
            .is_some_and(|l| l.meta_part_uuid.is_none()),
        "host-only replacement spare must not carry Partition 2"
    );

    for policy in [
        ExternalIntentErrorPolicy::DegradeIntent,
        ExternalIntentErrorPolicy::FailClosed,
    ] {
        let memfd = create_sealable_memfd("external_intent");
        let intent_dir = fx._dir.path().join(format!("intent_memfd_{policy:?}"));
        let intent_link =
            pool_intent_path(&intent_dir, &fx.array_guid.to_hex(), &cur_p0_guid.to_hex());
        fs::create_dir_all(intent_link.parent().unwrap()).unwrap();
        use std::os::unix::io::AsRawFd;
        symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &intent_link).unwrap();

        let b = spawn_with_options({
            let mut opts = StartOptions::for_pool("extpool");
            opts.host_config_dir = Some(fx.pools_dir.clone());
            opts.scan = fx.scan();
            opts.intent_log_dir = Some(intent_dir.clone());
            opts.external_intent_policy = policy;
            opts
        })
        .unwrap();
        b.waiter.wait().unwrap();
        assert!(
            b.handle
                .status()
                .unwrap()
                .intent_degraded_members
                .is_empty()
        );

        let rc = unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_WRITE) };
        assert_eq!(rc, 0, "F_ADD_SEALS(F_SEAL_WRITE) failed");

        let wres = write_vdev(&b.handle, 0, 128 << 10, 0x77, 4096);
        match policy {
            ExternalIntentErrorPolicy::DegradeIntent => assert_eq!(wres, 4096),
            ExternalIntentErrorPolicy::FailClosed => {
                assert!(wres < 0, "FailClosed must fail write")
            }
        }
        let st_deg = b.handle.status().unwrap();
        assert_eq!(st_deg.intent_degraded_members, vec!["parity-0".to_string()]);
        let p0_h = st_deg
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap()
            .health;
        assert_eq!(
            p0_h,
            DiskHealth::Healthy,
            "External intent IO error must NEVER fail the healthy parity disk"
        );
        stop_unclean(b);
    }
}

#[test]
fn offline_renames_rejected_online_and_stale_plan_detected() {
    let fx = create_gpt_fixture("w2_plan", "origpool");
    let mut opts = StartOptions::for_pool("origpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts.clone()).unwrap();
    boot.waiter.wait().unwrap();

    // Offline actions are rejected by the online wire schema (raw JSON check).
    let offline_json = r#"{"protocol_version":1,"id":1,"op":"preview_plan","action":{"kind":"pool_rename","pool":"origpool","new_name":"newpool"}}"#;
    assert!(serde_json::from_str::<ferraid_proto::rpc::WireRequest>(offline_json).is_err());

    // Preview two online actions at the same config_seqno; executing the
    // first must invalidate the second with ConflictReason::StalePlan.
    let fail_d0 = PlanAction::DiskFail {
        disk: "data-0".into(),
    };
    let fail_d1 = PlanAction::DiskFail {
        disk: "data-1".into(),
    };
    let p1 = boot
        .handle
        .preview_plan_rpc(fail_d0.clone())
        .unwrap()
        .unwrap();
    assert!(!p1.impacts.is_empty());
    let p2 = boot
        .handle
        .preview_plan_rpc(fail_d1.clone())
        .unwrap()
        .unwrap();

    let ex1 = boot
        .handle
        .execute_rpc(
            fail_d0,
            p1.target_fingerprint,
            p1.config_seqno,
            ConfirmFlags::default(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(ex1, ExecuteOutcome::Ok);

    // Executing p2 now must fail with StalePlan because config_seqno moved.
    let ex2 = boot
        .handle
        .execute_rpc(
            fail_d1,
            p2.target_fingerprint,
            p2.config_seqno,
            ConfirmFlags::default(),
        )
        .unwrap();
    assert!(
        matches!(
            ex2,
            Err(CoordRpcError::Conflict(ConflictReason::StalePlan { .. }))
        ),
        "expected StalePlan after seqno change, got {ex2:?}"
    );

    let st = boot.handle.status().unwrap();
    assert_eq!(st.state, ArrayState::Degraded);
    let d0_st = st.members.iter().find(|m| m.label() == "data-0").unwrap();
    assert_eq!(d0_st.failure_reason, Some(FailureReason::AdminFail));

    // Fresh preview -> execute DiskReattach succeeds cleanly and starts rebuild.
    let reattach_d0 = PlanAction::DiskReattach {
        disk: "data-0".into(),
    };
    let pr = boot
        .handle
        .preview_plan_rpc(reattach_d0.clone())
        .unwrap()
        .unwrap();
    let ex3 = boot
        .handle
        .execute_rpc(
            reattach_d0,
            pr.target_fingerprint,
            pr.config_seqno,
            ConfirmFlags::default(),
        )
        .unwrap()
        .unwrap();
    assert!(matches!(
        ex3,
        ExecuteOutcome::Accepted { job }
            if job.kind == OpKind::Rebuild && job.boot_id == boot.boot_id && job.job_id >= 1
    ));
    let reb = wait_rebuild_done(&boot.handle);
    assert!(
        reb.ok(),
        "unexpected rebuild terminal state: {:?}",
        reb.terminal
    );
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);
    stop_clean(boot);
}

fn no_active_checkpoints(path: &Path) -> bool {
    read_checkpoints(path)
        .unwrap()
        .is_none_or(|c| c.entries.is_empty())
}

#[test]
fn checkpointed_rebuild_persists_cursor_and_resumes_on_reboot() {
    let fx = create_gpt_fixture_sized("w2_ckpt", "ckptpool", 4 << 20, 64 << 10);
    let file_len = fs::metadata(&fx.p0).unwrap().len();
    let rstate_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
    let mut opts = StartOptions::for_pool("ckptpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(256 << 10);

    let boot = spawn_with_options(opts.clone()).unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x3C, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 0, 0xC3, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    boot.handle.fail("parity-0".into()).unwrap();
    let seq_before = boot.handle.status().unwrap().config_seqno;
    let p0_spare = fx._dir.path().join("p0_spare.img");
    make_sparse(&p0_spare, file_len);
    boot.handle
        .replace("parity-0".into(), p0_spare.clone())
        .unwrap();
    let rep = wait_job_kind_done(&boot.handle, OpKind::SyncParity);
    assert_eq!(rep.terminal, JobTerminalState::Succeeded);
    let seq_after = boot.handle.status().unwrap().config_seqno;
    assert_eq!(
        seq_after,
        seq_before + 1,
        "only the single completing 2PC commit may increment seqno (zero intermediate commits)"
    );
    assert!(
        no_active_checkpoints(&rstate_path),
        "rebuild checkpoint entry must be removed after rebuild completes"
    );
    let spare1_guid = boot
        .handle
        .status()
        .unwrap()
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap()
        .guid;
    assert!(
        !pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &fx.p0_guid.to_hex()).exists(),
        "old parity intent file must be unlinked after rebuild completion"
    );
    assert!(
        pool_intent_path(
            &fx.pools_dir,
            &fx.array_guid.to_hex(),
            &spare1_guid.to_hex()
        )
        .is_file(),
        "replacement parity intent file must exist"
    );
    stop_clean(boot);

    let gate = TestRebuildGate::new_with_steps(1);
    let mut boot2_opts = opts.clone();
    boot2_opts.test_rebuild_gate = Some(gate.clone());
    let boot2 = spawn_with_options(boot2_opts).unwrap();
    boot2.waiter.wait().unwrap();
    boot2.handle.fail("parity-0".into()).unwrap();
    let p0_spare2 = fx._dir.path().join("p0_spare2.img");
    make_sparse(&p0_spare2, file_len);

    boot2
        .handle
        .replace("parity-0".into(), p0_spare2.clone())
        .unwrap();
    gate.wait_parked(1);
    // checkpoints.state exists immediately once ReplaceJob swaps the spare in.
    assert!(
        read_checkpoints(&rstate_path).unwrap().is_some(),
        "checkpoints.state must exist mid-rebuild"
    );
    boot2
        .handle
        .job_control(OpKind::SyncParity, JobAction::Pause)
        .unwrap();
    stop_unclean(boot2);

    // checkpoints.state persists across shutdown while parity sync is unfinished.
    let mid_doc = read_checkpoints(&rstate_path)
        .unwrap()
        .expect("checkpoints.state must remain present when interrupted mid-rebuild");
    assert_eq!(mid_doc.entries.len(), 1);
    let mid_st = &mid_doc.entries[0];
    assert_eq!(mid_st.task_kind, TaskKind::ReplaceParity);
    assert!(mid_st.clean_pause);
    assert!(
        mid_st.cursor_bytes > 0,
        "expected rebuild to checkpoint non-zero progress before pause"
    );

    let boot3 = spawn_with_options(opts).unwrap();
    boot3.waiter.wait().unwrap();
    let resumed_rep = wait_job_kind_done(&boot3.handle, OpKind::SyncParity);
    assert_eq!(
        resumed_rep.terminal,
        JobTerminalState::Succeeded,
        "resumed rebuild failed"
    );
    assert!(
        no_active_checkpoints(&rstate_path),
        "rebuild checkpoint entry must be removed after resumed rebuild completes"
    );
    boot3.handle.fail("data-0".into()).unwrap();
    let (r, bytes) = read_vdev(&boot3.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(bytes.unwrap(), vec![0x3C; 8192]);
    stop_clean(boot3);
}

#[test]
fn job_control_errors_and_deterministic_resume_from_cursor_and_cancel_rollback() {
    let fx = create_gpt_fixture_sized("w2_jobctl", "jctlpool", 4 << 20, 64 << 10);
    let file_len = fs::metadata(&fx.p0).unwrap().len();
    let rstate_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
    let gate = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("jctlpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(4096);
    opts.test_rebuild_gate = Some(gate.clone());

    let boot = spawn_with_options(opts.clone()).unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x7E, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 0, 32 * 4096, 0xE7, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);

    assert!(matches!(
        boot.handle
            .job_control_rpc(OpKind::Resync, JobAction::Cancel)
            .unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidRequest,
            ..
        })
    ));
    assert!(matches!(
        boot.handle
            .job_control_rpc(OpKind::Scrub, JobAction::Pause)
            .unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::NotFound,
            ..
        })
    ));

    boot.handle.fail("parity-0".into()).unwrap();
    let seq_before_cancel = boot.handle.status().unwrap().config_seqno;
    let spare = fx._dir.path().join("p0_cancel_spare.img");
    make_sparse(&spare, file_len);
    boot.handle
        .replace("parity-0".into(), spare.clone())
        .unwrap();
    gate.wait_parked(1);

    boot.handle
        .job_control_rpc(OpKind::SyncParity, JobAction::Pause)
        .unwrap()
        .expect("Pause must succeed while parity replacement sync is parked at test gate");
    let st_p = boot.handle.status().unwrap();
    let op = st_p
        .op(OpKind::SyncParity)
        .expect("paused parity sync must remain visible in OpProgress");
    assert!(
        op.paused,
        "paused job must surface paused=true in OpProgress"
    );
    assert!(
        op.cancellable,
        "parity replacement sync must surface cancellable=true in OpProgress"
    );
    boot.handle
        .job_control(OpKind::SyncParity, JobAction::Resume)
        .unwrap();
    boot.handle
        .job_control(OpKind::SyncParity, JobAction::Cancel)
        .unwrap();
    let rep = wait_job_kind_done(&boot.handle, OpKind::SyncParity);
    assert_eq!(
        rep.terminal,
        JobTerminalState::Cancelled,
        "expected cancelled rebuild summary, got {rep:?}"
    );
    assert!(
        no_active_checkpoints(&rstate_path),
        "Cancel must clear rebuild checkpoint entry"
    );
    assert_eq!(
        boot.handle.status().unwrap().config_seqno,
        seq_before_cancel,
        "Cancel must incur zero config commits"
    );
    let p0_st = boot
        .handle
        .status()
        .unwrap()
        .members
        .into_iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(p0_st.health, DiskHealth::Failed);
    stop_clean(boot);

    // Part B: deterministic cursor resume AND parity_epoch fencing validation.
    let resume_spare = fx._dir.path().join("p0_resume_spare.img");
    make_sparse(&resume_spare, file_len);
    let lock = open_exclusive_backing::<ReadWrite>(&resume_spare).unwrap();
    let plan = plan_gpt_member(
        &resume_spare,
        lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        "jctlpool",
    )
    .unwrap();
    let fmt = commit_gpt_member(&resume_spare, &lock, &plan).unwrap();
    let sp1_start = fmt.payload_start;
    let new_part_uuid = fmt.part_uuid;
    let new_meta_part_uuid = fmt.meta_part_uuid;
    let iparams = intent_params_with_epoch(
        *fx.array_guid.as_bytes(),
        *new_part_uuid.as_bytes(),
        fx.region_size,
        fx.p1_len,
        0,
    );
    drop(fmt);
    drop(lock);
    format_host_intent_file(
        &pool_intent_path(
            &fx.pools_dir,
            &fx.array_guid.to_hex(),
            &new_part_uuid.to_hex(),
        ),
        &iparams,
    )
    .unwrap();
    {
        let sf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&resume_spare)
            .unwrap();
        let pre_ckpt = read_file_range(&fx.p0, fx.p1_start, 16 * 4096);
        sf.write_all_at(&pre_ckpt, sp1_start).unwrap();
        sf.sync_all().unwrap();
    }
    {
        let cfg = read_verified_config_img(&fx.cfg_img).unwrap();
        let p0_m = cfg
            .meta
            .members
            .iter()
            .find(|mm| mm.label() == "parity-0")
            .unwrap();
        write_checkpoints(
            &rstate_path,
            &TaskCheckpoints::single(
                ferraid_core::meta::PoolGuid::try_new(fx.array_guid).unwrap(),
                TaskCheckpoint {
                    task_kind: TaskKind::ReplaceParity,
                    clean_pause: true,
                    phase: 0,
                    old_part_uuid: p0_m.part_uuid,
                    new_part_uuid,
                    new_meta_part_uuid,
                    new_intent_part_uuid: None,
                    cursor_bytes: 16 * 4096,
                    parity_epoch: p0_m.parity_epoch(),
                },
            ),
        )
        .unwrap();
    }

    let mut resume_opts = StartOptions::for_pool("jctlpool");
    resume_opts.host_config_dir = Some(fx.pools_dir.clone());
    resume_opts.scan = fx.scan();
    resume_opts.rebuild_checkpoint_bytes = Some(1 << 20);
    let boot_res = spawn_with_options(resume_opts).unwrap();
    boot_res.waiter.wait().unwrap();
    let rep = wait_job_kind_done(&boot_res.handle, OpKind::SyncParity);
    assert_eq!(
        rep.terminal,
        JobTerminalState::Succeeded,
        "boot-resumed rebuild failed: {rep:?}"
    );
    assert_eq!(boot_res.handle.status().unwrap().state, ArrayState::Healthy);
    assert!(no_active_checkpoints(&rstate_path));

    boot_res.handle.fail("data-0".into()).unwrap();
    let (r0, b0) = read_vdev(&boot_res.handle, 0, 0, 8192);
    assert_eq!(r0, 8192);
    assert_eq!(b0.unwrap(), vec![0x7E; 8192]);
    let (r1, b1) = read_vdev(&boot_res.handle, 0, 32 * 4096, 8192);
    assert_eq!(r1, 8192);
    assert_eq!(b1.unwrap(), vec![0xE7; 8192]);
    stop_clean(boot_res);

    // Part C: parity_epoch mismatch in rebuild.state must fence to RestartFromZero
    // and overwrite poisoned stripes below cursor_bytes!
    let fx_ep = create_gpt_fixture_sized("w2_jobctl_ep", "eppool", 4 << 20, 64 << 10);
    let mut ep_opts = StartOptions::for_pool("eppool");
    ep_opts.host_config_dir = Some(fx_ep.pools_dir.clone());
    ep_opts.scan = fx_ep.scan();
    let boot_ep = spawn_with_options(ep_opts.clone()).unwrap();
    boot_ep.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot_ep.handle, 0, 0, 0x7E, 8192), 8192);
    assert_eq!(flush_vdev(&boot_ep.handle, 0), 0);
    boot_ep.handle.fail("parity-0".into()).unwrap();
    stop_clean(boot_ep);

    let ep_spare = fx_ep._dir.path().join("p0_epoch_spare.img");
    make_sparse(&ep_spare, fs::metadata(&fx_ep.p0).unwrap().len());
    let lock = open_exclusive_backing::<ReadWrite>(&ep_spare).unwrap();
    let ep_plan = plan_gpt_member(
        &ep_spare,
        lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        "eppool",
    )
    .unwrap();
    let ep_fmt = commit_gpt_member(&ep_spare, &lock, &ep_plan).unwrap();
    let ep_p1_start = ep_fmt.payload_start;
    let ep_part_uuid = ep_fmt.part_uuid;
    let ep_meta_part_uuid = ep_fmt.meta_part_uuid;
    let ep_iparams = intent_params_with_epoch(
        *fx_ep.array_guid.as_bytes(),
        *ep_part_uuid.as_bytes(),
        fx_ep.region_size,
        fx_ep.p1_len,
        0,
    );
    drop(ep_fmt);
    drop(lock);
    format_host_intent_file(
        &pool_intent_path(
            &fx_ep.pools_dir,
            &fx_ep.array_guid.to_hex(),
            &ep_part_uuid.to_hex(),
        ),
        &ep_iparams,
    )
    .unwrap();
    // Poison offset 0 on ep_spare, yet set cursor_bytes = 64 KiB with wrong parity_epoch.
    {
        let sf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&ep_spare)
            .unwrap();
        sf.write_all_at(&[0xDEu8; 8192], ep_p1_start).unwrap();
        sf.sync_all().unwrap();
    }
    {
        let ep_rstate_path = checkpoints_path(&fx_ep.pools_dir, &fx_ep.array_guid.to_hex());
        let cfg = read_verified_config_img(&fx_ep.cfg_img).unwrap();
        let p0_m = cfg
            .meta
            .members
            .iter()
            .find(|mm| mm.label() == "parity-0")
            .unwrap();
        write_checkpoints(
            &ep_rstate_path,
            &TaskCheckpoints::single(
                ferraid_core::meta::PoolGuid::try_new(fx_ep.array_guid).unwrap(),
                TaskCheckpoint {
                    task_kind: TaskKind::ReplaceParity,
                    clean_pause: true,
                    phase: 0,
                    old_part_uuid: p0_m.part_uuid,
                    new_part_uuid: ep_part_uuid,
                    new_meta_part_uuid: ep_meta_part_uuid,
                    new_intent_part_uuid: None,
                    cursor_bytes: 16 * 4096,
                    parity_epoch: p0_m.parity_epoch() + 99,
                },
            ),
        )
        .unwrap();
    }
    let boot_ep_res = spawn_with_options(ep_opts).unwrap();
    boot_ep_res.waiter.wait().unwrap();
    assert_eq!(
        wait_job_kind_done(&boot_ep_res.handle, OpKind::SyncParity).terminal,
        JobTerminalState::Succeeded
    );
    boot_ep_res.handle.fail("data-0".into()).unwrap();
    let (r0, b0) = read_vdev(&boot_ep_res.handle, 0, 0, 8192);
    assert_eq!(r0, 8192);
    assert_eq!(
        b0.unwrap(),
        vec![0x7E; 8192],
        "epoch mismatch fence must restart from offset 0 and heal poisoned parity"
    );
    stop_clean(boot_ep_res);
}

#[test]
fn dedicated_intent_partition_and_crashed_parity_rebuild_fences_via_witness() {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let q0 = dir.path().join("q0.img");
    let nvme = dir.path().join("nvme_intent.img");

    let lbs: u64 = 512;
    let region: u64 = 64 << 10;
    let disk_len: u64 = 24 << 20;
    let p0_disk_len: u64 = 32 << 20;
    for p in [&d0, &d1, &q0] {
        make_sparse(p, disk_len);
    }
    make_sparse(&p0, p0_disk_len);
    make_sparse(&nvme, 4 << 20);

    let array_guid = generate_guid().unwrap();

    let mut members = Vec::new();
    let mut mirror_replicas = Vec::new();
    for (i, path) in [&d0, &d1].iter().enumerate() {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Data,
            true,
            "p2intent",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        let meta_pu = fmt.meta_part_uuid.unwrap();
        mirror_replicas.push((fmt.meta_slice.unwrap(), ReplicaId::Disk(meta_pu)));
        members.push(MemberMeta::new_data(
            fmt.part_uuid,
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            fmt.usable_bytes,
            fmt.meta_part_uuid,
        ));
    }
    let usable = members[0].usable_bytes;

    // Format p0 with 3 partitions: P1 parity, P2 meta, P3 FERRAID_INTENT_TYPE_GUID (OnDisk).
    let p0_intent_uuid_raw = generate_gpt_uuid().unwrap();
    let p0_specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: (1 << 20) / lbs,
            last_lba: ((1 << 20) + usable) / lbs - 1,
            attributes: 0,
            name: "ferraid-parity".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: ((1 << 20) + usable) / lbs,
            last_lba: ((1 << 20) + usable + DEFAULT_META_PARTITION_BYTES) / lbs - 1,
            attributes: 0,
            name: "ferraid-meta".into(),
        },
        GptPartition {
            part_num: 3,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: p0_intent_uuid_raw,
            first_lba: ((1 << 20) + usable + DEFAULT_META_PARTITION_BYTES) / lbs,
            last_lba: ((1 << 20) + usable + DEFAULT_META_PARTITION_BYTES + (2 << 20)) / lbs - 1,
            attributes: 0,
            name: "ferraid-intent-p0".into(),
        },
    ];
    let p0_f = OpenOptions::new().read(true).write(true).open(&p0).unwrap();
    let p0_tbl = write_gpt_layout(
        &p0_f,
        p0_disk_len,
        lbs,
        generate_gpt_uuid().unwrap(),
        &p0_specs,
    )
    .unwrap();
    let p0_p1 = p0_tbl
        .find_unique_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)
        .unwrap();
    let p0_p2 = p0_tbl
        .find_unique_by_type(&FERRAID_META_TYPE_GUID_BYTES)
        .unwrap();
    let p0_p3 = p0_tbl
        .find_unique_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES)
        .unwrap();
    let p0_fdev = FileDev::open(&p0, true).unwrap();
    let p0_p2_slice = p0_fdev
        .slice(p0_p2.start_bytes(lbs), p0_p2.len_bytes(lbs))
        .unwrap();
    let p0_p3_slice = p0_fdev
        .slice(p0_p3.start_bytes(lbs), p0_p3.len_bytes(lbs))
        .unwrap();
    let p0_iparams = intent_params_with_epoch(
        *array_guid.as_bytes(),
        p0_p1.part_uuid_guid().0,
        region,
        usable,
        0,
    );
    smol::block_on(crate::disk::member_format::format_parity_intent(
        p0_p3_slice,
        &p0_iparams,
    ))
    .unwrap();
    let p0_meta_pu = p0_p2.meta_part_uuid().unwrap();
    mirror_replicas.push((p0_p2_slice, ReplicaId::Disk(p0_meta_pu)));
    members.push(MemberMeta::new_parity(
        p0_p1.payload_part_uuid().unwrap(),
        ParityKind::P,
        MemberState::Ok,
        p0_p1.len_bytes(lbs),
        0,
        Some(p0_meta_pu),
        Some(p0_p3.intent_part_uuid().unwrap()),
    ));

    // Format q0 with standard GPT P1+P2, and dedicated FERRAID_INTENT_TYPE_GUID on nvme_intent.img (External).
    let q0_lock = open_exclusive_backing::<ReadWrite>(&q0).unwrap();
    let q0_plan = plan_gpt_member(
        &q0,
        q0_lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        "p2intent",
    )
    .unwrap();
    let q0_fmt = commit_gpt_member(&q0, &q0_lock, &q0_plan).unwrap();
    drop(q0_lock);
    let nvme_specs = vec![GptPartition {
        part_num: 1,
        type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid().unwrap(),
        first_lba: (1 << 20) / lbs,
        last_lba: (3 << 20) / lbs - 1,
        attributes: 0,
        name: "ferraid-intent-q0".into(),
    }];
    let nvme_f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&nvme)
        .unwrap();
    let nvme_tbl = write_gpt_layout(
        &nvme_f,
        4 << 20,
        lbs,
        generate_gpt_uuid().unwrap(),
        &nvme_specs,
    )
    .unwrap();
    let nvme_p1 = nvme_tbl
        .find_unique_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES)
        .unwrap();
    let nvme_fdev = FileDev::open(&nvme, true).unwrap();
    let nvme_slice = nvme_fdev
        .slice(nvme_p1.start_bytes(lbs), nvme_p1.len_bytes(lbs))
        .unwrap();
    let q0_iparams = intent_params_with_epoch(
        *array_guid.as_bytes(),
        *q0_fmt.part_uuid.as_bytes(),
        region,
        usable,
        0,
    );
    smol::block_on(crate::disk::member_format::format_parity_intent(
        nvme_slice,
        &q0_iparams,
    ))
    .unwrap();
    let q0_meta_pu = q0_fmt.meta_part_uuid.unwrap();
    mirror_replicas.push((q0_fmt.meta_slice.unwrap(), ReplicaId::Disk(q0_meta_pu)));
    members.push(MemberMeta::new_parity(
        q0_fmt.part_uuid,
        ParityKind::Q,
        MemberState::Ok,
        q0_fmt.usable_bytes,
        0,
        q0_fmt.meta_part_uuid,
        Some(nvme_p1.intent_part_uuid().unwrap()),
    ));

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("p2intent").unwrap(),
        region_size: region,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    meta.validate().unwrap();
    let cfg_img = host_config_path(&pools_dir.join(array_guid.to_hex()));
    create_or_ensure_config_img(&cfg_img).unwrap();
    mirror_replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(mirror_replicas, meta)).unwrap();

    // Boot cleanly, write region 0, and simulate failing parity-0.
    let mut opts = StartOptions::for_pool("p2intent");
    opts.host_config_dir = Some(pools_dir.clone());
    opts.scan = ScanConfig::only_dir(dir.path());
    let boot = spawn_with_options(opts.clone()).unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x11, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    boot.handle.fail("parity-0".into()).unwrap();
    // Write NEW data to region 0 while parity-0 is failed, then stop_unclean WITHOUT settling so
    // witness q0 preserves dirty bit 0 across reboot!
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x99, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    stop_unclean(boot);

    // Prepare a parity-0 spare whose region 0 parity is poisoned with zeros, plus a crashed
    // (`clean_pause = false`, cursor = 64 KiB) rebuild.state. Witness q0 has region 0 dirty,
    // so boot must compute RecomputeRegionsThenResume { regions: [0], cursor_bytes: 65536 }
    // and recompute region 0 on p0_spare!
    let p0_spare = dir.path().join("p0_crash_spare.img");
    make_sparse(&p0_spare, disk_len);
    let sp_lock = open_exclusive_backing::<ReadWrite>(&p0_spare).unwrap();
    let sp_plan = plan_gpt_member(
        &p0_spare,
        sp_lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        "p2intent",
    )
    .unwrap();
    let sp_fmt = commit_gpt_member(&p0_spare, &sp_lock, &sp_plan).unwrap();
    let sp_part_uuid = sp_fmt.part_uuid;
    let sp_meta_part_uuid = sp_fmt.meta_part_uuid;
    drop(sp_fmt);
    drop(sp_lock);
    let sp_iparams = intent_params_with_epoch(
        *array_guid.as_bytes(),
        *sp_part_uuid.as_bytes(),
        region,
        usable,
        0,
    );
    format_host_intent_file(
        &pool_intent_path(&pools_dir, &array_guid.to_hex(), &sp_part_uuid.to_hex()),
        &sp_iparams,
    )
    .unwrap();
    let cfg = read_verified_config_img(&cfg_img).unwrap();
    let p0_m = cfg
        .meta
        .members
        .iter()
        .find(|mm| mm.label() == "parity-0")
        .unwrap();
    write_checkpoints(
        &checkpoints_path(&pools_dir, &array_guid.to_hex()),
        &TaskCheckpoints::single(
            ferraid_core::meta::PoolGuid::try_new(array_guid).unwrap(),
            TaskCheckpoint {
                task_kind: TaskKind::ReplaceParity,
                clean_pause: false,
                phase: 0,
                old_part_uuid: p0_m.part_uuid,
                new_part_uuid: sp_part_uuid,
                new_meta_part_uuid: sp_meta_part_uuid,
                new_intent_part_uuid: None,
                cursor_bytes: 16 * 4096,
                parity_epoch: p0_m.parity_epoch(),
            },
        ),
    )
    .unwrap();

    let boot2 = spawn_with_options(opts).unwrap();
    boot2.waiter.wait().unwrap();
    assert_eq!(
        wait_job_kind_done(&boot2.handle, OpKind::SyncParity).terminal,
        JobTerminalState::Succeeded
    );
    // Fail BOTH data-0 AND parity-1 so only parity-0 remains to reconstruct data-0 region 0!
    boot2.handle.fail("data-0".into()).unwrap();
    boot2.handle.fail("parity-1".into()).unwrap();
    let (r, bytes) = read_vdev(&boot2.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(
        bytes.unwrap(),
        vec![0x99; 8192],
        "crashed parity rebuild fence must recompute witness dirty region 0 onto spare p0"
    );
    stop_clean(boot2);
}

#[test]
fn guest_read_absorbed_disk_failure_publishes_health_immediately_without_tick() {
    let fx = create_gpt_fixture_2p("absorbed_fail_snap", "afsnap");
    let mut opts = StartOptions::for_pool("afsnap");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    // Write a known pattern to vdev 1 (`d1`) and flush it cleanly so both P and Q hold it.
    let off = 8 * 4096;
    assert_eq!(write_vdev(&boot.handle, 1, off, 0xA7, 4096), 4096);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    // Truncate BOTH `d1` and `p0` behind the coordinator's open fds:
    // - `d1`'s initial healthy read hits short-read EIO and enters sector self-healing;
    // - reconstruction reads `p0` first, which hits short-read EIO and transitions
    //   `Parity(0)` to `Failed` immediately while falling back to `q0`;
    // - self-heal rewrites `[0xA7; 4096]` to `d1`, flushes, and verifies, keeping
    //   `Data(1)` `Healthy` while `result == 4096 > 0` and `is_degraded_read == false`.
    OpenOptions::new()
        .write(true)
        .open(&fx.d1)
        .unwrap()
        .set_len(0)
        .unwrap();
    OpenOptions::new()
        .write(true)
        .open(&fx.p0)
        .unwrap()
        .set_len(0)
        .unwrap();

    let (rc, got) = read_vdev(&boot.handle, 1, off, 4096);
    assert_eq!(rc, 4096, "parity fallback must reconstruct read cleanly");
    assert_eq!(got.as_deref(), Some(&[0xA7; 4096][..]));

    // Immediately querying status (with NO sleep or HousekeepingTick wait) must
    // already report `Parity(0)` as Failed, `Data(1)` as Healthy (self-healed),
    // and the array as Degraded.
    let st = boot.handle.status().unwrap();
    let p0_health = st
        .members
        .iter()
        .find(|m| m.dref == DiskRef::Parity(0))
        .map(|m| m.health);
    let d1_health = st
        .members
        .iter()
        .find(|m| m.dref == DiskRef::Data(1))
        .map(|m| m.health);
    assert_eq!(p0_health, Some(DiskHealth::Failed));
    assert_eq!(d1_health, Some(DiskHealth::Healthy));
    assert_eq!(st.state, ArrayState::Degraded);

    // Proving `d1` actually self-healed on disk: fail `q0` too (zero parity left)
    // and re-read `d1` directly — it still serves `[0xA7; 4096]`.
    boot.handle.fail("parity-1".into()).unwrap();
    let (rc2, got2) = read_vdev(&boot.handle, 1, off, 4096);
    assert_eq!(rc2, 4096);
    assert_eq!(got2.as_deref(), Some(&[0xA7; 4096][..]));

    stop_unclean(boot);
}

fn assert_flock_held(path: &Path, ctx: &str) {
    let err = FileDev::open_locked(path).err().unwrap_or_else(|| {
        panic!(
            "{ctx}: expected exclusive flock held on {}, but open_locked succeeded",
            path.display()
        )
    });
    assert_eq!(
        err.kind(),
        std::io::ErrorKind::WouldBlock,
        "{ctx}: expected WouldBlock on {}, got {err}",
        path.display()
    );
}

fn assert_flock_released(path: &Path, ctx: &str) {
    FileDev::open_locked(path).unwrap_or_else(|e| {
        panic!(
            "{ctx}: expected exclusive flock released on {}, got {e}",
            path.display()
        )
    });
}

#[test]
fn fail_then_immediate_reattach_holds_flock_from_open() {
    let fx = create_gpt_fixture("w36_reattach", "reattpool");
    let mut opts = StartOptions::for_pool("reattpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x4B, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 0, 0xB4, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    assert_flock_held(&fx.d0, "healthy d0");
    assert_flock_held(&fx.p0, "healthy p0");

    // 1. Fail data disk `data-0`: its fd/flock releases immediately, external lock
    //    contention fails reattach at open time, and immediate reattach holds
    //    exclusive flock from open time.
    boot.handle.fail("data-0".into()).unwrap();
    assert_flock_released(&fx.d0, "failed d0");

    let ext_lock = FileDev::open_locked(&fx.d0).unwrap();
    let busy_err = boot.handle.reattach("data-0".into()).unwrap_err();
    assert!(
        format!("{busy_err:#}").contains("locked by another running ferraid process"),
        "expected flock contention error at open time, got: {busy_err:#}"
    );
    drop(ext_lock);

    boot.handle.reattach("data-0".into()).unwrap();
    assert_flock_held(&fx.d0, "reattaching d0 from open");
    let rep_d0 = wait_rebuild_done(&boot.handle);
    assert_eq!(
        rep_d0.terminal,
        JobTerminalState::Succeeded,
        "d0 reattach failed: {rep_d0:?}"
    );
    assert_flock_held(&fx.d0, "reattached healthy d0");
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);

    // 2. Same lifecycle for parity disk `parity-0`.
    boot.handle.fail("parity-0".into()).unwrap();
    assert_flock_released(&fx.p0, "failed p0");

    let ext_lock = FileDev::open_locked(&fx.p0).unwrap();
    let busy_err = boot.handle.reattach("parity-0".into()).unwrap_err();
    assert!(
        format!("{busy_err:#}").contains("locked by another running ferraid process"),
        "expected flock contention error on parity at open time, got: {busy_err:#}"
    );
    drop(ext_lock);

    boot.handle.reattach("parity-0".into()).unwrap();
    assert_flock_held(&fx.p0, "reattaching p0 from open");
    let rep_p0 = wait_job_kind_done(&boot.handle, OpKind::SyncParity);
    assert_eq!(
        rep_p0.terminal,
        JobTerminalState::Succeeded,
        "p0 reattach failed: {rep_p0:?}"
    );
    assert_flock_held(&fx.p0, "reattached healthy p0");
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);

    // Verify rebuilt parity reconstructs data-0 accurately.
    boot.handle.fail("data-0".into()).unwrap();
    let (rc, got) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0x4B; 8192][..]));

    // 3. Stop with data-0 Failed in config, then boot degraded with data-0 present:
    //    `Failed` data-0 drops its fd/flock immediately at boot (parity is
    //    authoritative) so immediate `reattach("data-0")` succeeds with flock
    //    held from open.
    stop_clean(boot);
    let boot2 = spawn_with_options({
        let mut opts = StartOptions::for_pool("reattpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.allow_missing_disks = true;
        opts
    })
    .unwrap();
    boot2.waiter.wait().unwrap();
    assert_flock_released(&fx.d0, "after boot recovery of present-Failed d0");
    boot2.handle.reattach("data-0".into()).unwrap();
    assert_flock_held(&fx.d0, "reattaching boot-failed d0 from open");
    let rep_boot_d0 = wait_rebuild_done(&boot2.handle);
    assert_eq!(
        rep_boot_d0.terminal,
        JobTerminalState::Succeeded,
        "boot-failed d0 reattach failed: {rep_boot_d0:?}"
    );
    assert_eq!(boot2.handle.status().unwrap().state, ArrayState::Healthy);

    stop_clean(boot2);
}

#[test]
fn reattach_healthy_disk_fails_fast_with_not_failed() {
    let fx = create_gpt_fixture("w36_healthy_reattach", "healthypool");
    let mut opts = StartOptions::for_pool("healthypool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    for disk in ["data-0", "parity-0"] {
        let err = boot.handle.reattach(disk.into()).unwrap_err();
        assert!(
            format!("{err:#}").contains("not failed"),
            "expected 'not failed' for healthy {disk}, got: {err:#}"
        );
    }

    assert_flock_held(&fx.d0, "still-healthy d0 after rejected reattach");
    assert_flock_held(&fx.p0, "still-healthy p0 after rejected reattach");
    let st = boot.handle.status().unwrap();
    assert_eq!(st.state, ArrayState::Healthy);
    assert_eq!(
        st.metadata,
        MetadataStatus {
            config_placement: ConfigPlacement::OnDisk,
            disk_copies: 3,
            host_config_paths: vec![fx.cfg_img.display().to_string()],
            intent_dir: Some(fx.pools_dir.display().to_string()),
        }
    );

    stop_clean(boot);
}

#[test]
fn cancel_rebuild_then_immediate_reattach_holds_flock_from_open() {
    let fx = create_gpt_fixture_sized("w36_cancel_reattach", "cancelpool", 4 << 20, 64 << 10);
    let gate = TestRebuildGate::new_held();
    let mut opts = StartOptions::for_pool("cancelpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.test_rebuild_gate = Some(gate.clone());
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    for (name, path, op_kind) in [
        ("data-0", &fx.d0, OpKind::Rebuild),
        ("parity-0", &fx.p0, OpKind::SyncParity),
    ] {
        gate.hold();
        boot.handle.fail(name.into()).unwrap();
        assert_flock_released(path, &format!("failed {name}"));

        boot.handle.reattach(name.into()).unwrap();
        assert_flock_held(path, &format!("initial reattach {name}"));

        boot.handle.job_control(op_kind, JobAction::Cancel).unwrap();
        let cancelled = wait_job_kind_done(&boot.handle, op_kind);
        assert_eq!(
            cancelled.terminal,
            JobTerminalState::Cancelled,
            "expected cancelled rebuild for {name}, got {cancelled:?}"
        );
        assert_flock_released(path, &format!("cancelled rebuild {name}"));

        // Verify exclusive flock contention is caught on immediate reattach,
        // then dropping the external lock lets immediate reattach succeed.
        let ext_lock = FileDev::open_locked(path).unwrap();
        let busy_err = boot.handle.reattach(name.into()).unwrap_err();
        assert!(
            format!("{busy_err:#}").contains("locked by another running ferraid process"),
            "expected flock contention after cancel for {name}, got: {busy_err:#}"
        );
        drop(ext_lock);

        gate.release();
        boot.handle.reattach(name.into()).unwrap();
        assert_flock_held(path, &format!("reattached {name} after cancel"));
        let done = wait_job_kind_done(&boot.handle, op_kind);
        assert_eq!(
            done.terminal,
            JobTerminalState::Succeeded,
            "reattach {name} after cancel failed: {done:?}"
        );
        assert_flock_held(path, &format!("healthy {name} after rebuild"));
        assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);
    }

    stop_clean(boot);
}

#[test]
fn online_disk_replace_force_overwrites_foreign_xfs_and_gpt_while_unforced_fails() {
    let fx = create_gpt_fixture("p1_3_force", "forcepool");
    let file_len = fs::metadata(&fx.d0).unwrap().len();
    let mut opts = StartOptions::for_pool("forcepool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    assert_eq!(write_vdev(&boot.handle, 0, 0, 0xC3, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 0, 0x3C, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    // 1. Replace failed data-0 onto a spare carrying a foreign XFS superblock.
    boot.handle.fail("data-0".into()).unwrap();
    let xfs_spare = fx._dir.path().join("xfs_foreign_spare.img");
    make_sparse(&xfs_spare, file_len);
    {
        let f = OpenOptions::new().write(true).open(&xfs_spare).unwrap();
        f.write_all_at(b"XFSB", 0).unwrap();
        f.sync_all().unwrap();
    }

    let action_xfs = PlanAction::DiskReplace {
        disk: "data-0".into(),
        new_dev: xfs_spare.display().to_string(),
    };
    let plan_xfs = boot
        .handle
        .preview_plan_rpc(action_xfs.clone())
        .unwrap()
        .expect("preview for foreign XFS spare must succeed");
    assert!(
        plan_xfs.required_confirmations.force,
        "foreign XFS spare must require --force confirmation"
    );

    // Unforced Execute fails plan confirmation; direct replace (force=false)
    // fails preflight.
    let exec_unforced = boot
        .handle
        .execute_rpc(
            action_xfs.clone(),
            plan_xfs.target_fingerprint.clone(),
            plan_xfs.config_seqno,
            ConfirmFlags {
                force: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        matches!(
            exec_unforced,
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ref message,
            }) if message.contains("force")
        ),
        "Execute without force must reject foreign XFS spare, got {exec_unforced:?}"
    );
    let rep_unforced_err = boot
        .handle
        .replace("data-0".into(), xfs_spare.clone())
        .unwrap_err();
    assert!(
        matches!(
            rep_unforced_err.downcast_ref::<CoordRpcError>(),
            Some(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ),
        "direct replace (force=false) must return CoordRpcError::InvalidState, got {rep_unforced_err:#}"
    );

    // Forced Execute threads `confirm.force = true` all the way into preflight
    // and starts the rebuild.
    let exec_xfs = boot
        .handle
        .execute_rpc(
            action_xfs,
            plan_xfs.target_fingerprint,
            plan_xfs.config_seqno,
            ConfirmFlags {
                force: true,
                ..Default::default()
            },
        )
        .unwrap()
        .expect("Execute with force=true must accept foreign XFS spare");
    assert!(matches!(
        exec_xfs,
        ExecuteOutcome::Accepted { job }
            if job.kind == OpKind::Rebuild && job.boot_id == boot.boot_id && job.job_id >= 1
    ));
    let rep_xfs = wait_rebuild_done(&boot.handle);
    assert_eq!(
        rep_xfs.terminal,
        JobTerminalState::Succeeded,
        "forced XFS spare rebuild failed: {rep_xfs:?}"
    );
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);
    let (rc, got) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0xC3; 8192][..]));

    // 2. Replace failed parity-0 onto a spare carrying a foreign GPT partition table.
    boot.handle.fail("parity-0".into()).unwrap();
    let gpt_spare = fx._dir.path().join("gpt_foreign_spare.img");
    make_sparse(&gpt_spare, file_len);
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&gpt_spare)
            .unwrap();
        let part = GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: 2048,
            last_lba: 4095,
            attributes: 0,
            name: "foreign-linux".into(),
        };
        write_gpt_layout(&f, file_len, 512, generate_gpt_uuid().unwrap(), &[part]).unwrap();
        f.sync_all().unwrap();
    }

    let action_gpt = PlanAction::DiskReplace {
        disk: "parity-0".into(),
        new_dev: gpt_spare.display().to_string(),
    };
    let plan_gpt = boot
        .handle
        .preview_plan_rpc(action_gpt.clone())
        .unwrap()
        .expect("preview for foreign GPT spare must succeed");
    assert!(
        plan_gpt.required_confirmations.force,
        "foreign GPT spare must require --force confirmation"
    );
    let gpt_unforced_err = boot
        .handle
        .replace("parity-0".into(), gpt_spare.clone())
        .unwrap_err();
    assert!(
        matches!(
            gpt_unforced_err.downcast_ref::<CoordRpcError>(),
            Some(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ),
        "unforced replace must return CoordRpcError::InvalidState, got {gpt_unforced_err:#}"
    );

    let exec_gpt = boot
        .handle
        .execute_rpc(
            action_gpt,
            plan_gpt.target_fingerprint,
            plan_gpt.config_seqno,
            ConfirmFlags {
                force: true,
                ..Default::default()
            },
        )
        .unwrap()
        .expect("Execute with force=true must accept foreign GPT spare");
    assert!(matches!(
        exec_gpt,
        ExecuteOutcome::Accepted { job }
            if job.kind == OpKind::SyncParity && job.boot_id == boot.boot_id && job.job_id >= 1
    ));
    let rep_gpt = wait_job_kind_done(&boot.handle, OpKind::SyncParity);
    assert_eq!(
        rep_gpt.terminal,
        JobTerminalState::Succeeded,
        "forced GPT spare rebuild failed: {rep_gpt:?}"
    );
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);

    stop_clean(boot);
}

/// Build an in-process [`CoordState`] on caller-owned reactor/executor/doorbell
/// (with initial recovery aborted) for deterministic unreconciled-state tests.
pub(super) fn build_inprocess_coord_state(
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> Rc<CoordState> {
    let boot = assemble_core(opts, reactor, exe, channel, doorbell_buf).unwrap();
    let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
    let region_size = boot.core.layout().region_size();
    let boot_host_path = boot.config.host_path();
    let placeholder_metadata = config::compute_metadata_status(
        boot.info.meta.config_placement,
        boot.config.disk_replica_count(),
        boot_host_path.as_deref(),
        &boot.boot_ctx.intent_log_dir,
    );
    let peek = PeekHandle::new(CoreSnapshot::placeholder(
        boot.boot_ctx.boot_id,
        boot.boot_ctx.started_at,
        &boot.info.meta,
        boot.info.seqno,
        boot.core.stats(),
        region_size,
        boot.boot_ctx.parity_cover,
        placeholder_metadata,
        boot.boot_ctx.read_only,
    ));
    let transitions =
        TransitionTracker::new(ArrayState::Healthy, boot.core.failed_disk_count(), n_parity);
    let jobs = JobRegistry::new(boot.boot_ctx.boot_id, region_size);
    jobs.recovery.abort();
    Rc::new(CoordState {
        core: boot.core,
        exe: Rc::clone(exe),
        reactor: reactor.clone(),
        doorbell: channel.doorbell(),
        inflight: Rc::new(Cell::new(0usize)),
        config: boot.config,
        members: RefCell::new(boot.members),
        jobs,
        transitions,
        boot: boot.boot_ctx,
        peek,
        dev_telemetry: boot.dev_telemetry,
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        ublk_json_path: RefCell::new(None),
        late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
        telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
        rebuild_target: RefCell::new(None),
        pending_clear_data: RefCell::new(Vec::new()),
        pending_sync_parity: RefCell::new(Vec::new()),
        last_sweep: RefCell::new(boot.last_sweep),
    })
}

#[test]
fn on_replace_preflight_failure_preserves_old_replica_in_config_manager() {
    let fx = create_gpt_fixture("p1_4_preflight", "prefpool");
    let file_len = fs::metadata(&fx.d0).unwrap().len();
    let mut opts = StartOptions::for_pool("prefpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    let (_, d0_guid, _) = state.resolve("data-0").unwrap();
    let d0_pu = ferraid_core::meta::PayloadPartUuid::try_new(d0_guid).unwrap();
    assert_eq!(state.config.disk_replica_count(), 3);
    assert!(state.config.contains_disk_replica(d0_pu));

    // Simulate runtime failure before config reconciliation commits: `data-0`
    // is Failed in ArrayCore, while its GPT metadata replica is still tracked
    // in `ConfigManager`.
    state.core.fail_disk(DiskRef::Data(0));

    // Spare carrying a foreign XFS superblock fails preflight with `force = false`.
    let foreign_spare = fx._dir.path().join("p1_4_foreign_spare.img");
    make_sparse(&foreign_spare, file_len);
    {
        let f = OpenOptions::new().write(true).open(&foreign_spare).unwrap();
        f.write_all_at(b"XFSB", 0).unwrap();
        f.sync_all().unwrap();
    }

    let (done_tx, done_rx) = mpsc::channel();
    state.dispatch_action(
        PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: foreign_spare.display().to_string(),
        },
        false,
        done_tx,
    );

    // Pump local executor + reactor until the offloaded preflight task replies.
    let res = loop {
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
    while exe.try_tick() {}

    let err = res.expect_err("unforced replace onto foreign XFS spare must fail preflight");
    let err_msg = match err {
        super::mailbox::CoordRpcError::Error { message, .. } => message,
        other => panic!("expected CoordRpcError::Error, got {other:?}"),
    };
    let lower = err_msg.to_ascii_lowercase();
    assert!(
        !lower.contains("resyncing")
            && (lower.contains("xfs") || lower.contains("foreign") || lower.contains("signature")),
        "expected foreign filesystem/preflight rejection, got: {err_msg}"
    );
    assert!(
        state.config.contains_disk_replica(d0_pu),
        "failed preflight must NOT prematurely remove old_guid's replica from ConfigManager"
    );
    assert_eq!(
        state.config.disk_replica_count(),
        3,
        "all 3 disk config replicas must remain intact after preflight failure"
    );

    // Drain any armed doorbell before dropping `doorbell_buf` / `reactor`.
    reactor.cancel_and_drain();
}

#[test]
fn spawn_with_options_preserves_typed_errors_across_boot_channels() {
    use crate::disk::assemble::AssembleError;
    use crate::disk::device::BackingOpenError;
    use crate::disk::select::PoolSelectError;

    let fx = create_gpt_fixture("boot_err_typed", "typedpool");

    // 1. Foreign pool error preserves BootError(Assemble) -> AssembleError::ForeignPool.
    let empty_host = fx._dir.path().join("empty_host");
    let foreign_err = match spawn_with_options({
        let mut o = StartOptions::for_pool("typedpool");
        o.host_config_dir = Some(empty_host);
        o.scan = fx.scan();
        o
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("foreign pool must fail")
        }
        Err(e) => e,
    };
    let boot_err = foreign_err
        .downcast_ref::<BootError>()
        .expect("spawn_with_options error must downcast to BootError");
    assert_eq!(boot_err.phase, BootPhase::Assemble);
    assert!(matches!(
        boot_err.find_source::<AssembleError>(),
        Some(AssembleError::ForeignPool { .. })
    ));
    assert!(
        foreign_err.chain().any(|c| matches!(
            c.downcast_ref::<AssembleError>(),
            Some(AssembleError::ForeignPool { .. })
        )),
        "err.chain() must traverse BootError -> AssembleError: {foreign_err:#}"
    );

    // 2. Active member flock contention preserves BootError -> AssembleError::LockContention -> BackingOpenError::FlockContention.
    let _held = open_exclusive_backing::<ReadWrite>(&fx.d0).unwrap();
    let busy_err = match spawn_with_options({
        let mut o = StartOptions::for_pool("typedpool");
        o.host_config_dir = Some(fx.pools_dir.clone());
        o.scan = fx.scan();
        o
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("locked member must fail")
        }
        Err(e) => e,
    };
    assert!(
        busy_err.chain().any(|c| matches!(
            c.downcast_ref::<AssembleError>(),
            Some(AssembleError::LockContention(_))
        )),
        "err.chain() must contain AssembleError::LockContention: {busy_err:#}"
    );
    assert!(
        busy_err.chain().any(|c| matches!(
            c.downcast_ref::<BackingOpenError>(),
            Some(BackingOpenError::FlockContention { .. })
        )),
        "err.chain() must contain BackingOpenError::FlockContention: {busy_err:#}"
    );
    drop(_held);

    // 3. Unknown pool selector preserves BootError -> PoolSelectError::NotFound.
    let missing_err = match spawn_with_options({
        let mut o = StartOptions::for_pool("nonexistent-pool");
        o.host_config_dir = Some(fx.pools_dir.clone());
        o.scan = fx.scan();
        o
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("missing pool must fail")
        }
        Err(e) => e,
    };
    assert!(
        missing_err.chain().any(|c| matches!(
            c.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::NotFound(_))
        )),
        "err.chain() must contain PoolSelectError::NotFound: {missing_err:#}"
    );
}

fn assert_file_all_zero(path: &Path, expected_len: u64) {
    use std::io::Read;

    let mut f = File::open(path).expect("open spare for zero check");
    let mut buf = vec![0u8; 1 << 20];
    let mut off: u64 = 0;
    loop {
        let n = f.read(&mut buf).expect("read spare");
        if n == 0 {
            break;
        }
        if let Some(i) = buf[..n].iter().position(|&b| b != 0) {
            panic!(
                "spare {} has a non-zero byte at offset {} — a rejected replace must write \
                 nothing to it",
                path.display(),
                off + i as u64
            );
        }
        off += n as u64;
    }
    assert_eq!(
        off,
        expected_len,
        "spare {} length changed from {expected_len} to {off} bytes",
        path.display()
    );
}

#[test]
fn replace_healthy_member_rejected_without_side_effects() {
    let fx = create_gpt_fixture("replace_healthy_rej", "rephealthy");
    let file_len = fs::metadata(&fx.d1).unwrap().len();
    let spare = fx._dir.path().join("spare_data1.img");
    make_sparse(&spare, file_len);

    let mut opts = StartOptions::for_pool("rephealthy");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    {
        let boot = spawn_with_options(opts.clone()).unwrap();
        boot.waiter.wait().unwrap();

        assert_eq!(write_vdev(&boot.handle, 1, 4096, 0x5C, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 1), 0);
        let seq_before = boot.handle.status().unwrap().config_seqno;

        for member in ["data-1", "parity-0"] {
            let err = boot
                .handle
                .replace(member.into(), spare.clone())
                .expect_err("replace of a healthy member must be rejected");
            assert!(
                matches!(
                    err.downcast_ref::<CoordRpcError>(),
                    Some(CoordRpcError::Error {
                        code: RpcErrorCode::InvalidState,
                        ..
                    })
                ),
                "expected InvalidState CoordRpcError for healthy {member}, got: {err:#}"
            );
            assert!(
                format!("{err:#}").contains("not failed"),
                "unexpected rejection message for healthy {member}: {err:#}"
            );
        }

        // Coordinator stays live, healthy members stay locked and untouched, and
        // no rebuild op or completed job history is recorded.
        let snap = boot.handle.status().unwrap();
        assert!(
            snap.op(OpKind::Rebuild).is_none(),
            "no rebuild may be in flight after a rejection, got {:?}",
            snap.ops
        );
        assert!(
            snap.last_job(OpKind::Rebuild).is_none(),
            "a rejection is not a run: recent Rebuild must stay empty, got {:?}",
            snap.last_job(OpKind::Rebuild)
        );
        assert_eq!(snap.state, ArrayState::Healthy);
        assert_eq!(snap.config_seqno, seq_before);
        assert!(
            snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
            "all members must stay healthy, got {:?}",
            snap.members
        );
        assert_flock_held(&fx.d1, "healthy d1 after rejected replace");
        assert_flock_held(&fx.p0, "healthy p0 after rejected replace");

        let (rc, got) = read_vdev(&boot.handle, 1, 4096, 8192);
        assert_eq!(rc, 8192);
        assert_eq!(got.as_deref(), Some(&[0x5C; 8192][..]));

        stop_clean(boot);
    }

    // No durable side effect reached the spare or rebuild.state.
    assert_file_all_zero(&spare, file_len);
    let rstate_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
    assert!(
        !rstate_path.exists(),
        "a rejected replace must leave no rebuild.state file"
    );
    assert!(
        read_checkpoints(&rstate_path).unwrap().is_none(),
        "a rejected replace must leave no checkpoints.state"
    );

    // Clean restart sees all members Ok and intact data on data-1.
    let boot2 = spawn_with_options(opts).unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(outcome2.was_clean, "clean-stopped array must recover clean");
    assert_eq!(outcome2.recovered_regions, 0);
    assert!(
        boot2
            .meta
            .members
            .iter()
            .all(|m| m.state == MemberState::Ok),
        "all members must assemble Ok after rejected replace, got {:?}",
        boot2.meta.members
    );
    let (rc, got) = read_vdev(&boot2.handle, 1, 4096, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0x5C; 8192][..]));
    stop_clean(boot2);
}

pub(super) fn pump_inprocess_until<T>(
    exe: &smol::LocalExecutor<'_>,
    reactor: &UringReactor,
    channel: &DoorbellChannel<CoordMsg>,
    doorbell_buf: &mut Box<u64>,
    label: &str,
    mut poll: impl FnMut() -> Option<T>,
) -> T {
    use std::sync::atomic::{AtomicBool, Ordering};
    let timeout = Duration::from_secs(15);
    let deadline = std::time::Instant::now() + timeout;
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let doorbell = channel.doorbell();
    let _watchdog = smol::spawn(async move {
        smol::Timer::after(timeout).await;
        while !done_bg.load(Ordering::Relaxed) {
            doorbell.ring();
            smol::Timer::after(Duration::from_millis(100)).await;
        }
    });
    struct DoneGuard(Arc<AtomicBool>);
    impl Drop for DoneGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let _done_guard = DoneGuard(done);

    loop {
        assert!(
            std::time::Instant::now() < deadline,
            "in-process pump timed out waiting for {label}"
        );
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

#[test]
fn replace_while_rebuilding_rejected_and_first_rebuild_completes() {
    let fx = create_gpt_fixture_sized("replace_concurrent", "repbusy", 8 << 20, 64 << 10);
    let file_len = fs::metadata(&fx.d1).unwrap().len();
    let spare1 = fx._dir.path().join("spare1_data1.img");
    let spare2 = fx._dir.path().join("spare2_data1.img");
    make_sparse(&spare1, file_len);
    make_sparse(&spare2, file_len);

    let mut opts = StartOptions::for_pool("repbusy");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Initial boot + write marker + clean stop so the in-process coordinator
    // below starts on a cleanly synced pool with known payload on `data-1`.
    {
        let boot = spawn_with_options(opts.clone()).unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 1, 4096, 0x6D, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 1), 0);
        stop_clean(boot);
    }

    // Drive the concurrent-replace overlap deterministically on an in-process
    // coordinator so `drive_rebuild` is guaranteed suspended at the first batch
    // of SQEs when the second `replace` arrives.
    {
        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // 1. Fail `data-1` cleanly and persist the failure.
        let (fail_tx, fail_rx) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskFail {
                disk: "data-1".into(),
            },
            false,
            fail_tx,
        );
        let fail_res = pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "fail data-1",
            || fail_rx.try_recv().ok(),
        );
        assert!(
            matches!(fail_res, Ok(ExecuteOutcome::Ok)),
            "expected DiskFail Ok, got {fail_res:?}"
        );

        // 2. Start first replace onto `spare1` and stop pumping the instant the
        //    acceptance reply arrives (before submitting the first rebuild SQEs).
        let (acc_tx, acc_rx) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskReplace {
                disk: "data-1".into(),
                new_dev: spare1.display().to_string(),
            },
            false,
            acc_tx,
        );
        let acc_res = pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "first replace acceptance",
            || acc_rx.try_recv().ok(),
        );
        assert!(
            matches!(
                acc_res,
                Ok(ExecuteOutcome::Accepted { job })
                    if job.kind == OpKind::Rebuild
                        && job.boot_id == state.boot.boot_id
                        && job.job_id >= 1
            ),
            "first replace must be accepted with Rebuild job, got {acc_res:?}"
        );

        // Acceptance-before-reply: rebuild progress must be visible immediately
        // while `drive_rebuild` is deterministically suspended mid-rebuild.
        assert!(state.jobs.rebuild.running());
        let snap = state.peek.array_status();
        assert!(
            snap.op(OpKind::Rebuild).is_some(),
            "accepted replace must publish in-flight rebuild before reply"
        );

        // 3. Concurrent second replace onto `spare2` must be rejected cleanly by
        //    the at-most-one guard.
        let (rej_tx, rej_rx) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskReplace {
                disk: "data-1".into(),
                new_dev: spare2.display().to_string(),
            },
            false,
            rej_tx,
        );
        let rej = rej_rx
            .try_recv()
            .expect("concurrent replace must reject synchronously in begin_online_mutation")
            .expect_err("second concurrent replace must be rejected");
        match &rej {
            CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                message,
            } => {
                assert!(
                    message.contains("already running"),
                    "unexpected concurrent-replace rejection message: {message}"
                );
            }
            other => {
                panic!("expected InvalidState CoordRpcError for concurrent replace, got {other:?}")
            }
        }

        // 4. First rebuild finishes unharmed and records a success outcome.
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "first rebuild completion",
            || (!state.jobs.rebuild.running()).then_some(()),
        );
        while exe.try_tick() {}

        let snap = state.peek.array_status();
        assert!(snap.op(OpKind::Rebuild).is_none());
        let last = snap
            .last_job(OpKind::Rebuild)
            .expect("completed rebuild must record an outcome");
        assert_eq!(
            last.terminal,
            JobTerminalState::Succeeded,
            "first rebuild must succeed after concurrent rejection, got {last:?}"
        );
        assert!(last.ok());
        assert_eq!(snap.state, ArrayState::Healthy);
        assert!(
            snap.members.iter().all(|m| m.health == DiskHealth::Healthy),
            "all members must be healthy after rebuild, got {:?}",
            snap.members
        );

        // 5. Clean settle + teardown of the in-process coordinator before restart.
        let (settle_tx, settle_rx) = mpsc::channel();
        state.on_settle(settle_tx);
        let settle_res = pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "settle after rebuild",
            || settle_rx.try_recv().ok(),
        );
        assert_eq!(settle_res, Ok(()));
        reactor.cancel_and_drain();
    }

    // Rejected second spare was never written, and no rebuild.state survives completion.
    assert_file_all_zero(&spare2, file_len);
    let rstate_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
    assert!(
        no_active_checkpoints(&rstate_path),
        "no active rebuild checkpoint may survive a completed replace"
    );

    // Restart onto [d0, spare1, p0] recovers clean with all members Ok and data intact.
    let _ = spare1;
    let boot2 = spawn_with_options(opts).unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(
        outcome2.was_clean,
        "clean-stopped rebuilt array must recover clean"
    );
    assert_eq!(outcome2.recovered_regions, 0);
    assert!(
        boot2
            .meta
            .members
            .iter()
            .all(|m| m.state == MemberState::Ok),
        "all members must assemble Ok after replace, got {:?}",
        boot2.meta.members
    );
    let (rc, got) = read_vdev(&boot2.handle, 1, 4096, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0x6D; 8192][..]));
    stop_clean(boot2);
}

#[test]
fn replace_foreign_pool_member_rejected_without_touching_foreign_disk() {
    // Pool A holds the failed member; Pool B owns the equal-sized foreign member disk.
    let fx_a = create_gpt_fixture_sized("replace_foreign_a", "poola", 8 << 20, 64 << 10);
    let fx_b = create_gpt_fixture_sized("replace_foreign_b", "poolb", 8 << 20, 64 << 10);
    let foreign = fx_b.d0.clone();
    let before = fs::read(&foreign).expect("read foreign member bytes before replace");

    let mut opts_a = StartOptions::for_pool("poola");
    opts_a.host_config_dir = Some(fx_a.pools_dir.clone());
    opts_a.scan = fx_a.scan();

    {
        let boot_a = spawn_with_options(opts_a).unwrap();
        boot_a.waiter.wait().unwrap();

        boot_a.handle.fail("data-1".into()).unwrap();
        let err = boot_a
            .handle
            .replace("data-1".into(), foreign.clone())
            .expect_err("replace with a foreign pool's member must be rejected");
        assert!(
            matches!(
                err.downcast_ref::<CoordRpcError>(),
                Some(CoordRpcError::Error {
                    code: RpcErrorCode::InvalidState,
                    ..
                })
            ),
            "expected InvalidState CoordRpcError for foreign member, got: {err:#}"
        );
        let msg = format!("{err:#}");
        assert!(
            msg.contains("contains existing Ferraid member metadata"),
            "refusal must name the foreign metadata: {msg}"
        );
        assert!(
            msg.contains(&fx_b.array_guid.to_string()),
            "refusal must name the foreign pool's array GUID: {msg}"
        );
        assert!(
            msg.contains("refusing replacement target"),
            "refusal must refuse the replacement target: {msg}"
        );

        let snap = boot_a.handle.status().unwrap();
        assert!(
            snap.op(OpKind::Rebuild).is_none(),
            "no rebuild may be in flight after a rejection, got {:?}",
            snap.ops
        );
        assert!(
            snap.last_job(OpKind::Rebuild).is_none(),
            "a rejection is not a run: recent Rebuild must stay empty, got {:?}",
            snap.last_job(OpKind::Rebuild)
        );
        stop_clean(boot_a);
    }

    let rstate_a = checkpoints_path(&fx_a.pools_dir, &fx_a.array_guid.to_hex());
    assert!(
        !rstate_a.exists(),
        "rejected foreign-member replace must leave no rebuild.state"
    );

    // Pool B's foreign disk is byte-for-byte unchanged and Pool B still boots cleanly.
    assert_eq!(
        fs::read(&foreign).expect("read foreign member bytes after replace"),
        before,
        "the foreign pool's member must be byte-for-byte unchanged after the rejected replace"
    );
    let mut opts_b = StartOptions::for_pool("poolb");
    opts_b.host_config_dir = Some(fx_b.pools_dir.clone());
    opts_b.scan = fx_b.scan();
    let boot_b = spawn_with_options(opts_b).expect("pool B must still boot after rejected replace");
    boot_b.waiter.wait().unwrap();
    assert_eq!(boot_b.handle.status().unwrap().state, ArrayState::Healthy);
    stop_clean(boot_b);
}

#[test]
fn spawn_with_options_rejects_missing_ok_members_with_missing_members_error() {
    use crate::disk::assemble::AssembleError;

    let fx = create_gpt_fixture("missing_ok_member", "missok");
    let mut opts = StartOptions::for_pool("missok");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Initial boot + clean stop so subsequent assembly exercises pure missing-member refusal.
    {
        let boot = spawn_with_options(opts.clone()).unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x9A, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        stop_clean(boot);
    }

    // 1. Omitting OK data member `data-1` without `--allow-missing-disks` fails with
    //    BootError(Assemble) -> AssembleError::MissingMembers.
    let without_d1 = AttachedSet::new(&[&fx.d0, &fx.p0]);
    let missing_d1 = match spawn_with_options(StartOptions {
        scan: without_d1.scan(),
        ..opts.clone()
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("assembly without OK member data-1 must be refused");
        }
        Err(e) => e,
    };
    let boot_err = missing_d1
        .downcast_ref::<BootError>()
        .expect("spawn_with_options error must downcast to BootError");
    assert_eq!(boot_err.phase, BootPhase::Assemble);
    assert!(
        matches!(
            boot_err.find_source::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1
                && missing[0].label == "data-1"
                && missing[0].role == MemberRole::Data
                && missing[0].reason == "missing"
        ),
        "expected BootError -> MissingMembers(data-1, missing), got: {missing_d1:#}"
    );
    assert!(
        missing_d1.chain().any(|c| matches!(
            c.downcast_ref::<AssembleError>(),
            Some(AssembleError::MissingMembers { missing, .. })
                if missing.iter().any(|m| m.label == "data-1")
        )),
        "err.chain() must traverse BootError -> AssembleError::MissingMembers: {missing_d1:#}"
    );
    let msg = format!("{missing_d1:#}");
    assert!(
        msg.contains("missing") && msg.contains("data-1") && msg.contains("--allow-missing-disks"),
        "refusal must name missing data-1 and --allow-missing-disks, got: {msg}"
    );

    // 2. Omitting OK parity member `parity-0` without `--allow-missing-disks` likewise fails
    //    with BootError(Assemble) -> AssembleError::MissingMembers.
    let without_p0 = AttachedSet::new(&[&fx.d0, &fx.d1]);
    let missing_p0 = match spawn_with_options(StartOptions {
        scan: without_p0.scan(),
        ..opts.clone()
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("assembly without OK member parity-0 must be refused");
        }
        Err(e) => e,
    };
    let p0_boot_err = missing_p0
        .downcast_ref::<BootError>()
        .expect("spawn_with_options error must downcast to BootError");
    assert_eq!(p0_boot_err.phase, BootPhase::Assemble);
    assert!(
        matches!(
            p0_boot_err.find_source::<AssembleError>(),
            Some(AssembleError::MissingMembers {
                missing,
                overridable: true,
                ..
            }) if missing.len() == 1
                && missing[0].label == "parity-0"
                && missing[0].role == MemberRole::Parity
                && missing[0].reason == "missing"
        ),
        "expected BootError -> MissingMembers(parity-0, missing), got: {missing_p0:#}"
    );

    // 3. Omitting BOTH `data-1` and `parity-0` reports ALL missing OK members together.
    let only_d0 = AttachedSet::new(&[&fx.d0]);
    let missing_both = match spawn_with_options(StartOptions {
        scan: only_d0.scan(),
        ..opts.clone()
    }) {
        Ok(b) => {
            stop_clean(b);
            panic!("assembly missing two OK members must be refused");
        }
        Err(e) => e,
    };
    let both_boot_err = missing_both
        .downcast_ref::<BootError>()
        .expect("spawn_with_options error must downcast to BootError");
    match both_boot_err.find_source::<AssembleError>() {
        Some(AssembleError::MissingMembers {
            missing,
            overridable: true,
            ..
        }) => {
            let labels: Vec<&str> = missing.iter().map(|m| m.label.as_str()).collect();
            assert_eq!(labels, vec!["data-1", "parity-0"]);
        }
        other => panic!("expected MissingMembers with both data-1 and parity-0, got: {other:?}"),
    }

    // 4. Full device set still recovers cleanly afterwards with data intact.
    let boot2 = spawn_with_options(opts).unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(outcome2.was_clean, "clean-stopped array must recover clean");
    assert_eq!(outcome2.recovered_regions, 0);
    let (rc, got) = read_vdev(&boot2.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0x9A; 8192][..]));
    stop_clean(boot2);
}

/// Drive one future to completion on an in-process coordinator's `exe` +
/// `reactor` (whose doorbell is already armed by `assemble_core`).
fn drive_inprocess<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    fut: impl std::future::Future<Output = T> + 'static,
) -> T {
    let out: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
    let out_slot = Rc::clone(&out);
    exe.spawn(async move {
        *out_slot.borrow_mut() = Some(fut.await);
    })
    .detach();
    loop {
        while exe.try_tick() {}
        if let Some(val) = out.borrow_mut().take() {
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

/// Drive all spawned coordinator futures and in-flight io_uring completions to
/// quiescence for deterministic in-process `CoordState` tests.
fn drive_coord_quiescent(
    state: &Rc<CoordState>,
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) {
    loop {
        while exe.try_tick() {}
        if state.inflight.get() == 0 && !reactor.has_inflight() {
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
}

#[test]
fn housekeeping_sets_now_ticks_unconditionally_and_skips_noop_idle_clear() {
    let fx = create_gpt_fixture_sized("hk_ticks_noop", "hkpool", 20 << 20, 64 << 10);
    let mut opts = StartOptions::for_pool("hkpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    // Finish initial boot recovery so all regions start clean.
    let core = Rc::clone(&state.core);
    drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        core.recover().await
    })
    .unwrap();
    assert_eq!(state.core.dirty_region_union().count_ones(), 0);

    // 1. Simulate a 25 s recovery: housekeeping ticks during recovery MUST still
    //    advance `core.now_ticks` even though `idle_clear` is gated off.
    assert!(state.jobs.try_begin(&state.jobs.recovery).is_some());
    state.on_housekeeping_tick(25_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    assert!(
        state
            .jobs
            .history_snapshot()
            .iter()
            .all(|j| j.kind() != OpKind::IdleClear),
        "idle_clear must not run while recovery is active"
    );
    state.jobs.recovery.abort();

    // 2. Write immediately after recovery finishes, then tick 1 s later (26_000 ms).
    //    Because `now_ticks` was updated to 25_000, the write is stamped 25_000
    //    and 26_000 - 25_000 = 1_000 < DWELL_MS (10_000) — NO dwell bypass!
    let core = Rc::clone(&state.core);
    drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        let mut buf = AlignedBuf::new(4096);
        buf.as_mut_slice().fill(0x5A);
        core.write(0, 0, &buf).await
    })
    .unwrap();
    assert_eq!(state.core.dirty_region_union().count_ones(), 1);

    state.on_housekeeping_tick(26_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    assert_eq!(
        state.core.dirty_region_union().count_ones(),
        1,
        "region 0 must NOT bypass dwell after post-recovery write"
    );
    assert!(
        state
            .jobs
            .history_snapshot()
            .iter()
            .all(|j| j.kind() != OpKind::IdleClear),
        "0-cleared no-op idle_clear must NOT record a history entry"
    );

    // 3. Once dwell expires (36_000 - 25_000 >= 10_000), region 0 clears and
    //    records `IdleClear { cleared_regions: 1 }` in history.
    state.on_housekeeping_tick(36_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    assert_eq!(state.core.dirty_region_union().count_ones(), 0);
    let hist = state.jobs.history_snapshot();
    assert_eq!(hist.len(), 1);
    assert_eq!(
        hist[0].outcome,
        JobOutcome::IdleClear { cleared_regions: 1 }
    );
    assert!(hist[0].ok());

    // 4. Subsequent 1 s no-op ticks MUST NOT clobber the real IdleClear history
    //    and MUST still release `idle_clear_running` so later writes clear normally.
    state.on_housekeeping_tick(37_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    state.on_housekeeping_tick(38_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    let hist_after_noops = state.jobs.history_snapshot();
    assert_eq!(
        hist_after_noops, hist,
        "no-op 1 s housekeeping ticks must preserve prior real IdleClear history"
    );

    // 5. Write region 1 at now_ticks=38_000 -> still dirty at 40_000 -> clears at 49_000.
    let core = Rc::clone(&state.core);
    let r1_off = fx.region_size;
    drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        let mut buf = AlignedBuf::new(4096);
        buf.as_mut_slice().fill(0x5A);
        core.write(0, r1_off, &buf).await
    })
    .unwrap();
    assert_eq!(state.core.dirty_region_union().count_ones(), 1);
    state.on_housekeeping_tick(40_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    assert_eq!(state.core.dirty_region_union().count_ones(), 1);
    state.on_housekeeping_tick(49_000);
    drive_coord_quiescent(&state, &exe, &reactor, &channel, &mut doorbell_buf);
    assert_eq!(
        state.core.dirty_region_union().count_ones(),
        0,
        "idle_clear slot must remain reusable after no-op ticks"
    );
}

#[test]
fn boot_recovery_sets_now_ticks_populates_parity_cover_and_reports_byte_progress() {
    use ferraid_proto::status::LiveJobSnapshot;

    // 4 MiB disks with ConfigPlacement::OnDisk => 1 MiB usable payload inside
    // a SINGLE 1 MiB dirty region (4 x 256 KiB sweep chunks).
    let fx = create_gpt_fixture_sized("gran_recov", "granpool", 4 << 20, 1 << 20);
    assert_eq!(fx.p1_len, 1 << 20);
    let mut opts = StartOptions::for_pool("granpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Part A: `run_recovery` steps via `recover_step_bytes`, publishing live
    // mid-region byte progress inside the single dirty region, and
    // `ArrayStatus.parity_cover` matches `core.parity_cover()`.
    {
        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        assert_eq!(
            state.peek.array_status().parity_cover,
            state.core.parity_cover(),
            "placeholder ArrayStatus must populate parity_cover from core"
        );
        state.publish_snapshot();
        assert_eq!(state.peek.array_status().parity_cover, fx.p1_len);
        assert_eq!(
            state.peek.array_status().parity_cover,
            state.core.parity_cover()
        );

        let seen = Rc::new(RefCell::new(Vec::new()));
        let seen_cb = Rc::clone(&seen);
        let st_run = Rc::clone(&state);
        let report = drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            jobs::run_recovery(
                &st_run.core,
                &st_run.jobs.recovery,
                &st_run.shutdown_flag,
                || {
                    if let Some(op) = st_run.jobs.recovery.op_progress(st_run.boot.region_size)
                        && let LiveJobSnapshot::Resync(r) = op.snapshot
                    {
                        seen_cb.borrow_mut().push(r);
                    }
                },
            )
            .await
        })
        .unwrap()
        .expect("recovery must complete");

        let snapshots = seen.borrow();
        let expected_bytes = 1u64 << 20;
        assert!(
            snapshots.len() >= 3,
            "expected plan + multiple byte batches within 1 dirty region, got {}",
            snapshots.len()
        );
        assert_eq!(snapshots[0].progress.total, 1);
        assert_eq!(snapshots[0].total_bytes, expected_bytes);
        assert_eq!(snapshots[0].bytes_rewritten, 0);
        assert!(!snapshots[0].progress.done);

        // Mid-region batches advance bytes while region cursor is still 0.
        let mid: Vec<u64> = snapshots
            .iter()
            .filter(|r| !r.progress.done && r.progress.cursor == 0 && r.bytes_rewritten > 0)
            .map(|r| r.bytes_rewritten)
            .collect();
        assert!(
            mid.len() >= 2,
            "expected live mid-region byte progress snapshots, got {mid:?}"
        );
        assert!(
            mid.windows(2).all(|w| w[0] < w[1]),
            "mid-region bytes_rewritten must strictly increase: {mid:?}"
        );

        assert!(report.progress.done);
        assert_eq!(report.progress.cursor, 1);
        assert_eq!(report.progress.total, 1);
        assert_eq!(report.bytes_rewritten, expected_bytes);
        assert_eq!(report.total_bytes, expected_bytes);
        assert!(!report.was_clean);
    }

    // Part B: Mid-region shutdown aborts cleanly without clearing the dirty region,
    // and completing boot recovery via `start_boot_recovery` sets `now_ticks`
    // so an immediate post-recovery write does not bypass dwell.
    {
        // Dirty region 0 with an unclean shutdown first.
        let boot = spawn_with_options(opts.clone()).unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0xCC, 4096), 4096);
        stop_unclean(boot);

        // Abort mid-region after 1 chunk batch.
        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        let st_abort = Rc::clone(&state);
        let aborted = drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            jobs::run_recovery(
                &st_abort.core,
                &st_abort.jobs.recovery,
                &st_abort.shutdown_flag,
                || {
                    if let Some(op) = st_abort
                        .jobs
                        .recovery
                        .op_progress(st_abort.boot.region_size)
                        && let LiveJobSnapshot::Resync(r) = op.snapshot
                        && r.bytes_rewritten > 0
                    {
                        st_abort.shutdown_flag.set(true);
                    }
                },
            )
            .await
        })
        .unwrap();
        assert!(
            aborted.is_none(),
            "shutdown mid-region must return Ok(None) cleanly"
        );
        assert_eq!(
            state.core.dirty_region_union().count_ones(),
            1,
            "mid-region abort must leave dirty region unsettled for next boot"
        );
        drop(state);
        drop(exe);
        drop(reactor);

        // Now run real `start_boot_recovery` with `started_at` backdated by 25 s
        // and ZERO housekeeping ticks: completion must call `set_now_ticks` so
        // an immediate write is NOT cleared at 26_000 ms (dwell preserved!).
        let mut doorbell_buf2 = Box::new(0u64);
        let reactor2 = UringReactor::new(64).unwrap();
        let exe2 = Rc::new(smol::LocalExecutor::new());
        let channel2 = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut boot_asm =
            assemble_core(&opts, &reactor2, &exe2, &channel2, &mut doorbell_buf2).unwrap();
        boot_asm.boot_ctx.started_at = Instant::now() - Duration::from_secs(25);
        let region_size = boot_asm.core.layout().region_size();
        let n_parity = boot_asm.info.meta.members_of(MemberRole::Parity).count();
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            boot_asm.boot_ctx.boot_id,
            boot_asm.boot_ctx.started_at,
            &boot_asm.info.meta,
            boot_asm.info.seqno,
            boot_asm.core.stats(),
            region_size,
            boot_asm.core.parity_cover(),
            MetadataStatus::default(),
            false,
        ));
        let state2 = Rc::new(CoordState {
            core: boot_asm.core,
            exe: Rc::clone(&exe2),
            reactor: reactor2.clone(),
            doorbell: channel2.doorbell(),
            inflight: Rc::new(Cell::new(0usize)),
            config: boot_asm.config,
            members: RefCell::new(boot_asm.members),
            jobs: JobRegistry::new(boot_asm.boot_ctx.boot_id, region_size),
            transitions: TransitionTracker::new(ArrayState::Resyncing, 0, n_parity),
            boot: boot_asm.boot_ctx,
            peek,
            dev_telemetry: boot_asm.dev_telemetry,
            shutdown_flag: Rc::new(Cell::new(false)),
            attached_vdevs: RefCell::new(Vec::new()),
            user_recovery_unavailable: Cell::new(false),
            ublk_json_path: RefCell::new(None),
            late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
            telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
            rebuild_target: RefCell::new(None),
            pending_clear_data: RefCell::new(Vec::new()),
            pending_sync_parity: RefCell::new(Vec::new()),
            last_sweep: RefCell::new(boot_asm.last_sweep),
        });
        let (ready_tx, ready_waiter) = boot_ready_channel().unwrap();
        state2.start_boot_recovery(false, false, None, Vec::new(), Vec::new(), ready_tx);
        drive_coord_quiescent(&state2, &exe2, &reactor2, &channel2, &mut doorbell_buf2);
        let outcome = ready_waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert_eq!(outcome.recovered_regions, 1);

        // Immediately write region 0 with zero housekeeping ticks run: `now_ticks`
        // was set to ~25_000 ms on recovery completion, so `clear_idle(26_000, 10_000)`
        // MUST NOT clear region 0!
        let core2 = Rc::clone(&state2.core);
        drive_inprocess(
            &exe2,
            &reactor2,
            &channel2,
            &mut doorbell_buf2,
            async move {
                let mut buf = AlignedBuf::new(4096);
                buf.as_mut_slice().fill(0xDD);
                core2.write(0, 0, &buf).await
            },
        )
        .unwrap();
        let core2 = Rc::clone(&state2.core);
        let cleared_early = drive_inprocess(
            &exe2,
            &reactor2,
            &channel2,
            &mut doorbell_buf2,
            async move { core2.clear_idle(26_000, DWELL_MS).await },
        )
        .unwrap();
        assert_eq!(
            cleared_early, 0,
            "boot recovery completion must update now_ticks so immediate writes respect dwell"
        );
        assert_eq!(state2.core.dirty_region_union().count_ones(), 1);
    }
}

#[test]
fn scrub_and_verify_reject_concurrent_overlap_and_unhealthy_array() {
    let fx = create_gpt_fixture_sized("sweep_guards", "sweeppool", 4 << 20, 16 << 10);
    let mut opts = StartOptions::for_pool("sweeppool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    // 1. Overlapping Scrub while Verify is active -> AlreadyRunning; duplicate Verify -> AlreadyRunning.
    assert!(state.jobs.try_begin(&state.jobs.verify).is_some());
    let (tx, rx) = mpsc::channel();
    state.on_scrub(false, tx);
    assert!(matches!(
        rx.recv().unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::AlreadyRunning,
            ..
        })
    ));
    let (tx, rx) = mpsc::channel();
    state.on_scrub(true, tx);
    assert!(matches!(
        rx.recv().unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::AlreadyRunning,
            ..
        })
    ));
    state.jobs.verify.abort();

    // 2. Reverse overlap: Verify while Scrub is active -> AlreadyRunning.
    assert!(state.jobs.try_begin(&state.jobs.scrub).is_some());
    let (tx, rx) = mpsc::channel();
    state.on_scrub(true, tx);
    assert!(matches!(
        rx.recv().unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::AlreadyRunning,
            ..
        })
    ));
    state.jobs.scrub.abort();

    // 3. Unhealthy array -> InvalidState AND releases job slot so subsequent attempts see InvalidState (not AlreadyRunning).
    state.core.fail_disk(DiskRef::Data(0));
    for verify_only in [false, true] {
        let (tx, rx) = mpsc::channel();
        state.on_scrub(verify_only, tx);
        assert!(matches!(
            rx.recv().unwrap(),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ));
        assert!(
            !state.jobs.scrub.running() && !state.jobs.verify.running(),
            "unhealthy rejection must release sweep job slot"
        );
    }
    reactor.cancel_and_drain();
}

#[test]
fn ensure_member_failed_persisted_fails_with_replicas_and_proceeds_with_zero() {
    use crate::disk::device::AccessMode;

    let fx = create_gpt_fixture_sized("persist_fail_rep", "pfpool", 4 << 20, 16 << 10);
    let mut opts = StartOptions::for_pool("pfpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
    let (_, d0_guid, _) = state.resolve("data-0").unwrap();
    let pool_guid = PoolGuid::try_from(state.boot.array_guid).unwrap();
    let (doc_cur, seq_cur) = state.config.current();

    let ro_cfg_copy = fx._dir.path().join("ro_config_copy.img");
    fs::copy(&fx.cfg_img, &ro_cfg_copy).unwrap();
    let ro_uring =
        UringDev::open_exclusive(&ro_cfg_copy, AccessMode::ReadOnly, reactor.clone()).unwrap();
    let cfg_path_1 = ro_cfg_copy.clone();
    let ro_mirror = drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        ConfigMirror::assemble_tagged(
            vec![(
                ro_uring,
                ReplicaId::Host(0),
                crate::disk::assemble::MirrorReplicaTag::Host(cfg_path_1),
            )],
            Some(&pool_guid),
        )
        .await
        .unwrap()
        .0
    });
    let make_state_with_mirror =
        |mirror: ConfigMirror<UringDev, crate::disk::assemble::MirrorReplicaTag>| {
            let cfg_mgr = Rc::new(config::ConfigManager::new(
                mirror,
                None,
                doc_cur.clone(),
                seq_cur,
            ));
            let n_parity = doc_cur.members_of(MemberRole::Parity).count();
            let r = state.core.layout().region_size();
            let boot_ctx = BootContext {
                array_guid: state.boot.array_guid,
                boot_id: state.boot.boot_id,
                started_at: state.boot.started_at,
                vdevs: state.boot.vdevs.clone(),
                region_size: state.boot.region_size,
                parity_cover: state.boot.parity_cover,
                read_only: state.boot.read_only,
                read_only_was_clean: state.boot.read_only_was_clean,
                intent_log_dir: state.boot.intent_log_dir.clone(),
                external_intent_policy: state.boot.external_intent_policy,
                rebuild_checkpoint_bytes: state.boot.rebuild_checkpoint_bytes,
                rebuild_checkpoint_interval: state.boot.rebuild_checkpoint_interval,
                test_rebuild_gate: None,
            };
            Rc::new(CoordState {
                core: Rc::clone(&state.core),
                exe: Rc::clone(&exe),
                reactor: reactor.clone(),
                doorbell: channel.doorbell(),
                inflight: Rc::new(Cell::new(0usize)),
                config: cfg_mgr,
                members: RefCell::new(state.members.borrow().clone()),
                jobs: JobRegistry::new(state.boot.boot_id, r),
                transitions: TransitionTracker::new(ArrayState::Healthy, 0, n_parity),
                boot: boot_ctx,
                peek: PeekHandle::new(CoreSnapshot::placeholder(
                    state.boot.boot_id,
                    state.boot.started_at,
                    &doc_cur,
                    seq_cur,
                    state.core.stats(),
                    r,
                    state.boot.parity_cover,
                    MetadataStatus::default(),
                    false,
                )),
                dev_telemetry: state.dev_telemetry.clone(),
                shutdown_flag: Rc::new(Cell::new(false)),
                attached_vdevs: RefCell::new(Vec::new()),
                user_recovery_unavailable: Cell::new(false),
                ublk_json_path: RefCell::new(None),
                late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
                telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
                rebuild_target: RefCell::new(None),
                pending_clear_data: RefCell::new(Vec::new()),
                pending_sync_parity: RefCell::new(Vec::new()),
                last_sweep: RefCell::new(None),
            })
        };

    // 1. `total_replica_count() == 1` (> 0): commit failure MUST return Err.
    let s_with_rep = make_state_with_mirror(ro_mirror);
    assert_eq!(s_with_rep.config.total_replica_count(), 1);
    let err = drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, {
        let s = Rc::clone(&s_with_rep);
        async move { s.ensure_member_failed_persisted("data-0", d0_guid).await }
    })
    .unwrap_err();
    assert!(
        err.contains("could not persist failed state for 'data-0'"),
        "unexpected error with >0 replicas: {err}"
    );

    // 2. `total_replica_count() == 0`: drop the sole host replica from `s_with_rep.config`
    //    and confirm commit failure logs and returns Ok(()).
    drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, {
        let s = Rc::clone(&s_with_rep);
        async move {
            s.config
                .lock()
                .await
                .remove_replica_by_id(ReplicaId::Host(0));
        }
    });
    assert_eq!(s_with_rep.config.total_replica_count(), 0);
    drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, {
        let s = Rc::clone(&s_with_rep);
        async move { s.ensure_member_failed_persisted("data-0", d0_guid).await }
    })
    .expect("zero remaining config replicas must allow proceeding");
    reactor.cancel_and_drain();
}

#[test]
fn read_only_boot_with_missing_or_stale_intent_marks_unclean_without_rewriting() {
    let fx = create_gpt_fixture_sized("ro_missing_intent", "rointpool", 4 << 20, 16 << 10);
    let mut base_opts = StartOptions::for_pool("rointpool");
    base_opts.host_config_dir = Some(fx.pools_dir.clone());
    base_opts.scan = fx.scan();

    // 1. Delete host intent file, then boot read-only with allow_missing_disks.
    let p0_intent = pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &fx.p0_guid.to_hex());
    assert!(p0_intent.exists());
    fs::remove_file(&p0_intent).unwrap();

    let ro_boot = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: true,
        ..base_opts.clone()
    })
    .unwrap();
    let ro_outcome = ro_boot.waiter.wait().unwrap();
    assert!(!ro_outcome.was_clean);
    assert_eq!(ro_outcome.recovered_regions, 0);
    assert!(
        !p0_intent.exists(),
        "read-only boot must NOT recreate missing parity intent file"
    );
    let st = ro_boot.handle.status().unwrap();
    let p0_st = st.members.iter().find(|m| m.label() == "parity-0").unwrap();
    assert_eq!(p0_st.health, DiskHealth::Failed);
    stop_clean(ro_boot);

    // 2. Contrast: R/W boot recreates the missing intent file all-dirty at parity_epoch 0.
    let rw_boot = spawn_with_options(base_opts.clone()).unwrap();
    let rw_outcome = rw_boot.waiter.wait().unwrap();
    assert!(!rw_outcome.was_clean);
    assert!(
        p0_intent.exists(),
        "R/W boot must recreate missing intent file"
    );
    stop_clean(rw_boot);

    // 3. Stale parity_epoch intent: write epoch 99 into intent, boot read-only ->
    //    must NOT rewrite file bytes and must mark was_clean == false.
    let stale_ip = intent_params_with_epoch(
        *fx.array_guid.as_bytes(),
        *fx.p0_guid.as_bytes(),
        fx.region_size,
        fx.p1_len,
        99,
    );
    format_host_intent_file(&p0_intent, &stale_ip).unwrap();
    let stale_bytes_before = fs::read(&p0_intent).unwrap();

    let ro_stale = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: true,
        ..base_opts
    })
    .unwrap();
    let ro_stale_outcome = ro_stale.waiter.wait().unwrap();
    assert!(!ro_stale_outcome.was_clean);
    assert_eq!(
        fs::read(&p0_intent).unwrap(),
        stale_bytes_before,
        "read-only boot must NOT rewrite stale parity intent file"
    );
    let st2 = ro_stale.handle.status().unwrap();
    let p0_st2 = st2
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(p0_st2.health, DiskHealth::Failed);
    stop_clean(ro_stale);
}

#[test]
fn read_only_boot_warns_only_when_intent_dirty_and_data_degraded() {
    let fx = create_gpt_fixture_sized("ro_dirty_deg", "rodegpool", 4 << 20, 16 << 10);
    let mut base_opts = StartOptions::for_pool("rodegpool");
    base_opts.host_config_dir = Some(fx.pools_dir.clone());
    base_opts.scan = fx.scan();

    let without_d1 = AttachedSet::new(&[&fx.d0, &fx.p0]);

    // Fresh fixture starts with all parity intent regions dirty.
    // 1. Read-only boot with dirty intent + degraded data (d1 absent) emits ReadOnlyDirtyDegraded.
    let ro_dirty_deg = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: true,
        scan: without_d1.scan(),
        ..base_opts.clone()
    })
    .unwrap();
    let out1 = ro_dirty_deg.waiter.wait().unwrap();
    assert!(!out1.was_clean);
    let st1 = ro_dirty_deg.handle.status().unwrap();
    assert!(
        st1.warnings.iter().any(|w| matches!(
            w,
            PoolWarning::ReadOnlyDirtyDegraded { dirty_regions } if *dirty_regions > 0
        )),
        "expected ReadOnlyDirtyDegraded warning on dirty+degraded RO boot, got: {:?}",
        st1.warnings
    );
    stop_clean(ro_dirty_deg);

    // 2. Read-only boot with dirty intent + ALL data healthy does NOT emit ReadOnlyDirtyDegraded.
    let ro_dirty_ok = spawn_with_options(StartOptions {
        allow_missing_disks: false,
        read_only: true,
        ..base_opts.clone()
    })
    .unwrap();
    let out2 = ro_dirty_ok.waiter.wait().unwrap();
    assert!(!out2.was_clean);
    let st2 = ro_dirty_ok.handle.status().unwrap();
    assert!(
        !st2.warnings
            .iter()
            .any(|w| matches!(w, PoolWarning::ReadOnlyDirtyDegraded { .. })),
        "healthy-data dirty RO boot must not emit ReadOnlyDirtyDegraded: {:?}",
        st2.warnings
    );
    stop_clean(ro_dirty_ok);

    // 3. Run R/W boot + clean stop so intent logs are clean, then read-only boot
    //    with degraded data (d1 absent) -> must NOT emit ReadOnlyDirtyDegraded.
    let rw_clean = spawn_with_options(base_opts.clone()).unwrap();
    rw_clean.waiter.wait().unwrap();
    stop_clean(rw_clean);

    let ro_clean_deg = spawn_with_options(StartOptions {
        allow_missing_disks: true,
        read_only: true,
        scan: without_d1.scan(),
        ..base_opts
    })
    .unwrap();
    let out3 = ro_clean_deg.waiter.wait().unwrap();
    assert!(out3.was_clean);
    let st3 = ro_clean_deg.handle.status().unwrap();
    assert!(
        !st3.warnings
            .iter()
            .any(|w| matches!(w, PoolWarning::ReadOnlyDirtyDegraded { .. })),
        "clean-intent degraded RO boot must not emit ReadOnlyDirtyDegraded: {:?}",
        st3.warnings
    );
    stop_clean(ro_clean_deg);
}

#[test]
fn execute_rejects_post_offload_config_seqno_toctou_with_stale_plan() {
    let fx = create_gpt_fixture_sized("exec_toctou", "toctoupool", 4 << 20, 16 << 10);
    let mut opts = StartOptions::for_pool("toctoupool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    state.jobs.finish_job(
        &state.jobs.recovery,
        state.jobs.recovery.complete(
            JobOutcome::Resync {
                report: ferraid_core::array::RecoveryReport {
                    progress: ferraid_core::array::Progress {
                        kind: OpKind::Resync,
                        unit: ferraid_core::array::OpUnit::Regions,
                        cursor: 0,
                        total: 0,
                        done: true,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
                    was_clean: true,
                },
            },
            JobTerminalState::Succeeded,
        ),
    );
    state.publish_snapshot();
    let action = PlanAction::DiskFail {
        disk: "data-0".into(),
    };
    let plan = crate::coordinator::admin_ops::preview_online_plan(&state.peek.snapshot(), &action)
        .unwrap();
    let seq_before = plan.config_seqno;

    // 1. `on_execute` passes the pre-offload `check_expected_seqno` check synchronously
    //    and spawns its offloaded verification task onto `exe` (not ticked yet).
    let (tx, rx) = mpsc::channel();
    state.on_execute(
        action,
        plan.target_fingerprint,
        seq_before,
        ConfirmFlags::default(),
        tx,
    );

    // 2. Advance `state.config` to `seq_before + 1` on an isolated executor so `exe`
    //    (holding `on_execute`'s task) has NOT run yet.
    let commit_exe = Rc::new(smol::LocalExecutor::new());
    let new_seq = drive_inprocess(&commit_exe, &reactor, &channel, &mut doorbell_buf, {
        let s = Rc::clone(&state);
        async move {
            s.commit_config(|m| {
                m.array_name = PoolName::new("toctoupool-v2").unwrap();
            })
            .await
            .unwrap()
        }
    });
    assert_eq!(new_seq, seq_before + 1);

    // 3. Now drive `exe` + `reactor`: post-offload `check_expected_seqno` MUST reject
    //    with ConflictReason::StalePlan.
    let deadline = Instant::now() + Duration::from_secs(15);
    let exec_res = loop {
        assert!(Instant::now() < deadline, "on_execute timed out");
        while exe.try_tick() {}
        if let Ok(v) = rx.try_recv() {
            break v;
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
    assert!(
        matches!(
            exec_res,
            Err(CoordRpcError::Conflict(ConflictReason::StalePlan {
                ref expected,
                ref current,
            })) if expected.contains(&format!("seqno {seq_before}")) && current.contains(&format!("seqno {new_seq}"))
        ),
        "expected post-offload StalePlan ({seq_before} -> {new_seq}), got {exec_res:?}"
    );
    reactor.cancel_and_drain();
}

fn complete_inprocess_recovery(state: &Rc<CoordState>) {
    state.jobs.finish_job(
        &state.jobs.recovery,
        state.jobs.recovery.complete(
            JobOutcome::Resync {
                report: ferraid_core::array::RecoveryReport {
                    progress: ferraid_core::array::Progress {
                        kind: OpKind::Resync,
                        unit: ferraid_core::array::OpUnit::Regions,
                        cursor: 0,
                        total: 0,
                        done: true,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
                    was_clean: true,
                },
            },
            JobTerminalState::Succeeded,
        ),
    );
    state.publish_snapshot();
}

fn drive_inprocess_on_io(
    state: &Rc<CoordState>,
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    vdev: usize,
    op: VdevOp,
) -> IoReply {
    let bridge = QueueBridge::new().unwrap();
    state.on_io(vdev, 7, op, Arc::clone(&bridge));
    pump_inprocess_until(exe, reactor, channel, doorbell_buf, "on_io", || {
        bridge.drain().pop()
    })
}

#[test]
fn flush_persistence_barrier_persists_runtime_failed_data_before_ack_and_fails_on_sealed_config() {
    use std::os::unix::io::AsRawFd;

    let complete_recovery = complete_inprocess_recovery;
    let drive_on_io = drive_inprocess_on_io;

    // Part 1: Unpersisted runtime-failed `data-0` (config still MemberState::Ok) ->
    // `VdevOp::Flush` MUST persist MemberState::Failed to ConfigMirror BEFORE
    // replying `0`, and a subsequent flush must perform zero extra commits.
    let fx = create_gpt_fixture_sized("flush_barrier", "fbpool", 4 << 20, 16 << 10);
    let mut opts = StartOptions::for_pool("fbpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
    complete_recovery(&state);

    let (doc0, seq0) = state.config.current();
    assert_eq!(doc0.members[0].state, MemberState::Ok);

    // Simulate runtime failure inside ArrayCore WITHOUT calling the 1s tick.
    state.core.fail_disk(DiskRef::Data(0));
    let mut wbuf = AlignedBuf::new(4096);
    wbuf.as_mut_slice().fill(0xC3);
    let wrep = drive_on_io(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        0,
        VdevOp::Write { off: 0, data: wbuf },
    );
    assert_eq!(wrep.result, 4096, "degraded write on data-0 must succeed");
    assert_eq!(
        state.config.current().1,
        seq0,
        "write alone does not commit config"
    );

    let frep = drive_on_io(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        0,
        VdevOp::Flush,
    );
    assert_eq!(frep.result, 0, "degraded flush must succeed after barrier");
    let (doc1, seq1) = state.config.current();
    assert!(
        seq1 > seq0,
        "flush barrier must commit MemberState::Failed before replying 0"
    );
    assert_eq!(doc1.members[0].state, MemberState::Failed);
    let events = state.peek.events(None, Some(64)).0;
    assert!(
        events
            .iter()
            .any(|e| matches!(&e.kind, EventKind::DiskFailed { disk, .. } if disk == "data-0")),
        "flush barrier must emit DiskFailed: {events:?}"
    );
    assert!(
        events.iter().any(
            |e| matches!(&e.kind, EventKind::FailurePersisted { disk, .. } if disk == "data-0")
        ),
        "flush barrier must emit FailurePersisted: {events:?}"
    );

    // Second flush: already persisted -> zero extra config commit.
    let frep2 = drive_on_io(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        0,
        VdevOp::Flush,
    );
    assert_eq!(frep2.result, 0);
    assert_eq!(
        state.config.current().1,
        seq1,
        "already-persisted failed member must add zero config commits on flush"
    );
    reactor.cancel_and_drain();

    // Part 2: Sealed single host replica (`total_replica_count() == 1 > 0`) ->
    // `VdevOp::Flush` MUST fail with `-EIO` when persisting `Failed` fails.
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    for p in [&d0, &d1, &p0] {
        make_sparse(p, 4 << 20);
    }
    let array_guid = generate_guid().unwrap();
    let mut members = Vec::with_capacity(3);
    for (slot, path) in [&d0, &d1].iter().enumerate() {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Data,
            false,
            "fbhost",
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
        false,
        "fbhost",
    )
    .unwrap();
    let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
    drop(p_lock);
    let iparams = intent_params_with_epoch(
        *array_guid.as_bytes(),
        *p_fmt.part_uuid.as_bytes(),
        16 << 10,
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
        array_name: PoolName::new("fbhost").unwrap(),
        region_size: 16 << 10,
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

    let mut opts2 = StartOptions::for_pool("fbhost");
    opts2.host_config_dir = Some(pools_dir);
    opts2.scan = ScanConfig::only_dir(dir.path());
    let reactor2 = UringReactor::new(64).unwrap();
    let exe2 = Rc::new(smol::LocalExecutor::new());
    let channel2 = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf2 = Box::new(0u64);
    let boot_state =
        build_inprocess_coord_state(&opts2, &reactor2, &exe2, &channel2, &mut doorbell_buf2);

    let host_memfd = create_sealable_memfd("fbhost-single");
    {
        let cfg_bytes = fs::read(&boot_cfg_img).unwrap();
        let mut f = File::from(host_memfd.try_clone().unwrap());
        std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
        f.sync_all().unwrap();
    }
    let cfg_link = dir.path().join("fbhost_memfd.img");
    symlink(
        format!("/proc/self/fd/{}", host_memfd.as_raw_fd()),
        &cfg_link,
    )
    .unwrap();
    let memfd_uring = UringDev::open(&cfg_link, reactor2.clone()).unwrap();
    let pool_guid = PoolGuid::try_from(array_guid).unwrap();
    let (init_doc, init_seqno) = boot_state.config.current();
    let (memfd_mirror, _) = drive_inprocess(
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        async move {
            ConfigMirror::assemble_tagged(
                vec![(
                    memfd_uring,
                    ReplicaId::Host(0),
                    crate::disk::assemble::MirrorReplicaTag::Host(cfg_link),
                )],
                Some(&pool_guid),
            )
            .await
            .unwrap()
        },
    );
    let state2 = {
        let bs = Rc::try_unwrap(boot_state).ok().expect("sole Rc");
        Rc::new(CoordState {
            config: Rc::new(config::ConfigManager::new(
                memfd_mirror,
                None,
                init_doc,
                init_seqno,
            )),
            ..bs
        })
    };
    complete_recovery(&state2);

    // Seal the sole host config replica, fail data-0 in core (with zero
    // unflushed writes on data-0), land a degraded write to dirty region 0,
    // then verify BOTH `VdevOp::Flush` (`-EIO`) and `on_settle` (`Err`, leaving
    // dirty bits intact and `!was_clean_shutdown()`) enforce the barrier!
    unsafe {
        assert_eq!(
            libc::fcntl(
                host_memfd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
            ),
            0
        );
    }
    state2.core.fail_disk(DiskRef::Data(0));
    assert_eq!(state2.config.total_replica_count(), 1);
    let mut wbuf_sealed = AlignedBuf::new(4096);
    wbuf_sealed.as_mut_slice().fill(0xD5);
    let wrep_sealed = drive_on_io(
        &state2,
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        0,
        VdevOp::Write {
            off: 0,
            data: wbuf_sealed,
        },
    );
    assert_eq!(wrep_sealed.result, 4096);
    let frep_sealed = drive_on_io(
        &state2,
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        0,
        VdevOp::Flush,
    );
    assert_eq!(
        frep_sealed.result,
        -libc::EIO,
        "flush persistence barrier must return -EIO when config commit fails with total_replica_count() > 0"
    );
    assert_eq!(state2.config.current().0.members[0].state, MemberState::Ok);

    // Clean-shutdown `on_settle` MUST also enforce the barrier: refuse to
    // clear dirty bits or write `clean_shutdown = 1` when `ConfigMirror` cannot
    // persist `MemberState::Failed`.
    let (settle_tx, settle_rx) = mpsc::channel();
    state2.on_settle(settle_tx);
    let settle_sealed = pump_inprocess_until(
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        "sealed on_settle barrier",
        || settle_rx.try_recv().ok(),
    );
    assert!(
        settle_sealed.is_err(),
        "on_settle must fail when config commit fails with total_replica_count() > 0"
    );
    assert_eq!(state2.config.current().0.members[0].state, MemberState::Ok);
    assert!(
        state2.core.dirty_region_union().get(0),
        "failed on_settle barrier must leave region 0 dirty in parity intent log"
    );
    reactor2.cancel_and_drain();
    drop(host_memfd);
}

#[test]
fn on_settle_persistence_barrier_persists_runtime_failed_data_before_clearing_dirty_bits() {
    let fx = create_gpt_fixture("settle_barrier", "sbpool");
    let mut opts = StartOptions::for_pool("sbpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
    complete_inprocess_recovery(&state);

    let (doc0, seq0) = state.config.current();
    assert_eq!(doc0.members[1].state, MemberState::Ok);

    // Fail `data-1` in `ArrayCore` with zero unflushed writes on `data-1`,
    // land a degraded write to dirty region 0 on parity, then immediately run
    // `on_settle` WITHOUT any `VdevOp::Flush` or 1 s housekeeping tick.
    state.core.fail_disk(DiskRef::Data(1));
    let mut wbuf = AlignedBuf::new(4096);
    wbuf.as_mut_slice().fill(0x7E);
    let wrep = drive_inprocess_on_io(
        &state,
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        1,
        VdevOp::Write { off: 0, data: wbuf },
    );
    assert_eq!(wrep.result, 4096);
    assert_eq!(state.config.current().1, seq0);
    assert!(state.core.dirty_region_union().get(0));

    let (settle_tx, settle_rx) = mpsc::channel();
    state.on_settle(settle_tx);
    let settle_res = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "writable on_settle barrier",
        || settle_rx.try_recv().ok(),
    );
    assert_eq!(settle_res, Ok(()));
    let (doc1, seq1) = state.config.current();
    assert!(
        seq1 > seq0,
        "on_settle must persist MemberState::Failed before clearing dirty bits"
    );
    assert_eq!(doc1.members[1].state, MemberState::Failed);
    assert!(
        state.core.dirty_region_union().ones().next().is_none(),
        "on_settle clears dirty bits once failed data member is persisted"
    );
    let on_disk = read_verified_config_img(&fx.cfg_img).unwrap();
    assert_eq!(on_disk.meta.members[1].state, MemberState::Failed);
    drop(state);
    reactor.cancel_and_drain();

    // Verify `--read-only` boot propagates `read_only = true` into `ArrayCore`
    // so sector self-healing never issues device writes on read-only mounts.
    let mut ro_opts = StartOptions::for_pool("sbpool");
    ro_opts.host_config_dir = Some(fx.pools_dir.clone());
    ro_opts.scan = fx.scan();
    ro_opts.read_only = true;
    let reactor_ro = UringReactor::new(64).unwrap();
    let exe_ro = Rc::new(smol::LocalExecutor::new());
    let channel_ro = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_ro = Box::new(0u64);
    let ro_state = build_inprocess_coord_state(
        &ro_opts,
        &reactor_ro,
        &exe_ro,
        &channel_ro,
        &mut doorbell_ro,
    );
    assert!(ro_state.core.is_read_only());
    reactor_ro.cancel_and_drain();
}

#[test]
fn last_sweep_persists_across_coordinator_restart_and_does_not_mutate_config_seqno() {
    use ferraid_core::array::OpKind;
    use ferraid_proto::status::JobTerminalState;

    let fx = create_gpt_fixture("last_sweep_persist", "sweeppool");
    let mut opts = StartOptions::for_pool("sweeppool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let boot = spawn_with_options(opts.clone()).unwrap();
    boot.waiter.wait().unwrap();
    let seq_before = boot.peek.snapshot().status.config_seqno;
    assert_eq!(boot.peek.snapshot().last_sweep, None);

    // Run a read-only verify sweep to completion and confirm `last_sweep.json`
    // is written atomically and surfaced in CoreSnapshot without bumping ConfigPage seqno.
    let v_handle = boot.handle.scrub_or_verify(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(Instant::now() < deadline, "verify timed out");
        let snap = boot.peek.snapshot();
        if snap.status.job_by_handle(v_handle).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let snap1 = boot.peek.snapshot();
    assert_eq!(
        snap1.status.config_seqno, seq_before,
        "persisting last_sweep.json must NEVER mutate ConfigPage"
    );
    let sw1 = snap1
        .last_sweep
        .clone()
        .expect("last_sweep surfaced in CoreSnapshot");
    assert_eq!(sw1.op, OpKind::Verify);
    assert_eq!(sw1.terminal, JobTerminalState::Succeeded);
    assert_eq!(sw1.mismatched_bytes, 0);
    assert_eq!(sw1.clean_bytes, snap1.status.parity_cover);
    assert!(sw1.finished_at_unix_ms > 0);

    let cp_file = checkpoints_path(&fx.pools_dir, &snap1.status.array_guid.to_hex());
    assert_eq!(
        read_checkpoints(&cp_file)
            .unwrap()
            .and_then(|c| c.last_sweep),
        Some(sw1.clone())
    );

    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();

    // Restart coordinator: `last_sweep` is reloaded from `last_sweep.json` immediately!
    let boot2 = spawn_with_options(opts).unwrap();
    boot2.waiter.wait().unwrap();
    assert_eq!(boot2.peek.snapshot().last_sweep, Some(sw1));

    // Running a full scrub updates `last_sweep.json` to `OpKind::Scrub`.
    let s_handle = boot2.handle.scrub_or_verify(false).unwrap();
    let deadline2 = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(Instant::now() < deadline2, "scrub timed out");
        let snap = boot2.peek.snapshot();
        if snap.status.job_by_handle(s_handle).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let sw2 = boot2
        .peek
        .snapshot()
        .last_sweep
        .clone()
        .expect("scrub updated last_sweep");
    assert_eq!(sw2.op, OpKind::Scrub);
    assert_eq!(sw2.terminal, JobTerminalState::Succeeded);
    assert_eq!(sw2.repaired_parity, 0);
    assert_eq!(sw2.repaired_bytes, 0);
    assert_eq!(
        read_checkpoints(&cp_file)
            .unwrap()
            .and_then(|c| c.last_sweep),
        Some(sw2)
    );

    boot2.handle.settle().unwrap();
    boot2.handle.shutdown();
    boot2.join.join().unwrap().unwrap();
}

/// Format `path` as a newly added `MemberState::Syncing` parity disk for `fx`
/// (GPT P1 + blank zeroed P2, all-dirty host intent log, NOT added to
/// `ConfigMirror`) and commit the updated `ArrayMeta`.
fn attach_syncing_parity_to_fixture(
    fx: &GptFixture,
    path: &Path,
    kind: ParityKind,
    disk_len: u64,
    poison_fill: Option<u8>,
) -> (
    ferraid_core::meta::PayloadPartUuid,
    ferraid_core::meta::MetaPartUuid,
    u64,
) {
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;

    make_sparse(path, disk_len);
    let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
    let plan = plan_gpt_member(
        path,
        lock.as_backing_ref(),
        MemberRole::Parity,
        true,
        "syncpool",
    )
    .unwrap();
    let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
    let part_uuid = fmt.part_uuid;
    let meta_pu = fmt.meta_part_uuid.unwrap();
    let meta_slice = fmt.meta_slice.unwrap();
    let payload_start = fmt.payload_start;
    let usable_bytes = fmt.usable_bytes;
    // Explicitly zero Partition 2 so it is guaranteed blank (not in ConfigMirror).
    let zeros = AlignedBuf::new(CONFIG_MIN_BYTES as usize);
    smol::block_on(meta_slice.write_at(0, &zeros)).unwrap();
    smol::block_on(meta_slice.flush()).unwrap();
    if let Some(fill) = poison_fill {
        let poison = vec![fill; 16 * 4096];
        lock.as_file().write_all_at(&poison, payload_start).unwrap();
        lock.as_file().sync_data().unwrap();
    }
    drop(meta_slice);
    drop(lock);

    let iparams = intent_params_with_epoch(
        *fx.array_guid.as_bytes(),
        *part_uuid.as_bytes(),
        fx.region_size,
        usable_bytes,
        0,
    );
    format_host_intent_file(
        &pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &part_uuid.to_hex()),
        &iparams,
    )
    .unwrap();

    // Commit `MemberState::Syncing` on existing Ok replicas + host config only.
    let mut open_opts = crate::disk::assemble::OpenPoolOptions::for_pool(fx.array_guid.to_hex());
    open_opts.host_config_dir = Some(fx.pools_dir.clone());
    open_opts.scan = fx.scan();
    let mut lp = crate::disk::assemble::open_offline_pool(&open_opts).unwrap();
    let new_m = MemberMeta::new_parity(
        part_uuid,
        kind,
        MemberState::Syncing,
        usable_bytes,
        0,
        Some(meta_pu),
        None,
    );
    smol::block_on(lp.mirror.update(|m| m.members.push(new_m))).unwrap();
    drop(lp);
    (part_uuid, meta_pu, payload_start)
}

#[test]
fn sync_parity_parallel_qr_boots_clean_pauses_rejects_cancel_and_promotes_p2() {
    let fx = create_gpt_fixture_sized("sync_par_qr", "syncpool", 4 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("syncpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Seed known data on data-0 and data-1 and stop cleanly so P is clean.
    let boot0 = spawn_with_options(opts.clone()).unwrap();
    boot0.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x4A, 8192), 8192);
    assert_eq!(write_vdev(&boot0.handle, 1, 0, 0xB5, 8192), 8192);
    assert_eq!(write_vdev(&boot0.handle, 0, 32 * 4096, 0x6C, 8192), 8192);
    assert_eq!(flush_vdev(&boot0.handle, 0), 0);
    assert_eq!(flush_vdev(&boot0.handle, 1), 0);
    stop_clean(boot0);

    // Attach BOTH Q and R as `MemberState::Syncing` with poisoned payloads and blank P2.
    let q0 = fx._dir.path().join("q0.img");
    let r0 = fx._dir.path().join("r0.img");
    let (q_pu, _, _) =
        attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, Some(0xEE));
    let (r_pu, _, _) =
        attach_syncing_parity_to_fixture(&fx, &r0, ParityKind::R, disk_len, Some(0xDD));

    // Confirm both Q and R have blank GPT Partition 2 before boot.
    for path in [&q0, &r0] {
        let lay = find_member_gpt_layout(path).unwrap().unwrap();
        let dev = FileDev::open(path, false)
            .unwrap()
            .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
            .unwrap();
        let insp = smol::block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(insp.slots[0], SlotInspectStatus::Blank));
        assert!(matches!(insp.slots[1], SlotInspectStatus::Blank));
    }

    // Boot with a rebuild gate so we can test immediate clean boot, Cancel rejection,
    // Pause checkpointing, and Resume -> completion + P2 promotion.
    let gate = TestRebuildGate::new_with_steps(1);
    let mut gated_opts = opts.clone();
    gated_opts.rebuild_checkpoint_bytes = Some(64 << 10);
    gated_opts.test_rebuild_gate = Some(gate.clone());
    let boot = spawn_with_options(gated_opts).unwrap();
    let outcome = boot.waiter.wait().unwrap();
    assert!(
        outcome.was_clean,
        "boot with clean P + Syncing Q/R must be immediately clean, got {outcome:?}"
    );
    assert_eq!(outcome.recovered_regions, 0);

    gate.wait_parked(1);

    // Cancel MUST be rejected on online SyncParity (pause/resume-only).
    assert!(matches!(
        boot.handle
            .job_control_rpc(OpKind::SyncParity, JobAction::Cancel)
            .unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidRequest,
            ..
        })
    ));

    // Concurrent `disk replace` while `SyncParity` is active must be rejected
    // without touching active `SyncParity` checkpoints.
    let replace_err = format!(
        "{:#}",
        boot.handle
            .replace("data-0".into(), PathBuf::from("/nonexistent-spare"))
            .unwrap_err()
    );
    assert!(
        replace_err.contains("parity sync"),
        "expected parity-sync mutual exclusion error, got: {replace_err}"
    );

    // Pause -> verify paused=true -> Resume -> Pause -> graceful stop_unclean
    // persists 2 `SyncParity` entries with `clean_pause = true, cursor_bytes > 0`
    // -> reboot resumes & promotes!
    boot.handle
        .job_control_rpc(OpKind::SyncParity, JobAction::Pause)
        .unwrap()
        .expect("Pause must succeed on SyncParity");
    assert!(
        boot.handle
            .status()
            .unwrap()
            .op(OpKind::SyncParity)
            .is_some_and(|op| op.paused),
        "paused SyncParity must surface paused=true in OpProgress"
    );
    boot.handle
        .job_control_rpc(OpKind::SyncParity, JobAction::Resume)
        .unwrap()
        .expect("Resume must succeed on SyncParity");
    assert!(
        boot.handle
            .status()
            .unwrap()
            .op(OpKind::SyncParity)
            .is_some_and(|op| !op.paused),
        "resumed SyncParity must surface paused=false in OpProgress"
    );
    boot.handle
        .job_control_rpc(OpKind::SyncParity, JobAction::Pause)
        .unwrap()
        .expect("second Pause must succeed on SyncParity");
    stop_unclean(boot);

    let paused_doc = read_checkpoints(&cp_path)
        .unwrap()
        .expect("checkpoints.state must exist after paused SyncParity shutdown");
    assert_eq!(paused_doc.entries.len(), 2);
    for (entry, expected_pu) in paused_doc.entries.iter().zip([q_pu, r_pu]) {
        assert_eq!(entry.task_kind, TaskKind::SyncParity);
        assert_eq!(entry.old_part_uuid, expected_pu);
        assert_eq!(entry.new_part_uuid, expected_pu);
        assert!(entry.clean_pause);
        assert!(entry.cursor_bytes > 0);
    }

    // Reboot: resumes from `checkpoints.state` and finishes promoting both Q and R!
    let boot2 = spawn_with_options(opts).unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(outcome2.was_clean);
    let rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
    assert_eq!(rep.terminal, JobTerminalState::Succeeded, "rep={rep:?}");
    assert!(
        no_active_checkpoints(&cp_path),
        "completed SyncParity must clear checkpoints.state entries"
    );

    let st = boot2.handle.status().unwrap();
    assert_eq!(st.state, ArrayState::Healthy);
    for lbl in ["parity-0", "parity-1", "parity-2"] {
        let m = st.members.iter().find(|m| m.label() == lbl).unwrap();
        assert_eq!(m.state, MemberState::Ok, "{lbl} must be Ok");
        assert_eq!(m.health, DiskHealth::Healthy, "{lbl} must be Healthy");
    }

    // Fail BOTH data-0 AND parity-0 so reconstruction MUST come from newly promoted Q/R!
    boot2.handle.fail("data-0".into()).unwrap();
    boot2.handle.fail("parity-0".into()).unwrap();
    let (r0_rc, b0) = read_vdev(&boot2.handle, 0, 0, 8192);
    assert_eq!(r0_rc, 8192);
    assert_eq!(b0.unwrap(), vec![0x4A; 8192]);
    let (r1_rc, b1) = read_vdev(&boot2.handle, 0, 32 * 4096, 8192);
    assert_eq!(r1_rc, 8192);
    assert_eq!(b1.unwrap(), vec![0x6C; 8192]);
    stop_clean(boot2);

    // Verify Q and R's previously blank GPT Partition 2s now carry valid populated ConfigPages!
    for path in [&q0, &r0] {
        let lay = find_member_gpt_layout(path).unwrap().unwrap();
        let dev = FileDev::open(path, false)
            .unwrap()
            .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
            .unwrap();
        let insp = smol::block_on(inspect_config_device(&dev)).unwrap();
        assert!(
            insp.active_slot.is_some(),
            "promoted {} must have active ConfigPage in GPT P2: {insp:?}",
            path.display()
        );
    }
}

#[test]
fn rw_boot_flips_clean_pause_false_before_guest_io_and_corrupt_checkpoints_fallback() {
    let fx = create_gpt_fixture_sized("sync_clean_flip", "syncpool", 4 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("syncpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let boot0 = spawn_with_options(opts.clone()).unwrap();
    boot0.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x5E, 8192), 8192);
    assert_eq!(flush_vdev(&boot0.handle, 0), 0);
    stop_clean(boot0);

    let q0 = fx._dir.path().join("q0.img");
    let (q_pu, q_mu, _) =
        attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, Some(0xFE));

    // Part A: Pre-write `checkpoints.state` with `clean_pause = true` and verify
    // `assemble_and_build` flips `clean_pause = false` on disk STRICTLY BEFORE
    // guest I/O or `SyncParityJob` starts!
    write_checkpoints(
        &cp_path,
        &TaskCheckpoints::single(
            PoolGuid::try_new(fx.array_guid).unwrap(),
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: true,
                phase: 0,
                old_part_uuid: q_pu,
                new_part_uuid: q_pu,
                new_meta_part_uuid: Some(q_mu),
                new_intent_part_uuid: None,
                cursor_bytes: 64 << 10,
                parity_epoch: 0,
            },
        ),
    )
    .unwrap();
    assert!(read_checkpoints(&cp_path).unwrap().unwrap().entries[0].clean_pause);

    {
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        // Immediately after `assemble_and_build` (before boot recovery / guest IO / SyncParity):
        let on_disk = read_checkpoints(&cp_path)
            .unwrap()
            .expect("checkpoints.state must remain present");
        assert_eq!(on_disk.entries.len(), 1);
        assert!(
            !on_disk.entries[0].clean_pause,
            "R/W boot must atomically flip clean_pause=false on disk before enabling guest IO"
        );
        assert_eq!(on_disk.entries[0].cursor_bytes, 64 << 10);
        drop(state);
        reactor.cancel_and_drain();
    }

    // Part B: Corrupt `checkpoints.state` (garbage bytes) with poisoned sectors at
    // offset 0 on Q -> boot falls back cleanly to cursor 0 and overwrites poisoned Q!
    fs::write(&cp_path, [0xA5u8; 4096]).unwrap();
    let boot2 = spawn_with_options(opts).unwrap();
    let out2 = boot2.waiter.wait().unwrap();
    assert!(out2.was_clean);
    let rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
    assert_eq!(rep.terminal, JobTerminalState::Succeeded);
    assert!(no_active_checkpoints(&cp_path));

    // Fail data-0 AND parity-0: Q must reconstruct offset 0 cleanly (proving
    // corrupt checkpoints.state fell back to offset 0 and overwrote 0xFE poison).
    boot2.handle.fail("data-0".into()).unwrap();
    boot2.handle.fail("parity-0".into()).unwrap();
    let (rc, got) = read_vdev(&boot2.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.unwrap(), vec![0x5E; 8192]);
    stop_clean(boot2);
}

#[test]
fn sync_parity_absent_rw_degraded_fences_and_runtime_failure_persists_failed() {
    // Part A: Absent `MemberState::Syncing` parity on R/W degraded boot is fenced
    // `Syncing -> Failed` with `parity_epoch += 1`.
    {
        let fx = create_gpt_fixture_sized("sync_absent_fence", "syncpool", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let q0 = fx._dir.path().join("q0.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);

        let without_q = AttachedSet::new(&[&fx.d0, &fx.d1, &fx.p0]);
        let mut opts = StartOptions::for_pool("syncpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = without_q.scan();
        opts.allow_missing_disks = true;

        let boot = spawn_with_options(opts).unwrap();
        boot.waiter.wait().unwrap();
        let st = boot.handle.status().unwrap();
        let q_m = st
            .members
            .iter()
            .find(|m| m.guid == q_pu.as_guid())
            .expect("parity-1 present in status");
        assert_eq!(q_m.state, MemberState::Failed);
        assert_eq!(q_m.health, DiskHealth::Failed);
        let p_m = st.members.iter().find(|m| m.label() == "parity-0").unwrap();
        assert_eq!(p_m.state, MemberState::Ok);
        assert_eq!(p_m.health, DiskHealth::Healthy);
        stop_clean(boot);

        let cfg = read_verified_config_img(&fx.cfg_img).unwrap();
        let q_cfg = cfg.meta.member(q_pu).unwrap();
        assert_eq!(q_cfg.state, MemberState::Failed);
        assert_eq!(
            q_cfg.parity_epoch(),
            1,
            "absent Syncing parity fence must bump parity_epoch"
        );
    }

    // Part B: Failing a syncing parity (`Q`) mid-parallel-sync persists
    // `Syncing -> Failed` + `parity_epoch += 1` and removes its checkpoint while
    // sibling `R` finishes and promotes to `Ok`.
    {
        let fx = create_gpt_fixture_sized("sync_runtime_fail", "syncpool", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

        let q0 = fx._dir.path().join("q0.img");
        let r0 = fx._dir.path().join("r0.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);
        let (r_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &r0, ParityKind::R, disk_len, None);

        let gate = TestRebuildGate::new_with_steps(1);
        let mut opts = StartOptions::for_pool("syncpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.test_rebuild_gate = Some(gate.clone());

        let boot = spawn_with_options(opts).unwrap();
        boot.waiter.wait().unwrap();
        gate.wait_parked(1);

        boot.handle.fail("parity-1".into()).unwrap();
        gate.release();
        let rep = wait_job_kind_done(&boot.handle, OpKind::SyncParity);
        assert!(
            matches!(rep.terminal, JobTerminalState::Failed { .. }),
            "expected Failed terminal state when parity-1 failed mid-sync, got {rep:?}"
        );
        assert!(
            no_active_checkpoints(&cp_path),
            "checkpoints.state entries must be cleared once Q failed and R promoted"
        );
        stop_clean(boot);

        let cfg = read_verified_config_img(&fx.cfg_img).unwrap();
        let q_cfg = cfg.meta.member(q_pu).unwrap();
        assert_eq!(q_cfg.state, MemberState::Failed);
        assert_eq!(
            q_cfg.parity_epoch(),
            1,
            "runtime failure of Syncing parity must bump parity_epoch"
        );
        let r_cfg = cfg.meta.member(r_pu).unwrap();
        assert_eq!(
            r_cfg.state,
            MemberState::Ok,
            "sibling syncing parity R must still complete and promote to Ok"
        );
    }
}

#[test]
fn boot_with_resumable_rebuild_and_syncing_parity_completes_both_and_promotes_all() {
    let fx = create_gpt_fixture_2p("boot_both_rb_sync", "bothpool");
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("bothpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // 1. Seed known payload on data-0 and data-1, flush cleanly, then fail parity-0
    //    and start a gated replacement onto `p0_spare`, leaving an interrupted
    //    `RebuildParity` entry in `checkpoints.state`.
    let p0_spare = fx._dir.path().join("p0_spare.img");
    make_sparse(&p0_spare, disk_len);
    let gate = TestRebuildGate::new_with_steps(1);
    let mut boot1_opts = opts.clone();
    boot1_opts.rebuild_checkpoint_bytes = Some(64 << 10);
    boot1_opts.test_rebuild_gate = Some(gate.clone());
    let boot1 = spawn_with_options(boot1_opts).unwrap();
    boot1.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot1.handle, 0, 0, 0x3A, 8192), 8192);
    assert_eq!(write_vdev(&boot1.handle, 1, 0, 0xC5, 8192), 8192);
    assert_eq!(flush_vdev(&boot1.handle, 0), 0);
    assert_eq!(flush_vdev(&boot1.handle, 1), 0);
    boot1.handle.fail("parity-0".into()).unwrap();
    boot1
        .handle
        .replace("parity-0".into(), p0_spare.clone())
        .unwrap();
    gate.wait_parked(1);
    stop_unclean(boot1);

    let mid_doc = read_checkpoints(&cp_path)
        .unwrap()
        .expect("interrupted RebuildParity must persist in checkpoints.state");
    assert_eq!(mid_doc.entries.len(), 1);
    assert_eq!(mid_doc.entries[0].task_kind, TaskKind::ReplaceParity);

    // 2. While offline, add a 3rd parity disk R (`parity-2`) as `MemberState::Syncing`
    //    with blank zeroed P2 and poisoned payload (leaving `parity-0` Failed with
    //    its resumable `RebuildParity` checkpoint intact!).
    let r0 = fx._dir.path().join("r0.img");
    let (r_pu, _, _) =
        attach_syncing_parity_to_fixture(&fx, &r0, ParityKind::R, disk_len, Some(0xEE));

    // 3. Boot R/W: resumed RebuildParity for `parity-0` runs FIRST, and upon
    //    completion queued `SyncParity` for `parity-2` auto-launches and promotes!
    let boot2 = spawn_with_options(opts).unwrap();
    boot2.waiter.wait().unwrap();

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for both resumed RebuildParity and queued SyncParity to finish: {:?}",
            boot2.handle.status()
        );
        let st = boot2.handle.status().unwrap();
        let all_ok_healthy = st.members.len() == 5
            && st
                .members
                .iter()
                .all(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy);
        if all_ok_healthy && st.op(OpKind::SyncParity).is_none() && no_active_checkpoints(&cp_path)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Fail data-0, parity-0, AND parity-1 so reconstruction MUST come solely from newly promoted R!
    boot2.handle.fail("data-0".into()).unwrap();
    boot2.handle.fail("parity-0".into()).unwrap();
    boot2.handle.fail("parity-1".into()).unwrap();
    let (rc, got) = read_vdev(&boot2.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(
        got.unwrap(),
        vec![0x3A; 8192],
        "queued SyncParity R must reconstruct data-0 accurately after RebuildParity + SyncParity"
    );
    stop_clean(boot2);

    // Verify R's previously blank Partition 2 now holds a valid active ConfigPage and state Ok.
    let cfg = read_verified_config_img(&fx.cfg_img).unwrap();
    assert_eq!(cfg.meta.member(r_pu).unwrap().state, MemberState::Ok);
    let lay = find_member_gpt_layout(&r0).unwrap().unwrap();
    let r_p2 = FileDev::open(&r0, false)
        .unwrap()
        .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
        .unwrap();
    let insp = smol::block_on(inspect_config_device(&r_p2)).unwrap();
    assert!(
        insp.active_slot.is_some(),
        "promoted R must carry an active ConfigPage in GPT P2: {insp:?}"
    );
}

fn attach_clearing_data_to_fixture(
    fx: &GptFixture,
    path: &Path,
    slot: u8,
    disk_len: u64,
    poison_fill: Option<u8>,
) -> (
    ferraid_core::meta::PayloadPartUuid,
    ferraid_core::meta::MetaPartUuid,
    u64,
    u64,
) {
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    use ferraid_core::intent::IntentLog;
    use ferraid_core::layout::align_up;

    make_sparse(path, disk_len);
    let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
    let plan = plan_gpt_member(
        path,
        lock.as_backing_ref(),
        MemberRole::Data,
        true,
        "clearpool",
    )
    .unwrap();
    let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
    let part_uuid = fmt.part_uuid;
    let meta_pu = fmt.meta_part_uuid.unwrap();
    let meta_slice = fmt.meta_slice.unwrap();
    let payload_start = fmt.payload_start;
    let usable_bytes = fmt.usable_bytes;
    let zeros = AlignedBuf::new(CONFIG_MIN_BYTES as usize);
    smol::block_on(meta_slice.write_at(0, &zeros)).unwrap();
    smol::block_on(meta_slice.flush()).unwrap();
    if let Some(fill) = poison_fill {
        let poison = vec![fill; 16 * 4096];
        lock.as_file().write_all_at(&poison, payload_start).unwrap();
        lock.as_file().sync_data().unwrap();
    }
    drop(meta_slice);
    drop(lock);

    let mut open_opts = crate::disk::assemble::OpenPoolOptions::for_pool(fx.array_guid.to_hex());
    open_opts.host_config_dir = Some(fx.pools_dir.clone());
    open_opts.scan = fx.scan();
    let mut lp = crate::disk::assemble::open_offline_pool(&open_opts).unwrap();
    let old_cover = lp.meta.parity_cover();
    let new_cover = old_cover.max(align_up(usable_bytes, u64::from(lp.meta.io_align)));
    if new_cover.div_ceil(lp.meta.region_size) > old_cover.div_ceil(lp.meta.region_size) {
        for m in lp.meta.members_of(MemberRole::Parity) {
            if m.state != MemberState::Ok {
                continue;
            }
            let ipath = pool_intent_path(
                &fx.pools_dir,
                &fx.array_guid.to_hex(),
                &m.part_uuid.to_hex(),
            );
            let iparams = intent_params_with_epoch(
                *fx.array_guid.as_bytes(),
                *m.part_uuid.as_bytes(),
                lp.meta.region_size,
                new_cover,
                m.parity_epoch(),
            );
            let dev = FileDev::open_locked(&ipath).unwrap();
            let _ = smol::block_on(IntentLog::create(dev, iparams)).unwrap();
        }
    }
    let new_m = MemberMeta::new_data(
        part_uuid,
        DataSlot::new(slot).unwrap(),
        MemberState::Clearing,
        usable_bytes,
        Some(meta_pu),
    );
    smol::block_on(lp.mirror.update(|m| m.members.push(new_m))).unwrap();
    drop(lp);
    (part_uuid, meta_pu, payload_start, usable_bytes)
}

#[test]
fn clear_job_p0_fatal_error_during_parity_tail_atomically_fences_p0_on_promotion() {
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let small_len = 4u64 << 20;
    let big_len = 8u64 << 20;
    let region_size = 64u64 << 10;

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    make_sparse(&d0, small_len);
    make_sparse(&p0, big_len);
    make_sparse(&p1, big_len);

    let array_guid = generate_guid().unwrap();
    let mut members = Vec::new();
    let mut replicas = Vec::new();
    let d0_fmt = {
        let lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let plan = plan_gpt_member(
            &d0,
            lock.as_backing_ref(),
            MemberRole::Data,
            true,
            "tailfence",
        )
        .unwrap();
        commit_gpt_member(&d0, &lock, &plan).unwrap()
    };
    replicas.push((
        d0_fmt.meta_slice.unwrap(),
        ReplicaId::Disk(d0_fmt.meta_part_uuid.unwrap()),
    ));
    members.push(MemberMeta::new_data(
        d0_fmt.part_uuid,
        DataSlot::new(0).unwrap(),
        MemberState::Ok,
        d0_fmt.usable_bytes,
        d0_fmt.meta_part_uuid,
    ));
    let old_cover =
        ferraid_core::layout::align_up(d0_fmt.usable_bytes, u64::from(DEFAULT_IO_ALIGN));

    let mut parity_pus = Vec::new();
    for (kind, path) in [(ParityKind::P, &p0), (ParityKind::Q, &p1)] {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Parity,
            true,
            "tailfence",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        drop(lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *fmt.part_uuid.as_bytes(),
                region_size,
                old_cover,
                0,
            ),
        )
        .unwrap();
        replicas.push((
            fmt.meta_slice.unwrap(),
            ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
        ));
        parity_pus.push(fmt.part_uuid);
        members.push(MemberMeta::new_parity(
            fmt.part_uuid,
            kind,
            MemberState::Ok,
            fmt.usable_bytes,
            0,
            fmt.meta_part_uuid,
            None,
        ));
    }
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("tailfence").unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

    // Mark p0 and p1 intent logs clean first, then attach larger `d1` (8 MiB, Clearing).
    let fx = GptFixture {
        _dir: dir,
        d0,
        d1: PathBuf::new(),
        p0,
        pools_dir: pools_dir.clone(),
        cfg_img: cfg_img.clone(),
        array_guid,
        p0_guid: parity_pus[0].as_guid(),
        p1_start: d0_fmt.payload_start,
        p1_len: d0_fmt.usable_bytes,
        region_size,
    };
    let d1_path = fx._dir.path().join("d1_big.img");
    let (d1_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d1_path, 1, big_len, Some(0xAB));
    let p0_pu = parity_pus[0];

    // Drive `ClearJob` in-process so we can inject an UNPERSISTED runtime
    // `DiskHealth::Failed` on `parity-0` strictly during `ParityTail` (without
    // running `reconcile_failed_members`), and verify `ClearJob::promote_target`
    // atomically commits BOTH `d1 -> Ok` AND `p0 -> Failed` (`parity_epoch == 1`)
    // in a SINGLE `ConfigMirror` seqno increment!
    let mut opts = StartOptions::for_pool("tailfence");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let boot = assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();
    let clear_plans = boot.clear_data_plans;
    assert_eq!(clear_plans.len(), 1);
    let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
    let boot_host_path = boot.config.host_path();
    let placeholder_metadata = config::compute_metadata_status(
        boot.info.meta.config_placement,
        boot.config.disk_replica_count(),
        boot_host_path.as_deref(),
        &boot.boot_ctx.intent_log_dir,
    );
    let peek = PeekHandle::new(CoreSnapshot::placeholder(
        boot.boot_ctx.boot_id,
        boot.boot_ctx.started_at,
        &boot.info.meta,
        boot.info.seqno,
        boot.core.stats(),
        region_size,
        boot.boot_ctx.parity_cover,
        placeholder_metadata,
        boot.boot_ctx.read_only,
    ));
    let transitions =
        TransitionTracker::new(ArrayState::Healthy, boot.core.failed_disk_count(), n_parity);
    let jobs = JobRegistry::new(boot.boot_ctx.boot_id, region_size);
    jobs.recovery.abort();
    let state = Rc::new(CoordState {
        core: boot.core,
        exe: Rc::clone(&exe),
        reactor: reactor.clone(),
        doorbell: channel.doorbell(),
        inflight: Rc::new(Cell::new(0usize)),
        config: boot.config,
        members: RefCell::new(boot.members),
        jobs,
        transitions,
        boot: boot.boot_ctx,
        peek,
        dev_telemetry: boot.dev_telemetry,
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        ublk_json_path: RefCell::new(None),
        late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
        telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
        rebuild_target: RefCell::new(None),
        pending_clear_data: RefCell::new(clear_plans),
        pending_sync_parity: RefCell::new(Vec::new()),
        last_sweep: RefCell::new(boot.last_sweep),
    });

    let seqno_before = state.config.current().1;
    assert!(state.maybe_start_pending_clear_data());

    let mut failed_p0 = false;
    while state.jobs.clear.running() {
        while exe.try_tick() {}
        if !failed_p0
            && state.core.clear_disk_snapshots().is_some_and(|snaps| {
                snaps
                    .iter()
                    .any(|s| s.phase == ferraid_core::array::ClearPhase::ParityTail)
            })
        {
            // Runtime-fail P0 in ArrayCore ONLY (config still says MemberState::Ok!).
            state.core.fail_disk(DiskRef::Parity(0));
            assert_eq!(
                state.config.current().0.member(p0_pu).unwrap().state,
                MemberState::Ok
            );
            failed_p0 = true;
        }
        if !state.jobs.clear.running() {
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
    assert!(failed_p0, "ClearJob must have entered ParityTail");

    // Verify SINGLE atomic commit advanced seqno by exactly 1 and committed
    // BOTH `data-1 -> Ok` AND `parity-0 -> Failed` (`parity_epoch == 1`)!
    let (final_meta, final_seqno) = state.config.current();
    assert_eq!(
        final_seqno,
        seqno_before + 1,
        "Clearing -> Ok and failed-parity fencing must happen in ONE atomic ConfigMirror commit"
    );
    assert_eq!(final_meta.member(d1_pu).unwrap().state, MemberState::Ok);
    let p0_cfg = final_meta.member(p0_pu).unwrap();
    assert_eq!(p0_cfg.state, MemberState::Failed);
    assert_eq!(p0_cfg.parity_epoch(), 1);

    // Verify persisted host config.img reflects the exact same atomic state.
    let on_disk = read_verified_config_img(&cfg_img).unwrap();
    assert_eq!(on_disk.seqno, seqno_before + 1);
    assert_eq!(on_disk.meta.member(d1_pu).unwrap().state, MemberState::Ok);
    assert_eq!(
        on_disk.meta.member(p0_pu).unwrap().state,
        MemberState::Failed
    );
    assert_eq!(on_disk.meta.member(p0_pu).unwrap().parity_epoch(), 1);

    reactor.cancel_and_drain();
}

#[test]
fn clear_job_combined_multi_data_and_parity_chains_clear_into_sync_parity_and_pause_resume() {
    let fx = create_gpt_fixture_sized("clear_comb", "combpool", 4 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("combpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Seed known data on data-0 and data-1 and stop cleanly.
    let boot0 = spawn_with_options(opts.clone()).unwrap();
    boot0.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x29, 8192), 8192);
    assert_eq!(write_vdev(&boot0.handle, 1, 0, 0xD6, 8192), 8192);
    assert_eq!(flush_vdev(&boot0.handle, 0), 0);
    assert_eq!(flush_vdev(&boot0.handle, 1), 0);
    stop_clean(boot0);

    // Attach TWO clearing data disks (`data-2`, `data-3`) AND TWO syncing parity disks (`Q`, `R`).
    let d2 = fx._dir.path().join("d2.img");
    let d3 = fx._dir.path().join("d3.img");
    let q0 = fx._dir.path().join("q0.img");
    let r0 = fx._dir.path().join("r0.img");
    let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, Some(0xAA));
    let (d3_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d3, 3, disk_len, Some(0xBB));
    let (q_pu, _, _) =
        attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, Some(0xCC));
    let (r_pu, _, _) =
        attach_syncing_parity_to_fixture(&fx, &r0, ParityKind::R, disk_len, Some(0xDD));

    let gate = TestRebuildGate::new_with_steps(1);
    let mut gated_opts = opts.clone();
    gated_opts.test_rebuild_gate = Some(gate.clone());
    let boot = spawn_with_options(gated_opts).unwrap();

    // `boot.vdevs` retains canonical order with `expose_at_boot = false` for `Clearing` slots.
    assert_eq!(boot.vdevs.len(), 4);
    assert!(boot.vdevs[0].expose_at_boot && boot.vdevs[1].expose_at_boot);
    assert!(!boot.vdevs[2].expose_at_boot && !boot.vdevs[3].expose_at_boot);

    let outcome = boot.waiter.wait().unwrap();
    assert!(outcome.was_clean);
    gate.wait_parked(1);

    // `ferraid disk fail` MUST be refused on a `Clearing` disk.
    assert!(
        boot.handle.fail("data-2".into()).is_err(),
        "fail must be refused on Clearing data disk"
    );
    assert!(
        boot.handle
            .preview_plan_rpc(PlanAction::DiskFail {
                disk: "data-2".into()
            })
            .unwrap()
            .is_err(),
        "preview DiskFail must be refused on Clearing data disk"
    );

    // `OpKind::Clear` rejects Cancel and supports Pause -> Resume.
    assert!(matches!(
        boot.handle
            .job_control_rpc(OpKind::Clear, JobAction::Cancel)
            .unwrap(),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidRequest,
            ..
        })
    ));
    boot.handle
        .job_control_rpc(OpKind::Clear, JobAction::Pause)
        .unwrap()
        .expect("Pause must succeed on Clear");
    assert!(
        boot.handle
            .status()
            .unwrap()
            .op(OpKind::Clear)
            .is_some_and(|op| op.paused)
    );
    boot.handle
        .job_control_rpc(OpKind::Clear, JobAction::Resume)
        .unwrap()
        .expect("Resume must succeed on Clear");

    // Release gate: ClearJob finishes BOTH data-2 & data-3, then chains into
    // single-pass parallel SyncParityJob for Q & R!
    gate.release();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for Clear -> SyncParity chain: {:?}",
            boot.handle.status()
        );
        let st = boot.handle.status().unwrap();
        let all_ok = st.members.len() == 7
            && st
                .members
                .iter()
                .all(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy);
        if all_ok
            && st.op(OpKind::Clear).is_none()
            && st.op(OpKind::SyncParity).is_none()
            && no_active_checkpoints(&cp_path)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Both promoted clearing disks emitted LateAttachRequests with fresh config_hash_hex!
    let mut late_reqs = boot.late_attach_rx.drain_eventfd_and_recv();
    late_reqs.sort_by(|a, b| a.vdev.label.cmp(&b.vdev.label));
    assert_eq!(late_reqs.len(), 2);
    assert_eq!(late_reqs[0].vdev.label, "data-2");
    assert_eq!(late_reqs[1].vdev.label, "data-3");
    assert!(late_reqs.iter().all(|r| !r.config_hash_hex.is_empty()));

    // Verify newly promoted Q/R reconstruct data-0 when data-0 + parity-0 fail!
    boot.handle.fail("data-0".into()).unwrap();
    boot.handle.fail("parity-0".into()).unwrap();
    let (rc, got) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.unwrap(), vec![0x29; 8192]);
    stop_clean(boot);

    let cfg = read_verified_config_img(&fx.cfg_img).unwrap();
    for pu in [d2_pu, d3_pu, q_pu, r_pu] {
        assert_eq!(cfg.meta.member(pu).unwrap().state, MemberState::Ok);
    }
    for path in [&d2, &d3, &q0, &r0] {
        let lay = find_member_gpt_layout(path).unwrap().unwrap();
        let p2 = FileDev::open(path, false)
            .unwrap()
            .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
            .unwrap();
        let insp = smol::block_on(inspect_config_device(&p2)).unwrap();
        assert!(
            insp.active_slot.is_some(),
            "promoted {} must carry active ConfigPage in GPT P2",
            path.display()
        );
    }
}

#[test]
fn clear_job_crash_resume_payload_and_parity_tail_plus_corrupt_checkpoints_fallback() {
    use ferraid_core::checkpoints::{CLEAR_PHASE_PARITY_TAIL, CLEAR_PHASE_PAYLOAD};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let small_len = 4u64 << 20;
    let big_len = 8u64 << 20;
    let region_size = 64u64 << 10;

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    make_sparse(&d0, small_len);
    make_sparse(&p0, big_len);

    let array_guid = generate_guid().unwrap();
    let mut members = Vec::new();
    let mut replicas = Vec::new();
    let d0_fmt = {
        let lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let plan = plan_gpt_member(
            &d0,
            lock.as_backing_ref(),
            MemberRole::Data,
            true,
            "clrcrash",
        )
        .unwrap();
        commit_gpt_member(&d0, &lock, &plan).unwrap()
    };
    replicas.push((
        d0_fmt.meta_slice.unwrap(),
        ReplicaId::Disk(d0_fmt.meta_part_uuid.unwrap()),
    ));
    members.push(MemberMeta::new_data(
        d0_fmt.part_uuid,
        DataSlot::new(0).unwrap(),
        MemberState::Ok,
        d0_fmt.usable_bytes,
        d0_fmt.meta_part_uuid,
    ));
    let existing_cover =
        ferraid_core::layout::align_up(d0_fmt.usable_bytes, u64::from(DEFAULT_IO_ALIGN));
    let p0_fmt = {
        let lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
        let plan = plan_gpt_member(
            &p0,
            lock.as_backing_ref(),
            MemberRole::Parity,
            true,
            "clrcrash",
        )
        .unwrap();
        commit_gpt_member(&p0, &lock, &plan).unwrap()
    };
    format_host_intent_file(
        &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p0_fmt.part_uuid.to_hex()),
        &intent_params_with_epoch(
            *array_guid.as_bytes(),
            *p0_fmt.part_uuid.as_bytes(),
            region_size,
            existing_cover,
            0,
        ),
    )
    .unwrap();
    replicas.push((
        p0_fmt.meta_slice.unwrap(),
        ReplicaId::Disk(p0_fmt.meta_part_uuid.unwrap()),
    ));
    members.push(MemberMeta::new_parity(
        p0_fmt.part_uuid,
        ParityKind::P,
        MemberState::Ok,
        p0_fmt.usable_bytes,
        0,
        p0_fmt.meta_part_uuid,
        None,
    ));
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("clrcrash").unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

    let fx = GptFixture {
        _dir: dir,
        d0,
        d1: PathBuf::new(),
        p0,
        pools_dir: pools_dir.clone(),
        cfg_img: cfg_img.clone(),
        array_guid,
        p0_guid: p0_fmt.part_uuid.as_guid(),
        p1_start: d0_fmt.payload_start,
        p1_len: d0_fmt.usable_bytes,
        region_size,
    };
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    // Boot once cleanly to write live data on d0 and settle p0.
    let mut base_opts = StartOptions::for_pool("clrcrash");
    base_opts.host_config_dir = Some(fx.pools_dir.clone());
    base_opts.scan = fx.scan();
    let boot0 = spawn_with_options(base_opts.clone()).unwrap();
    boot0.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x71, 8192), 8192);
    assert_eq!(flush_vdev(&boot0.handle, 0), 0);
    stop_clean(boot0);

    // Attach larger poisoned `data-1` (8 MiB -> Payload + ParityTail).
    let d1_path = fx._dir.path().join("d1_big.img");
    let (d1_pu, _, d1_payload_start, _) =
        attach_clearing_data_to_fixture(&fx, &d1_path, 1, big_len, Some(0xFE));

    // 1. Boot 1 gated mid-Payload -> stop_unclean persists ClearData Payload checkpoint!
    let gate1 = TestRebuildGate::new_with_steps(1);
    let mut opts1 = base_opts.clone();
    opts1.rebuild_checkpoint_bytes = Some(64 << 10);
    opts1.test_rebuild_gate = Some(gate1.clone());
    let boot1 = spawn_with_options(opts1).unwrap();
    boot1.waiter.wait().unwrap();
    gate1.wait_parked(1);
    stop_unclean(boot1);

    let cp1 = read_checkpoints(&cp_path)
        .unwrap()
        .expect("mid-Payload stop must write ClearData checkpoint");
    assert_eq!(cp1.entries.len(), 1);
    assert_eq!(cp1.entries[0].task_kind, TaskKind::ClearData);
    assert_eq!(cp1.entries[0].old_part_uuid, d1_pu);
    assert_eq!(cp1.entries[0].phase, CLEAR_PHASE_PAYLOAD);
    assert!(cp1.entries[0].clean_pause);
    assert!(cp1.entries[0].cursor_bytes > 0);

    // 2. Boot 2 gated into ParityTail -> verify mandatory Payload -> ParityTail
    //    checkpoint is written on disk before ParityTail completes, then stop_unclean!
    let mut opts2 = base_opts.clone();
    opts2.rebuild_checkpoint_bytes = Some(64 << 10);
    // Allow enough steps to finish Payload and enter ParityTail, then park.
    let gate2 = TestRebuildGate::new_with_steps(24);
    opts2.test_rebuild_gate = Some(gate2.clone());
    let boot2 = spawn_with_options(opts2).unwrap();
    boot2.waiter.wait().unwrap();
    // Wait until checkpoints.state flips to CLEAR_PHASE_PARITY_TAIL (stepping gate if needed).
    let tail_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Ok(Some(doc)) = read_checkpoints(&cp_path)
            && doc
                .entries
                .iter()
                .any(|e| e.old_part_uuid == d1_pu && e.phase == CLEAR_PHASE_PARITY_TAIL)
        {
            break;
        }
        assert!(
            Instant::now() < tail_deadline,
            "timed out waiting for Payload -> ParityTail checkpoint"
        );
        gate2.release();
        std::thread::sleep(Duration::from_millis(10));
    }
    stop_unclean(boot2);

    let cp2 = read_checkpoints(&cp_path)
        .unwrap()
        .expect("mid-ParityTail checkpoint must exist");
    if let Some(entry) = cp2.entries.iter().find(|e| e.old_part_uuid == d1_pu) {
        assert_eq!(entry.phase, CLEAR_PHASE_PARITY_TAIL);
        assert!(entry.cursor_bytes >= existing_cover);
    }

    // 3. If still Clearing, corrupt checkpoints.state + re-poison offset 0 of d1 ->
    //    Boot 3 falls back to Payload @ 0, zeroes poisoned prefix, promotes Ok,
    //    and verifies 0 mismatches!
    let still_clearing = read_verified_config_img(&cfg_img)
        .unwrap()
        .meta
        .member(d1_pu)
        .unwrap()
        .state
        == MemberState::Clearing;
    if still_clearing {
        fs::write(&cp_path, [0xA5u8; 4096]).unwrap();
        let f = OpenOptions::new().write(true).open(&d1_path).unwrap();
        f.write_all_at(&[0xEE; 8192], d1_payload_start).unwrap();
        f.sync_data().unwrap();
    }

    let boot3 = spawn_with_options(base_opts).unwrap();
    boot3.waiter.wait().unwrap();
    let done_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(Instant::now() < done_deadline);
        let st = boot3.handle.status().unwrap();
        if st.op(OpKind::Clear).is_none()
            && st
                .members
                .iter()
                .all(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy)
            && no_active_checkpoints(&cp_path)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Verify data-1 offset 0 is strictly 0x00 and full array verify has 0 mismatches!
    let (rc, got_d1) = read_vdev(&boot3.handle, 1, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got_d1.unwrap(), vec![0u8; 8192]);
    let vh = boot3.handle.scrub_or_verify(true).unwrap();
    let v_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(Instant::now() < v_deadline);
        let st = boot3.handle.status().unwrap();
        if let Some(done) = st
            .recent_jobs
            .iter()
            .find(|j| j.boot_id == vh.boot_id && j.job_id == vh.job_id)
        {
            assert_eq!(done.terminal, JobTerminalState::Succeeded);
            match &done.outcome {
                JobOutcome::Verify { report } => assert_eq!(report.mismatched_bytes, 0),
                other => panic!("expected Verify outcome, got {other:?}"),
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    stop_clean(boot3);
}

#[test]
fn clear_job_p0_failure_mid_parity_tail_fences_p0_before_checkpoint_advances() {
    use ferraid_core::checkpoints::CLEAR_PHASE_PARITY_TAIL;
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};

    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let small_len = 4u64 << 20;
    let big_len = 8u64 << 20;
    let region_size = 64u64 << 10;

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    make_sparse(&d0, small_len);
    make_sparse(&p0, big_len);
    make_sparse(&p1, big_len);

    let array_guid = generate_guid().unwrap();
    let mut members = Vec::new();
    let mut replicas = Vec::new();
    let d0_fmt = {
        let lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let plan = plan_gpt_member(
            &d0,
            lock.as_backing_ref(),
            MemberRole::Data,
            true,
            "tailckpt",
        )
        .unwrap();
        commit_gpt_member(&d0, &lock, &plan).unwrap()
    };
    replicas.push((
        d0_fmt.meta_slice.unwrap(),
        ReplicaId::Disk(d0_fmt.meta_part_uuid.unwrap()),
    ));
    members.push(MemberMeta::new_data(
        d0_fmt.part_uuid,
        DataSlot::new(0).unwrap(),
        MemberState::Ok,
        d0_fmt.usable_bytes,
        d0_fmt.meta_part_uuid,
    ));
    let existing_cover =
        ferraid_core::layout::align_up(d0_fmt.usable_bytes, u64::from(DEFAULT_IO_ALIGN));

    let mut parity_pus = Vec::new();
    for (kind, path) in [(ParityKind::P, &p0), (ParityKind::Q, &p1)] {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Parity,
            true,
            "tailckpt",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        drop(lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *fmt.part_uuid.as_bytes(),
                region_size,
                existing_cover,
                0,
            ),
        )
        .unwrap();
        replicas.push((
            fmt.meta_slice.unwrap(),
            ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
        ));
        parity_pus.push(fmt.part_uuid);
        members.push(MemberMeta::new_parity(
            fmt.part_uuid,
            kind,
            MemberState::Ok,
            fmt.usable_bytes,
            0,
            fmt.meta_part_uuid,
            None,
        ));
    }
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("tailckpt").unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

    let fx = GptFixture {
        _dir: dir,
        d0,
        d1: PathBuf::new(),
        p0,
        pools_dir: pools_dir.clone(),
        cfg_img: cfg_img.clone(),
        array_guid,
        p0_guid: parity_pus[0].as_guid(),
        p1_start: d0_fmt.payload_start,
        p1_len: d0_fmt.usable_bytes,
        region_size,
    };
    let d1_path = fx._dir.path().join("d1_big.img");
    let (d1_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d1_path, 1, big_len, Some(0xAB));
    let p0_pu = parity_pus[0];
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    // Drive `ClearJob` in-process with small periodic checkpoint threshold (64 KiB)
    // and ZERO 1s housekeeping ticks so ONLY `ClearJob`'s own checkpoint barrier
    // can persist `parity-0 -> Failed`!
    let mut opts = StartOptions::for_pool("tailckpt");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(64 << 10);

    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let boot = assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();
    let clear_plans = boot.clear_data_plans;
    let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
    let boot_host_path = boot.config.host_path();
    let placeholder_metadata = config::compute_metadata_status(
        boot.info.meta.config_placement,
        boot.config.disk_replica_count(),
        boot_host_path.as_deref(),
        &boot.boot_ctx.intent_log_dir,
    );
    let peek = PeekHandle::new(CoreSnapshot::placeholder(
        boot.boot_ctx.boot_id,
        boot.boot_ctx.started_at,
        &boot.info.meta,
        boot.info.seqno,
        boot.core.stats(),
        region_size,
        boot.boot_ctx.parity_cover,
        placeholder_metadata,
        boot.boot_ctx.read_only,
    ));
    let transitions =
        TransitionTracker::new(ArrayState::Healthy, boot.core.failed_disk_count(), n_parity);
    let jobs = JobRegistry::new(boot.boot_ctx.boot_id, region_size);
    jobs.recovery.abort();
    let state = Rc::new(CoordState {
        core: boot.core,
        exe: Rc::clone(&exe),
        reactor: reactor.clone(),
        doorbell: channel.doorbell(),
        inflight: Rc::new(Cell::new(0usize)),
        config: boot.config,
        members: RefCell::new(boot.members),
        jobs,
        transitions,
        boot: boot.boot_ctx,
        peek,
        dev_telemetry: boot.dev_telemetry,
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        ublk_json_path: RefCell::new(None),
        late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
        telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
        rebuild_target: RefCell::new(None),
        pending_clear_data: RefCell::new(clear_plans),
        pending_sync_parity: RefCell::new(Vec::new()),
        last_sweep: RefCell::new(boot.last_sweep),
    });

    assert!(state.maybe_start_pending_clear_data());
    let mut failed_p0 = false;
    let mut observed_fenced_before_promote = false;
    while state.jobs.clear.running() {
        while exe.try_tick() {}
        if !failed_p0
            && state.core.clear_disk_snapshots().is_some_and(|snaps| {
                snaps
                    .iter()
                    .any(|s| s.phase == ferraid_core::array::ClearPhase::ParityTail)
            })
        {
            state.core.fail_disk(DiskRef::Parity(0));
            assert_eq!(
                state.config.current().0.member(p0_pu).unwrap().state,
                MemberState::Ok
            );
            failed_p0 = true;
        }
        if failed_p0
            && let Ok(Some(doc)) = read_checkpoints(&cp_path)
            && doc.entries.iter().any(|e| {
                e.old_part_uuid == d1_pu
                    && e.phase == CLEAR_PHASE_PARITY_TAIL
                    && e.cursor_bytes > existing_cover
            })
        {
            // Strictly BEFORE `d1` promotes, `p0` MUST already be durably fenced
            // `Failed` with `parity_epoch == 1` in `config.img`!
            let on_disk = read_verified_config_img(&cfg_img).unwrap();
            let p0_disk = on_disk.meta.member(p0_pu).unwrap();
            assert_eq!(
                p0_disk.state,
                MemberState::Failed,
                "ParityTail checkpoint advanced past existing_cover before P0 failure was persisted!"
            );
            assert_eq!(
                p0_disk.parity_epoch(),
                1,
                "P0 parity_epoch must be bumped before ParityTail checkpoint advances"
            );
            if on_disk.meta.member(d1_pu).unwrap().state == MemberState::Clearing {
                observed_fenced_before_promote = true;
            }
        }
        if !state.jobs.clear.running() {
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
    assert!(failed_p0);
    assert!(
        observed_fenced_before_promote,
        "must observe P0 durably fenced (Failed, epoch=1) when ParityTail checkpoint advances while d1 is still Clearing"
    );
    assert_eq!(
        read_verified_config_img(&cfg_img)
            .unwrap()
            .meta
            .member(d1_pu)
            .unwrap()
            .state,
        MemberState::Ok
    );
    reactor.cancel_and_drain();
}

#[test]
fn replace_during_active_clear_preempts_clear_preserves_rebuild_checkpoint_and_resumes_clear() {
    let fx = create_gpt_fixture_sized("clear_preempt", "preemptpool", 4 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("preemptpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    // Seed known data on data-0 and data-1 and stop cleanly.
    let boot0 = spawn_with_options(opts.clone()).unwrap();
    boot0.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x5A, 8192), 8192);
    assert_eq!(write_vdev(&boot0.handle, 1, 0, 0xA5, 8192), 8192);
    assert_eq!(flush_vdev(&boot0.handle, 0), 0);
    assert_eq!(flush_vdev(&boot0.handle, 1), 0);
    stop_clean(boot0);

    // Attach poisoned `data-2` (`MemberState::Clearing`).
    let d2 = fx._dir.path().join("d2_preempt.img");
    let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, Some(0xEE));

    let gate = TestRebuildGate::new_with_steps(1);
    let mut gated_opts = opts;
    gated_opts.rebuild_checkpoint_bytes = Some(64 << 10);
    gated_opts.test_rebuild_gate = Some(gate.clone());
    let boot = spawn_with_options(gated_opts).unwrap();
    boot.waiter.wait().unwrap();
    gate.wait_parked(1);

    // `preview_online_plan` must reject BOTH `DiskReplace` and `DiskReattach`
    // targeting a `Clearing` member immediately at `--dry-run` preview time.
    let dummy_spare = fx._dir.path().join("dummy_spare.img");
    make_sparse(&dummy_spare, disk_len);
    assert!(
        boot.handle
            .preview_plan_rpc(PlanAction::DiskReplace {
                disk: "data-2".into(),
                new_dev: dummy_spare.display().to_string(),
            })
            .unwrap()
            .is_err(),
        "preview DiskReplace on Clearing data-2 must fail"
    );
    assert!(
        boot.handle
            .preview_plan_rpc(PlanAction::DiskReattach {
                disk: "data-2".into(),
            })
            .unwrap()
            .is_err(),
        "preview DiskReattach on Clearing data-2 must fail"
    );

    // Fail live `data-0` while `ClearJob` is running on `data-2`, then start
    // urgent `replace data-0`: `ReplaceJob` MUST preempt `ClearJob` so the two
    // jobs never race or wipe each other's `checkpoints.state` entries!
    boot.handle.fail("data-0".into()).unwrap();
    let d0_spare = fx._dir.path().join("d0_spare.img");
    make_sparse(&d0_spare, disk_len);
    gate.hold();
    boot.handle
        .replace("data-0".into(), d0_spare)
        .expect("urgent replace during active ClearJob must succeed by preempting ClearJob");

    // Confirm `ClearJob` is no longer running and `checkpoints.state` holds
    // ONLY `TaskKind::RebuildData` (not wiped by `ClearJob`!).
    let st_mid = boot.handle.status().unwrap();
    assert!(
        st_mid.op(OpKind::Clear).is_none(),
        "ClearJob must be preempted while ReplaceJob runs"
    );
    assert!(
        st_mid.op(OpKind::Rebuild).is_some(),
        "ReplaceJob must be active after preempting ClearJob"
    );
    let mid_cp = read_checkpoints(&cp_path)
        .unwrap()
        .expect("RebuildData checkpoint must be present");
    assert_eq!(mid_cp.entries.len(), 1);
    assert_eq!(mid_cp.entries[0].task_kind, TaskKind::RebuildData);

    // Release gate: `ReplaceJob` finishes `data-0` AND automatically chains back
    // into `ClearJob` for `data-2`, promoting BOTH to `Ok` + `Healthy`!
    gate.release();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for ReplaceJob -> resumed ClearJob completion: {:?}",
            boot.handle.status()
        );
        let st = boot.handle.status().unwrap();
        let all_ok = st.members.len() == 4
            && st
                .members
                .iter()
                .all(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy);
        if all_ok
            && st.op(OpKind::Rebuild).is_none()
            && st.op(OpKind::Clear).is_none()
            && no_active_checkpoints(&cp_path)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Verify rebuilt `data-0` has exact original data AND cleared `data-2` is all-zero!
    let (rc0, b0) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(rc0, 8192);
    assert_eq!(b0.unwrap(), vec![0x5A; 8192]);
    let (rc2, b2) = read_vdev(&boot.handle, 2, 0, 8192);
    assert_eq!(rc2, 8192);
    assert_eq!(b2.unwrap(), vec![0u8; 8192]);
    stop_clean(boot);

    let final_cfg = read_verified_config_img(&fx.cfg_img).unwrap();
    assert_eq!(final_cfg.meta.member(d2_pu).unwrap().state, MemberState::Ok);
}

pub(super) fn build_inprocess_coord_state_full(
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> (Rc<CoordState>, Option<boot::MatchedResumeSpare>) {
    let boot = assemble_core(opts, reactor, exe, channel, doorbell_buf).unwrap();
    let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
    let region_size = boot.core.layout().region_size();
    let boot_host_path = boot.config.host_path();
    let placeholder_metadata = config::compute_metadata_status(
        boot.info.meta.config_placement,
        boot.config.disk_replica_count(),
        boot_host_path.as_deref(),
        &boot.boot_ctx.intent_log_dir,
    );
    let peek = PeekHandle::new(CoreSnapshot::placeholder(
        boot.boot_ctx.boot_id,
        boot.boot_ctx.started_at,
        &boot.info.meta,
        boot.info.seqno,
        boot.core.stats(),
        region_size,
        boot.boot_ctx.parity_cover,
        placeholder_metadata,
        boot.boot_ctx.read_only,
    ));
    let transitions =
        TransitionTracker::new(ArrayState::Healthy, boot.core.failed_disk_count(), n_parity);
    let jobs = JobRegistry::new(boot.boot_ctx.boot_id, region_size);
    if let Some(gate) = boot.boot_ctx.test_rebuild_gate.clone() {
        jobs.rebuild
            .set_test_step_gate(Some((gate.clone(), channel.doorbell())));
        jobs.sync_parity
            .set_test_step_gate(Some((gate.clone(), channel.doorbell())));
        jobs.clear
            .set_test_step_gate(Some((gate, channel.doorbell())));
    }
    jobs.recovery.abort();
    let resume_rebuild = boot.resume_rebuild;
    let state = Rc::new(CoordState {
        core: boot.core,
        exe: Rc::clone(exe),
        reactor: reactor.clone(),
        doorbell: channel.doorbell(),
        inflight: Rc::new(Cell::new(0usize)),
        config: boot.config,
        members: RefCell::new(boot.members),
        jobs,
        transitions,
        boot: boot.boot_ctx,
        peek,
        dev_telemetry: boot.dev_telemetry,
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        ublk_json_path: RefCell::new(None),
        late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
        telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
        rebuild_target: RefCell::new(None),
        pending_clear_data: RefCell::new(boot.clear_data_plans),
        pending_sync_parity: RefCell::new(boot.sync_parity_plans),
        last_sweep: RefCell::new(boot.last_sweep),
    });
    (state, resume_rebuild)
}

fn create_oversized_clear_fixture(
    name: &str,
    small_len: u64,
    big_len: u64,
    region_size: u64,
    parity_kinds: &[ParityKind],
) -> (GptFixture, Vec<ferraid_core::meta::PayloadPartUuid>, u64) {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let p1 = (parity_kinds.len() >= 2).then(|| dir.path().join("p1.img"));
    make_sparse(&d0, small_len);
    make_sparse(&p0, big_len);
    if let Some(ref q) = p1 {
        make_sparse(q, big_len);
    }

    let array_guid = generate_guid().unwrap();
    let mut members = Vec::new();
    let mut replicas = Vec::new();
    let d0_fmt = {
        let lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let plan =
            plan_gpt_member(&d0, lock.as_backing_ref(), MemberRole::Data, true, name).unwrap();
        commit_gpt_member(&d0, &lock, &plan).unwrap()
    };
    replicas.push((
        d0_fmt.meta_slice.unwrap(),
        ReplicaId::Disk(d0_fmt.meta_part_uuid.unwrap()),
    ));
    members.push(MemberMeta::new_data(
        d0_fmt.part_uuid,
        DataSlot::new(0).unwrap(),
        MemberState::Ok,
        d0_fmt.usable_bytes,
        d0_fmt.meta_part_uuid,
    ));
    let existing_cover =
        ferraid_core::layout::align_up(d0_fmt.usable_bytes, u64::from(DEFAULT_IO_ALIGN));

    let mut parity_pus = Vec::new();
    let parity_paths: Vec<&PathBuf> = std::iter::once(&p0).chain(p1.iter()).collect();
    for (&kind, path) in parity_kinds.iter().zip(parity_paths) {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan =
            plan_gpt_member(path, lock.as_backing_ref(), MemberRole::Parity, true, name).unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        drop(lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *fmt.part_uuid.as_bytes(),
                region_size,
                existing_cover,
                0,
            ),
        )
        .unwrap();
        replicas.push((
            fmt.meta_slice.unwrap(),
            ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
        ));
        parity_pus.push(fmt.part_uuid);
        members.push(MemberMeta::new_parity(
            fmt.part_uuid,
            kind,
            MemberState::Ok,
            fmt.usable_bytes,
            0,
            fmt.meta_part_uuid,
            None,
        ));
    }
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

    let fx = GptFixture {
        _dir: dir,
        pools_dir,
        cfg_img,
        d0,
        d1: PathBuf::new(),
        p0,
        array_guid,
        p0_guid: parity_pus[0].as_guid(),
        p1_start: d0_fmt.payload_start,
        p1_len: d0_fmt.usable_bytes,
        region_size,
    };
    (fx, parity_pus, existing_cover)
}

#[allow(clippy::too_many_arguments)]
fn swap_config_to_sealable_memfd(
    state: Rc<CoordState>,
    cfg_img: &Path,
    memfd_dir: &Path,
    memfd_name: &str,
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> (Rc<CoordState>, OwnedFd) {
    use std::os::unix::io::AsRawFd;

    let host_memfd = create_sealable_memfd(memfd_name);
    {
        let cfg_bytes = fs::read(cfg_img).unwrap();
        let mut f = File::from(host_memfd.try_clone().unwrap());
        std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
        f.sync_all().unwrap();
    }
    let cfg_link = memfd_dir.join(format!("{memfd_name}.img"));
    let _ = fs::remove_file(&cfg_link);
    symlink(
        format!("/proc/self/fd/{}", host_memfd.as_raw_fd()),
        &cfg_link,
    )
    .unwrap();
    let memfd_uring = UringDev::open(&cfg_link, reactor.clone()).unwrap();
    let pool_guid = PoolGuid::try_from(state.boot.array_guid).unwrap();
    let (init_doc, init_seqno) = state.config.current();
    let (memfd_mirror, _) = drive_inprocess(exe, reactor, channel, doorbell_buf, async move {
        ConfigMirror::assemble_tagged(
            vec![(
                memfd_uring,
                ReplicaId::Host(0),
                crate::disk::assemble::MirrorReplicaTag::Host(cfg_link),
            )],
            Some(&pool_guid),
        )
        .await
        .unwrap()
    });
    let bs = Rc::try_unwrap(state).ok().expect("sole CoordState Rc");
    let wrapped = Rc::new(CoordState {
        config: Rc::new(config::ConfigManager::new(
            memfd_mirror,
            None,
            init_doc,
            init_seqno,
        )),
        ..bs
    });
    (wrapped, host_memfd)
}

#[test]
fn clear_job_pause_resume_persists_clean_pause_and_flush_errors_hold_persisted_cursor() {
    use ferraid_core::checkpoints::{CLEAR_PHASE_PARITY_TAIL, CLEAR_PHASE_PAYLOAD};

    let (fx, _parity_pus, existing_cover) =
        create_oversized_clear_fixture("clrpau", 8 << 20, 12 << 20, 64 << 10, &[ParityKind::P]);
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    // Attach two clearing disks: oversized d1 (Payload + ParityTail) and same-size d2 (Payload).
    let d1_path = fx._dir.path().join("d1_big.img");
    let d2_path = fx._dir.path().join("d2_small.img");
    let (d1_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d1_path, 1, 12 << 20, Some(0xAA));
    let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2_path, 2, 8 << 20, Some(0xBB));

    let gate = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("clrpau");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(64 << 10);
    opts.test_rebuild_gate = Some(gate.clone());

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let (state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    let read_entry = |pu: ferraid_core::meta::PayloadPartUuid| {
        read_checkpoints(&cp_path)
            .unwrap()
            .and_then(|c| c.entries.into_iter().find(|e| e.old_part_uuid == pu))
    };

    // 1. Start ClearJob with 1-step gate so step 1 completes its periodic checkpoint
    //    and parks cleanly at `gate` before we trigger online Pause.
    assert!(state.maybe_start_pending_clear_data());
    let ver_start = state.peek.snapshot().snapshot_version;
    let (step1_d1, step1_d2) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear step 1 periodic checkpoint",
        || {
            if state.peek.snapshot().snapshot_version < ver_start + 2 {
                return None;
            }
            let e1 = read_entry(d1_pu)?;
            let e2 = read_entry(d2_pu)?;
            (e1.cursor_bytes > 0 && e2.cursor_bytes > 0 && !e1.clean_pause && !e2.clean_pause)
                .then_some((e1, e2))
        },
    );

    // Online Pause during step 2 -> verify clean_pause = true persisted -> Resume ->
    // verify clean_pause = false persisted before stepping (`clear_clean_pause_on_resume`).
    let gate2 = TestRebuildGate::new_held();
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate2.clone(), channel.doorbell())));
    let ver_before_pause = state.peek.snapshot().snapshot_version;
    gate.release();
    while exe.try_tick() {}
    assert!(reactor.has_inflight(), "step 2 IO must be in flight");
    assert!(state.jobs.clear.request_pause());
    let (paused_d1, paused_d2) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear clean pause",
        || {
            if state.peek.snapshot().snapshot_version <= ver_before_pause {
                return None;
            }
            let e1 = read_entry(d1_pu)?;
            let e2 = read_entry(d2_pu)?;
            (e1.clean_pause
                && e2.clean_pause
                && e1.cursor_bytes > step1_d1.cursor_bytes
                && e2.cursor_bytes > step1_d2.cursor_bytes)
                .then_some((e1, e2))
        },
    );

    // Resume with 1-step gate: `take_resumed_from_pause` flips `clean_pause = false`
    // at the paused cursor BEFORE step 3 advances it, then step 3 writes its periodic
    // checkpoint and parks at `gate3`.
    let gate3 = TestRebuildGate::new_with_steps(1);
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate3.clone(), channel.doorbell())));
    let ver_before_resume = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.clear.request_resume());
    let (after_resume_d1, after_resume_d2) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear clean_pause cleared on resume",
        || {
            if state.peek.snapshot().snapshot_version <= ver_before_resume {
                return None;
            }
            let e1 = read_entry(d1_pu)?;
            let e2 = read_entry(d2_pu)?;
            (!e1.clean_pause && !e2.clean_pause).then_some((e1, e2))
        },
    );
    assert_eq!(after_resume_d1.phase, CLEAR_PHASE_PAYLOAD);
    assert_eq!(after_resume_d2.phase, CLEAR_PHASE_PAYLOAD);

    let (cur_d1_before_fault, cur_d2_before_fault) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear step 3 periodic checkpoint",
        || {
            if state.peek.snapshot().snapshot_version < ver_before_resume + 2 {
                return None;
            }
            let e1 = read_entry(d1_pu)?;
            let e2 = read_entry(d2_pu)?;
            (e1.cursor_bytes > paused_d1.cursor_bytes && e2.cursor_bytes > paused_d2.cursor_bytes)
                .then_some((e1.cursor_bytes, e2.cursor_bytes))
        },
    );

    // 2. Payload flush error on d1 (data_idx = 1) during Pause while sibling d2 succeeds:
    //    d1 MUST hold persisted_cursor and clean_pause = false, while d2 gets clean_pause = true
    //    (`any_clean == true`, `all_ok == false` -> triggers `cadence.mark_paused()` + `mark_attempt_failed()`).
    let _fault_guard = clear::inject_test_clear_flush_fault(clear::TestClearFlushFault::Payload(1));
    let gate4 = TestRebuildGate::new_held();
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate4.clone(), channel.doorbell())));
    let ver_before_pfault = state.peek.snapshot().snapshot_version;
    gate3.release();
    while exe.try_tick() {}
    assert!(reactor.has_inflight(), "step 4 IO must be in flight");
    assert!(state.jobs.clear.request_pause());
    let (e1_fault, e2_fault) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear partial payload flush fault on pause",
        || {
            if state.peek.snapshot().snapshot_version <= ver_before_pfault {
                return None;
            }
            let e1 = read_entry(d1_pu)?;
            let e2 = read_entry(d2_pu)?;
            (e2.clean_pause && e2.cursor_bytes > cur_d2_before_fault).then_some((e1, e2))
        },
    );
    assert_eq!(
        e1_fault.cursor_bytes, cur_d1_before_fault,
        "failed Payload flush on d1 must hold persisted_cursor"
    );
    assert!(
        !e1_fault.clean_pause,
        "failed Payload flush on d1 must keep clean_pause = false"
    );
    assert!(e2_fault.clean_pause);
    drop(_fault_guard);

    // Resume after partial clean pause: `mark_paused()` ensures d2's `clean_pause` clears!
    state.jobs.clear.set_test_step_gate(None);
    let ver_before_r2 = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.clear.request_resume());
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear d2 clean_pause cleared after mark_paused resume",
        || {
            (state.peek.snapshot().snapshot_version > ver_before_r2)
                .then(|| read_entry(d2_pu).filter(|e| !e.clean_pause))
                .flatten()
        },
    );

    // 3. Advance d1 into ParityTail (d2 finishes and promotes), do a clean ParityTail
    //    Pause to clear `cadence.retry_after`, then inject `flush_clear_parity_tail`
    //    errors during BOTH Periodic and Pause!
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "d1 enters ParityTail with checkpoint",
        || {
            read_entry(d1_pu)
                .filter(|e| e.phase == CLEAR_PHASE_PARITY_TAIL && e.cursor_bytes >= existing_cover)
        },
    );
    let gate_tail_clean = TestRebuildGate::new_held();
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate_tail_clean.clone(), channel.doorbell())));
    let ver_tail_clean_pause = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.clear.request_pause());
    let tail_clean_entry = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "d1 clean ParityTail pause clears retry_after",
        || {
            if state.peek.snapshot().snapshot_version <= ver_tail_clean_pause {
                return None;
            }
            read_entry(d1_pu).filter(|e| e.phase == CLEAR_PHASE_PARITY_TAIL && e.clean_pause)
        },
    );
    let tail_cur_before = tail_clean_entry.cursor_bytes;

    // 3a. Resume with 1-step gate + ParityTail flush error on Periodic checkpoint:
    //     first `clear_clean_pause_on_resume` clears `clean_pause = false`, then
    //     step hits `flush_clear_parity_tail() Err` (`clear.rs:482-484`), holds
    //     `persisted_cursor`, and calls `cadence.mark_attempt_failed()`.
    let _tail_periodic_fault =
        clear::inject_test_clear_flush_fault(clear::TestClearFlushFault::ParityTail);
    let gate_tail_periodic = TestRebuildGate::new_with_steps(1);
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate_tail_periodic.clone(), channel.doorbell())));
    let cursor_before_tail_periodic = state.core.clear_report().unwrap().progress.cursor;
    assert!(state.jobs.clear.request_resume());
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "ParityTail periodic flush failure",
        || {
            let cur = state.core.clear_report()?.progress.cursor;
            (!clear::has_pending_test_clear_flush_fault() && cur > cursor_before_tail_periodic)
                .then_some(())
        },
    );
    let e_tail_periodic = read_entry(d1_pu).expect("d1 ParityTail checkpoint after periodic fault");
    assert_eq!(
        e_tail_periodic.cursor_bytes, tail_cur_before,
        "failed ParityTail periodic flush must not advance persisted_cursor"
    );
    assert!(!e_tail_periodic.clean_pause);
    drop(_tail_periodic_fault);

    // 3b. Gate 1 step in ParityTail with injected ParityTail flush error on Pause
    //     (Pause bypasses `retry_after`): hits `flush_clear_parity_tail() Err`,
    //     holds cursor, writes `clean_pause = false`.
    let _tail_pause_fault =
        clear::inject_test_clear_flush_fault(clear::TestClearFlushFault::ParityTail);
    let gate_tail_pause = TestRebuildGate::new_held();
    state
        .jobs
        .clear
        .set_test_step_gate(Some((gate_tail_pause.clone(), channel.doorbell())));
    let ver_before_tail_pause = state.peek.snapshot().snapshot_version;
    gate_tail_periodic.release();
    while exe.try_tick() {}
    assert!(
        reactor.has_inflight(),
        "ParityTail step IO must be in flight"
    );
    assert!(state.jobs.clear.request_pause());
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "ParityTail pause flush failure",
        || {
            (!clear::has_pending_test_clear_flush_fault()
                && state.peek.snapshot().snapshot_version > ver_before_tail_pause)
                .then(|| read_entry(d1_pu))
                .flatten()
        },
    );
    let e_tail_pause = read_entry(d1_pu).expect("d1 ParityTail checkpoint");
    assert_eq!(
        e_tail_pause.cursor_bytes, tail_cur_before,
        "failed ParityTail pause flush must not advance persisted_cursor"
    );
    assert!(
        !e_tail_pause.clean_pause,
        "failed ParityTail pause flush must keep clean_pause = false"
    );
    drop(_tail_pause_fault);

    // Release gate, resume from pause, and let ClearJob finish and promote d1.
    state.jobs.clear.set_test_step_gate(None);
    assert!(state.jobs.clear.request_resume());
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear job finishes",
        || (!state.jobs.clear.running()).then_some(()),
    );
    let completed = state
        .peek
        .snapshot()
        .status
        .last_job(OpKind::Clear)
        .expect("Clear completed")
        .clone();
    assert_eq!(completed.terminal, JobTerminalState::Succeeded);
    assert!(no_active_checkpoints(&cp_path));
    reactor.cancel_and_drain();
}

#[test]
fn sync_parity_job_pause_resume_and_flush_errors_hold_persisted_cursor() {
    let fx = create_gpt_fixture_sized("sync_pause_err", "sppool", 8 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let q0 = fx._dir.path().join("q0.img");
    let r0 = fx._dir.path().join("r0.img");
    let (q_pu, _, _) = attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);
    let (r_pu, _, _) = attach_syncing_parity_to_fixture(&fx, &r0, ParityKind::R, disk_len, None);

    let gate1 = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("sppool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(64 << 10);
    opts.test_rebuild_gate = Some(gate1.clone());

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let (state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    let read_entry = |pu: ferraid_core::meta::PayloadPartUuid| {
        read_checkpoints(&cp_path)
            .unwrap()
            .and_then(|c| c.entries.into_iter().find(|e| e.old_part_uuid == pu))
    };

    // 1. Let step 1 complete its periodic checkpoint and park at `gate1`.
    state.maybe_start_pending_sync_parity();
    assert!(state.jobs.sync_parity.running());
    let ver_start = state.peek.snapshot().snapshot_version;
    let (step1_q, step1_r) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity step 1 periodic checkpoint",
        || {
            if state.peek.snapshot().snapshot_version < ver_start + 2 {
                return None;
            }
            let eq = read_entry(q_pu)?;
            let er = read_entry(r_pu)?;
            (eq.cursor_bytes > 0 && er.cursor_bytes > 0 && !eq.clean_pause && !er.clean_pause)
                .then_some((eq, er))
        },
    );

    // Online Pause during step 2 -> clean_pause = true persisted.
    let gate2 = TestRebuildGate::new_held();
    state
        .jobs
        .sync_parity
        .set_test_step_gate(Some((gate2.clone(), channel.doorbell())));
    let ver_before_pause = state.peek.snapshot().snapshot_version;
    gate1.release();
    while exe.try_tick() {}
    assert!(
        reactor.has_inflight(),
        "sync_parity step 2 must be in flight"
    );
    assert!(state.jobs.sync_parity.request_pause());
    let (q_paused, r_paused) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity clean pause",
        || {
            if state.peek.snapshot().snapshot_version <= ver_before_pause {
                return None;
            }
            let eq = read_entry(q_pu)?;
            let er = read_entry(r_pu)?;
            (eq.clean_pause
                && er.clean_pause
                && eq.cursor_bytes > step1_q.cursor_bytes
                && er.cursor_bytes > step1_r.cursor_bytes)
                .then_some((eq, er))
        },
    );
    assert_eq!(q_paused.cursor_bytes, r_paused.cursor_bytes);

    // Resume with 1-step gate + periodic transient flush fault on Q (parity_idx = 1):
    // First, `take_resumed_from_pause` runs `clear_clean_pause_on_resume` (`clean_pause = false`),
    // then step 3's Periodic checkpoint hits `Some(Err(EAGAIN))` on Q (holding Q's cursor)
    // while R advances (`cadence.mark_attempt_failed()`), then parks at `gate3`.
    let _periodic_fault = sync_parity::inject_test_sync_parity_flush_fault(
        sync_parity::TestSyncParityFlushFault::TransientErr(1),
    );
    let gate3 = TestRebuildGate::new_with_steps(1);
    state
        .jobs
        .sync_parity
        .set_test_step_gate(Some((gate3.clone(), channel.doorbell())));
    let ver_before_resume = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.sync_parity.request_resume());
    let (q_after_periodic, r_after_periodic) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity resume + periodic flush fault on Q",
        || {
            if state.peek.snapshot().snapshot_version < ver_before_resume + 2 {
                return None;
            }
            let eq = read_entry(q_pu)?;
            let er = read_entry(r_pu)?;
            (!eq.clean_pause && !er.clean_pause && er.cursor_bytes > r_paused.cursor_bytes)
                .then_some((eq, er))
        },
    );
    assert_eq!(
        q_after_periodic.cursor_bytes, q_paused.cursor_bytes,
        "transient Periodic flush failure on Q must hold Q's persisted_cursor"
    );
    assert!(!q_after_periodic.clean_pause);
    drop(_periodic_fault);

    // 2. Online Pause with transient flush failure on Q while R succeeds:
    //    Q holds persisted_cursor and stays `clean_pause = false`; R advances with
    //    `clean_pause = true` (`any_clean == true`, `all_ok == false` -> `mark_paused()` + `mark_attempt_failed()`).
    let _pause_fault = sync_parity::inject_test_sync_parity_flush_fault(
        sync_parity::TestSyncParityFlushFault::TransientErr(1),
    );
    let gate4 = TestRebuildGate::new_held();
    state
        .jobs
        .sync_parity
        .set_test_step_gate(Some((gate4.clone(), channel.doorbell())));
    let ver_before_pfault = state.peek.snapshot().snapshot_version;
    gate3.release();
    while exe.try_tick() {}
    assert!(
        reactor.has_inflight(),
        "sync_parity step 4 must be in flight"
    );
    assert!(state.jobs.sync_parity.request_pause());
    let (q_pause_err, r_pause_ok) = pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity partial pause flush fault",
        || {
            if state.peek.snapshot().snapshot_version <= ver_before_pfault {
                return None;
            }
            let eq = read_entry(q_pu)?;
            let er = read_entry(r_pu)?;
            (er.clean_pause && er.cursor_bytes > r_after_periodic.cursor_bytes).then_some((eq, er))
        },
    );
    assert_eq!(
        q_pause_err.cursor_bytes, q_paused.cursor_bytes,
        "failed Pause flush on Q must hold Q's persisted_cursor"
    );
    assert!(
        !q_pause_err.clean_pause,
        "failed Pause flush on Q must keep clean_pause = false"
    );
    assert!(r_pause_ok.clean_pause);
    drop(_pause_fault);

    // Resume after partial clean pause: `mark_paused()` guarantees R's `clean_pause` clears!
    let gate5 = TestRebuildGate::new_with_steps(1);
    state
        .jobs
        .sync_parity
        .set_test_step_gate(Some((gate5.clone(), channel.doorbell())));
    let ver_before_r2 = state.peek.snapshot().snapshot_version;
    assert!(state.jobs.sync_parity.request_resume());
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity R clean_pause cleared on resume",
        || {
            (state.peek.snapshot().snapshot_version > ver_before_r2)
                .then(|| read_entry(r_pu).filter(|e| !e.clean_pause))
                .flatten()
        },
    );

    // Shutdown cleanly & test the `None` (missing slot) periodic flush arm on a fresh run.
    state.shutdown_flag.set(true);
    gate5.release();
    state.jobs.wake_all_for_shutdown();
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "sync_parity interrupted",
        || (!state.jobs.sync_parity.running()).then_some(()),
    );
    drop(state);
    reactor.cancel_and_drain();

    // Fresh in-process boot to exercise `MissingSlot(1)` on Periodic flush without retry sleep.
    let gate_b2 = TestRebuildGate::new_with_steps(1);
    opts.test_rebuild_gate = Some(gate_b2.clone());
    let reactor2 = UringReactor::new(64).unwrap();
    let exe2 = Rc::new(smol::LocalExecutor::new());
    let channel2 = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf2 = Box::new(0u64);
    let (state2, _) =
        build_inprocess_coord_state_full(&opts, &reactor2, &exe2, &channel2, &mut doorbell_buf2);
    let q_cur_before_missing = read_entry(q_pu).unwrap().cursor_bytes;
    let r_cur_before_missing = read_entry(r_pu).unwrap().cursor_bytes;
    let _missing_fault = sync_parity::inject_test_sync_parity_flush_fault(
        sync_parity::TestSyncParityFlushFault::MissingSlot(1),
    );
    state2.maybe_start_pending_sync_parity();
    let ver_b2 = state2.peek.snapshot().snapshot_version;
    let (q_after_missing, _) = pump_inprocess_until(
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        "sync_parity missing slot periodic flush",
        || {
            if state2.peek.snapshot().snapshot_version < ver_b2 + 2 {
                return None;
            }
            let eq = read_entry(q_pu)?;
            let er = read_entry(r_pu)?;
            (er.cursor_bytes > r_cur_before_missing).then_some((eq, er))
        },
    );
    assert_eq!(
        q_after_missing.cursor_bytes, q_cur_before_missing,
        "missing flush result slot must hold Q's persisted_cursor"
    );
    drop(_missing_fault);

    // Release gate and complete promotion of both Q and R.
    state2.jobs.sync_parity.set_test_step_gate(None);
    gate_b2.release();
    pump_inprocess_until(
        &exe2,
        &reactor2,
        &channel2,
        &mut doorbell_buf2,
        "sync_parity finishes cleanly",
        || (!state2.jobs.sync_parity.running()).then_some(()),
    );
    let done = state2
        .peek
        .snapshot()
        .status
        .last_job(OpKind::SyncParity)
        .expect("SyncParity completed")
        .clone();
    assert_eq!(done.terminal, JobTerminalState::Succeeded);
    assert!(no_active_checkpoints(&cp_path));
    reactor2.cancel_and_drain();
}

#[test]
fn clear_job_parity_tail_refuses_checkpoint_advance_when_parity_fence_commit_fails() {
    use ferraid_core::checkpoints::CLEAR_PHASE_PARITY_TAIL;
    use std::os::unix::io::AsRawFd;

    let (fx, parity_pus, existing_cover) = create_oversized_clear_fixture(
        "tailerr",
        4 << 20,
        8 << 20,
        64 << 10,
        &[ParityKind::P, ParityKind::Q],
    );
    let d1_path = fx._dir.path().join("d1_big.img");
    let (d1_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d1_path, 1, 8 << 20, Some(0xAB));
    let p0_pu = parity_pus[0];
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    let mut opts = StartOptions::for_pool("tailerr");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(64 << 10);

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let (boot_state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
    let (state, host_memfd) = swap_config_to_sealable_memfd(
        boot_state,
        &fx.cfg_img,
        fx._dir.path(),
        "tailerr_host_cfg",
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
    );
    // Keep the sealed host memfd as the sole config replica even during promotion
    // (as in a host-only-config pool without an extra writable Partition 2 replica),
    // so both `ensure_parity_tail_fenced` AND `promote_target` observe commit failure.
    for plan in state.pending_clear_data.borrow_mut().iter_mut() {
        plan.meta_dev = None;
        plan.meta_part_uuid = None;
    }

    assert!(state.maybe_start_pending_clear_data());
    let mut sealed_and_failed = false;
    let mut saw_tail_progress_past_existing_cover = false;
    let deadline = Instant::now() + Duration::from_secs(15);
    while state.jobs.clear.running() {
        assert!(Instant::now() < deadline, "ClearJob timed out");
        while exe.try_tick() {}
        if !sealed_and_failed
            && state.core.clear_disk_snapshots().is_some_and(|snaps| {
                snaps
                    .iter()
                    .any(|s| s.phase == ferraid_core::array::ClearPhase::ParityTail)
            })
        {
            // Seal sole config replica BEFORE failing parity-0 so `ensure_parity_tail_fenced`
            // fails its config commit and refuses to advance checkpoints past `existing_cover`.
            unsafe {
                assert_eq!(
                    libc::fcntl(
                        host_memfd.as_raw_fd(),
                        libc::F_ADD_SEALS,
                        libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
                    ),
                    0
                );
            }
            state.core.fail_disk(DiskRef::Parity(0));
            sealed_and_failed = true;
        }
        if sealed_and_failed {
            if state.core.clear_disk_snapshots().is_some_and(|snaps| {
                snaps.iter().any(|s| {
                    s.phase == ferraid_core::array::ClearPhase::ParityTail
                        && s.flushed_tail_cursor > existing_cover
                })
            }) {
                saw_tail_progress_past_existing_cover = true;
            }
            if let Ok(Some(doc)) = read_checkpoints(&cp_path) {
                for e in doc.entries.iter().filter(|e| e.old_part_uuid == d1_pu) {
                    if e.phase == CLEAR_PHASE_PARITY_TAIL {
                        assert!(
                            e.cursor_bytes <= existing_cover,
                            "ParityTail checkpoint ({}) must stay <= existing_cover ({existing_cover}) when fencing commit fails",
                            e.cursor_bytes
                        );
                    }
                }
            }
        }
        if !state.jobs.clear.running() {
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
    assert!(sealed_and_failed, "ClearJob must have entered ParityTail");
    assert!(
        saw_tail_progress_past_existing_cover,
        "ClearJob must have stepped ParityTail past existing_cover so ensure_parity_tail_fenced ran"
    );
    assert_eq!(
        state.config.current().0.member(p0_pu).unwrap().state,
        MemberState::Ok
    );
    assert_eq!(
        state.config.current().0.member(d1_pu).unwrap().state,
        MemberState::Clearing
    );
    let done = state
        .peek
        .snapshot()
        .status
        .last_job(OpKind::Clear)
        .expect("Clear completed")
        .clone();
    assert!(
        matches!(done.terminal, JobTerminalState::Failed { ref message } if message.contains("config commit failed")),
        "expected promotion commit failure on sealed config, got {done:?}"
    );
    reactor.cancel_and_drain();
    drop(host_memfd);
}

#[test]
fn crashed_sync_parity_and_parity_replace_recompute_dirty_regions_and_propagate_errors() {
    // Part A: Crashed (`clean_pause == false`) resume of `SyncParityJob` with dirty region 0
    //         below cursor recomputes stripes < cursor before advancing.
    {
        let fx = create_gpt_fixture_sized("sync_recomp", "srpool", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

        let mut opts = StartOptions::for_pool("srpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();

        let boot0 = spawn_with_options(opts.clone()).unwrap();
        boot0.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x11, 8192), 8192);
        assert_eq!(write_vdev(&boot0.handle, 1, 0, 0x22, 8192), 8192);
        stop_clean(boot0);

        let q0 = fx._dir.path().join("q0.img");
        let (q_pu, q_mu, q_payload_start) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);

        // Boot gated, dirty region 0 with new data `0x99` on data-0, and stop unclean
        // so witness parity P retains dirty region 0 on disk.
        let gate = TestRebuildGate::new_with_steps(1);
        let mut gated_opts = opts.clone();
        gated_opts.test_rebuild_gate = Some(gate.clone());
        let boot1 = spawn_with_options(gated_opts).unwrap();
        boot1.waiter.wait().unwrap();
        gate.wait_parked(1);
        assert_eq!(write_vdev(&boot1.handle, 0, 0, 0x99, 8192), 8192);
        assert_eq!(flush_vdev(&boot1.handle, 0), 0);
        stop_unclean(boot1);

        // Poison Q's region 0 (below cursor 256 KiB) and stamp an unclean checkpoint at 256 KiB.
        {
            let f = OpenOptions::new().write(true).open(&q0).unwrap();
            f.write_all_at(&[0xEE; 8192], q_payload_start).unwrap();
            f.sync_data().unwrap();
        }
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(
                PoolGuid::try_new(fx.array_guid).unwrap(),
                TaskCheckpoint {
                    task_kind: TaskKind::SyncParity,
                    clean_pause: false,
                    phase: 0,
                    old_part_uuid: q_pu,
                    new_part_uuid: q_pu,
                    new_meta_part_uuid: Some(q_mu),
                    new_intent_part_uuid: None,
                    cursor_bytes: 256 << 10,
                    parity_epoch: 0,
                },
            ),
        )
        .unwrap();

        // Reboot R/W: `SyncParityJob::run` MUST recompute dirty region 0 (< 256 KiB) via
        // `core.parity_sync_regions(&[0])` before advancing from 256 KiB to EOF.
        let boot2 = spawn_with_options(opts).unwrap();
        let out2 = boot2.waiter.wait().unwrap();
        assert!(!out2.was_clean && out2.recovered_regions > 0);
        let rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
        assert!(no_active_checkpoints(&cp_path));

        boot2.handle.fail("data-0".into()).unwrap();
        boot2.handle.fail("parity-0".into()).unwrap();
        let (rc, got) = read_vdev(&boot2.handle, 0, 0, 8192);
        assert_eq!(rc, 8192);
        assert_eq!(
            got.unwrap(),
            vec![0x99; 8192],
            "crashed SyncParity resume must recompute dirty region 0 below cursor"
        );
        stop_clean(boot2);
    }

    // Part B: `SyncParityJob::run` propagates `parity_sync_regions` error cleanly.
    {
        let fx = create_gpt_fixture_sized("sync_recomp_err", "srepool", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

        let q0 = fx._dir.path().join("q0.img");
        let (q_pu, q_mu, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(
                PoolGuid::try_new(fx.array_guid).unwrap(),
                TaskCheckpoint {
                    task_kind: TaskKind::SyncParity,
                    clean_pause: false,
                    phase: 0,
                    old_part_uuid: q_pu,
                    new_part_uuid: q_pu,
                    new_meta_part_uuid: Some(q_mu),
                    new_intent_part_uuid: None,
                    cursor_bytes: 256 << 10,
                    parity_epoch: 0,
                },
            ),
        )
        .unwrap();

        let mut opts = StartOptions::for_pool("srepool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        // Ensure `recompute_regions` is non-empty (region 0 is dirty on freshly formatted P0).
        assert!(
            state
                .pending_sync_parity
                .borrow()
                .iter()
                .any(|p| p.recompute_regions.contains(&0))
        );
        state.maybe_start_pending_sync_parity();
        assert!(state.jobs.sync_parity.running());
        // Kill Q BEFORE `job.run()` executes `parity_sync_regions` so it returns Err(Dead).
        state.core.fail_disk(DiskRef::Parity(1));
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "sync_parity recompute error",
            || (!state.jobs.sync_parity.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::SyncParity)
            .expect("SyncParity failed job")
            .clone();
        assert!(matches!(done.terminal, JobTerminalState::Failed { .. }));
        assert_eq!(
            state.config.current().0.member(q_pu).unwrap().state,
            MemberState::Failed
        );
        assert!(no_active_checkpoints(&cp_path));
        reactor.cancel_and_drain();
    }

    // Part C: Crashed (`clean_pause == false`) resume of parity `ReplaceJob` recomputes
    //         dirty regions < cursor before advancing (`replace.rs:954-957`).
    {
        let fx = create_gpt_fixture_2p("rep_par_recomp", "rprpool");
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

        let mut opts = StartOptions::for_pool("rprpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();

        let boot0 = spawn_with_options(opts.clone()).unwrap();
        boot0.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot0.handle, 0, 0, 0x33, 8192), 8192);
        assert_eq!(write_vdev(&boot0.handle, 1, 0, 0x44, 8192), 8192);
        stop_clean(boot0);

        let q_spare = fx._dir.path().join("q_spare.img");
        make_sparse(&q_spare, disk_len);
        let gate = TestRebuildGate::new_with_steps(1);
        let mut gated_opts = opts.clone();
        gated_opts.rebuild_checkpoint_bytes = Some(64 << 10);
        gated_opts.test_rebuild_gate = Some(gate.clone());
        let boot1 = spawn_with_options(gated_opts).unwrap();
        boot1.waiter.wait().unwrap();
        boot1.handle.fail("parity-1".into()).unwrap();
        boot1
            .handle
            .replace("parity-1".into(), q_spare.clone())
            .unwrap();
        gate.wait_parked(1);
        // Dirty region 0 on surviving witness P while parity-1 replacement is mid-flight!
        assert_eq!(write_vdev(&boot1.handle, 0, 0, 0xAA, 8192), 8192);
        assert_eq!(flush_vdev(&boot1.handle, 0), 0);
        stop_unclean(boot1);

        // Poison q_spare's region 0 (below 256 KiB) and rewrite checkpoint with clean_pause = false.
        let sp_lay = find_member_gpt_layout(&q_spare).unwrap().unwrap();
        {
            let f = OpenOptions::new().write(true).open(&q_spare).unwrap();
            f.write_all_at(&[0xEE; 8192], sp_lay.payload_start).unwrap();
            f.sync_data().unwrap();
        }
        let mut cp = read_checkpoints(&cp_path).unwrap().unwrap();
        assert_eq!(cp.entries.len(), 1);
        assert_eq!(cp.entries[0].task_kind, TaskKind::ReplaceParity);
        cp.entries[0].clean_pause = false;
        cp.entries[0].cursor_bytes = 256 << 10;
        write_checkpoints(&cp_path, &cp).unwrap();

        let boot2 = spawn_with_options(opts).unwrap();
        let out2 = boot2.waiter.wait().unwrap();
        assert!(!out2.was_clean && out2.recovered_regions > 0);
        let rep = wait_job_kind_done(&boot2.handle, OpKind::SyncParity);
        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
        assert!(no_active_checkpoints(&cp_path));

        boot2.handle.fail("data-0".into()).unwrap();
        boot2.handle.fail("parity-0".into()).unwrap();
        let (rc, got) = read_vdev(&boot2.handle, 0, 0, 8192);
        assert_eq!(rc, 8192);
        assert_eq!(
            got.unwrap(),
            vec![0xAA; 8192],
            "crashed parity ReplaceJob resume must recompute dirty region 0 below cursor"
        );
        stop_clean(boot2);
    }

    // Part D: Parity `ReplaceJob::run` propagates `parity_sync_regions` error (`replace.rs:968`).
    {
        let fx = create_gpt_fixture_2p("rep_par_err", "rperr");
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let mut opts = StartOptions::for_pool("rperr");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        state.core.fail_disk(DiskRef::Parity(1));

        let q_spare = fx._dir.path().join("q_spare_err.img");
        make_sparse(&q_spare, disk_len);
        let backing = open_exclusive_backing::<ReadWrite>(&q_spare).unwrap();
        let target =
            crate::disk::preflight::VerifiedTarget::for_existing_member(q_spare.clone(), backing)
                .unwrap();
        let resolved = state.resolve("parity-1").unwrap();
        assert!(state.claim_replace_slot(MemberRole::Parity).is_ok());
        let job = replace::ReplaceJob::new(
            Rc::clone(&state),
            replace::ReplaceParams {
                disk: "parity-1".into(),
                resolved,
                spare_path_buf: q_spare,
                self_replace: false,
                start_bytes: 256 << 10,
                recompute_regions: vec![0],
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();

        let state_fail = Rc::clone(&state);
        state.spawn(async move {
            job.run(target, move |res| {
                res.expect("prep_and_swap must accept before recompute");
                // Kill parity-1 right before `parity_sync_regions` runs -> returns Err(Dead).
                state_fail.core.fail_disk(DiskRef::Parity(1));
            })
            .await;
        });
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "parity ReplaceJob recompute failure",
            || (!state.jobs.sync_parity.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::SyncParity)
            .expect("ReplaceParity failed job")
            .clone();
        assert!(matches!(done.terminal, JobTerminalState::Failed { .. }));
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
        assert!(no_active_checkpoints(&cp_path));
        reactor.cancel_and_drain();
    }
}

#[test]
fn clear_job_fatal_disk_error_isolates_clearing_failed_and_promotes_sibling() {
    use crate::io::metered_dev::MeteredUringDev;
    use ferraid_core::array::{ArrayCore, DataMemberInit, ParityMemberInit};
    use ferraid_core::intent::IntentLog;
    use ferraid_proto::telemetry::IoClass;
    use std::os::unix::io::AsRawFd;

    let fx = create_gpt_fixture_sized("clear_fail_iso", "cfiso", 4 << 20, 64 << 10);
    let disk_len = fs::metadata(&fx.p0).unwrap().len();
    let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

    // Attach two clearing data disks: d2 (slot 2) and d3 (slot 3).
    let d2_path = fx._dir.path().join("d2_bad.img");
    let d3_path = fx._dir.path().join("d3_good.img");
    let (d2_pu, _, _, d2_usable) =
        attach_clearing_data_to_fixture(&fx, &d2_path, 2, disk_len, Some(0xAA));
    let (d3_pu, _, _, d3_usable) =
        attach_clearing_data_to_fixture(&fx, &d3_path, 3, disk_len, Some(0xBB));

    // Back d2's ArrayCore slot with a sealable memfd so we can inject a genuine fatal
    // kernel EPERM write error mid-clear (`Clearing -> ClearingFailed`).
    let d2_memfd = create_sealable_memfd("clear_fail_d2");
    {
        let f = File::from(d2_memfd.try_clone().unwrap());
        f.set_len(d2_usable).unwrap();
    }
    let d2_link = fx._dir.path().join("d2_memfd_slot.img");
    symlink(format!("/proc/self/fd/{}", d2_memfd.as_raw_fd()), &d2_link).unwrap();

    let gate = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("cfiso");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    opts.rebuild_checkpoint_bytes = Some(64 << 10);
    opts.test_rebuild_gate = Some(gate.clone());

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let (boot_state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    // Move `ConfigMirror` onto a host memfd FIRST so `d0/d1/p0` release their P2 locks,
    // then swap `boot_state.core` so data-2 uses our sealable memfd while d0/d1/d3/p0
    // use their real payload slices and p0's real intent file.
    let (boot_state, _cfg_memfd) = swap_config_to_sealable_memfd(
        boot_state,
        &fx.cfg_img,
        fx._dir.path(),
        "cfiso_host_cfg",
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
    );
    let layout = *boot_state.core.layout();
    let io_align = boot_state.core.io_align();
    let bs = Rc::try_unwrap(boot_state).ok().expect("sole CoordState Rc");
    drop(bs.core);
    for plan in bs.pending_clear_data.borrow_mut().iter_mut() {
        plan.meta_dev = None;
    }
    let open_slice = |path: &Path, start: u64, len: u64, class: IoClass| {
        let u = UringDev::open(path, reactor.clone())
            .unwrap()
            .slice(start, len)
            .unwrap();
        MeteredUringDev::new(u, class)
    };
    let d0_lay = find_member_gpt_layout(&fx.d0).unwrap().unwrap();
    let d1_lay = find_member_gpt_layout(&fx.d1).unwrap().unwrap();
    let d3_lay = find_member_gpt_layout(&d3_path).unwrap().unwrap();
    let p0_lay = find_member_gpt_layout(&fx.p0).unwrap().unwrap();
    let d3_uring = UringDev::open(&d3_path, reactor.clone()).unwrap();
    let d3_meta_dev = d3_uring
        .slice(d3_lay.meta_start.unwrap(), d3_lay.meta_len.unwrap())
        .unwrap();
    let d3_payload_dev = MeteredUringDev::new(
        d3_uring.slice(d3_lay.payload_start, d3_usable).unwrap(),
        IoClass::Data,
    );
    for plan in bs.pending_clear_data.borrow_mut().iter_mut() {
        if plan.part_uuid == d3_pu {
            plan.meta_dev = Some(d3_meta_dev.clone());
        } else {
            plan.meta_part_uuid = None;
        }
    }
    let d2_mem_dev = MeteredUringDev::new(
        UringDev::open(&d2_link, reactor.clone()).unwrap(),
        IoClass::Data,
    );
    let p0_intent_path =
        pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &fx.p0_guid.to_hex());
    let p0_intent_dev = MeteredUringDev::new(
        UringDev::open(&p0_intent_path, reactor.clone()).unwrap(),
        IoClass::Intent,
    );
    let p0_intent = drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
        IntentLog::open(p0_intent_dev).await.unwrap()
    });
    let new_core = ArrayCore::new(
        layout,
        io_align,
        vec![
            DataMemberInit::Healthy {
                slot: DataSlot::new(0).unwrap(),
                dev: open_slice(
                    &fx.d0,
                    d0_lay.payload_start,
                    d0_lay.payload_len,
                    IoClass::Data,
                ),
            },
            DataMemberInit::Healthy {
                slot: DataSlot::new(1).unwrap(),
                dev: open_slice(
                    &fx.d1,
                    d1_lay.payload_start,
                    d1_lay.payload_len,
                    IoClass::Data,
                ),
            },
            DataMemberInit::Clearing {
                slot: DataSlot::new(2).unwrap(),
                dev: d2_mem_dev,
            },
            DataMemberInit::Clearing {
                slot: DataSlot::new(3).unwrap(),
                dev: d3_payload_dev,
            },
        ],
        vec![ParityMemberInit::Healthy {
            kind: ParityKind::P,
            dev: open_slice(
                &fx.p0,
                p0_lay.payload_start,
                p0_lay.payload_len,
                IoClass::Parity,
            ),
            intent: p0_intent,
        }],
    )
    .unwrap();
    let state = Rc::new(CoordState {
        core: new_core,
        ..bs
    });

    assert!(state.maybe_start_pending_clear_data());
    let ver0 = state.peek.snapshot().snapshot_version;
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear step 1 checkpoints written",
        || {
            if state.peek.snapshot().snapshot_version < ver0 + 2 {
                return None;
            }
            let cp = read_checkpoints(&cp_path).ok()??;
            (cp.entries
                .iter()
                .any(|e| e.old_part_uuid == d2_pu && e.cursor_bytes > 0)
                && cp
                    .entries
                    .iter()
                    .any(|e| e.old_part_uuid == d3_pu && e.cursor_bytes > 0))
            .then_some(())
        },
    );

    // Seal d2's memfd so step 2 hits fatal EPERM -> DataSlotState::ClearingFailed ->
    // `ClearJob::record_failed_target` isolates d2 while sibling d3 completes and promotes!
    unsafe {
        assert_eq!(
            libc::fcntl(
                d2_memfd.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
            ),
            0
        );
    }
    state.jobs.clear.set_test_step_gate(None);
    gate.release();
    pump_inprocess_until(
        &exe,
        &reactor,
        &channel,
        &mut doorbell_buf,
        "clear job isolates failed disk and promotes sibling",
        || (!state.jobs.clear.running()).then_some(()),
    );

    // Critical failure-isolation invariants:
    // - d2 is ClearingFailed in runtime health, NEVER MemberState::Failed in ConfigMirror
    //   (preserving P = 1 parity tolerance), and its checkpoint is removed.
    // - Sibling d3 promoted to MemberState::Ok / DiskHealth::Healthy.
    assert_eq!(
        state.core.disk_health(DiskRef::Data(2)),
        Some(DiskHealth::ClearingFailed)
    );
    assert_eq!(
        state.core.disk_health(DiskRef::Data(3)),
        Some(DiskHealth::Healthy)
    );
    let (doc, _) = state.config.current();
    assert_eq!(
        doc.member(d2_pu).unwrap().state,
        MemberState::Clearing,
        "failed clearing disk must keep MemberState::Clearing in config"
    );
    assert_eq!(doc.member(d3_pu).unwrap().state, MemberState::Ok);
    assert_eq!(
        state.peek.snapshot().status.state,
        ArrayState::Healthy,
        "ClearingFailed must not consume P = 1 parity tolerance"
    );
    assert!(no_active_checkpoints(&cp_path));
    let done = state
        .peek
        .snapshot()
        .status
        .last_job(OpKind::Clear)
        .expect("Clear completed")
        .clone();
    assert!(
        matches!(
            done.terminal,
            JobTerminalState::Failed { ref message }
                if message.contains("data-2") && message.contains("remaining targets completed")
        ),
        "expected partial-failure terminal summary, got {done:?}"
    );
    reactor.cancel_and_drain();
    drop(d2_memfd);
}

#[test]
fn boot_handles_absent_clearing_disk_missing_syncing_intent_clamps_parity_tail_and_discards_mismatched_checkpoints()
 {
    use ferraid_core::checkpoints::CLEAR_PHASE_PARITY_TAIL;

    // Part A (`boot.rs:994-998`): Absent `MemberState::Clearing` data disk boots as
    // `DataMemberInit::ClearingFailed` while keeping `MemberState::Clearing` and Healthy P = 1 state.
    {
        let fx = create_gpt_fixture_sized("abs_clear", "absclear", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let d2_path = fx._dir.path().join("d2_absent.img");
        let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2_path, 2, disk_len, None);
        fs::remove_file(&d2_path).unwrap();

        let mut opts = StartOptions::for_pool("absclear");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.allow_missing_disks = true;
        let boot = spawn_with_options(opts).unwrap();
        boot.waiter.wait().unwrap();
        let st = boot.handle.status().unwrap();
        assert_eq!(st.state, ArrayState::Healthy);
        let m2 = st
            .members
            .iter()
            .find(|m| m.guid == d2_pu.as_guid())
            .unwrap();
        assert_eq!(m2.state, MemberState::Clearing);
        assert_eq!(m2.health, DiskHealth::ClearingFailed);
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x3C, 4096), 4096);
        stop_clean(boot);
    }

    // Part B (`boot.rs:1037-1041`): Present `MemberState::Syncing` parity whose host intent
    // file is missing on read-only boot degrades to `ParityMemberInit::Failed` without
    // creating the missing file.
    {
        let fx = create_gpt_fixture_sized("sync_ro_noint", "sronoint", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let q0 = fx._dir.path().join("q0_sync.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);
        let q_intent = pool_intent_path(&fx.pools_dir, &fx.array_guid.to_hex(), &q_pu.to_hex());
        let _ = fs::remove_file(&q_intent);

        let mut opts = StartOptions::for_pool("sronoint");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.read_only = true;
        let boot = spawn_with_options(opts).unwrap();
        boot.waiter.wait().unwrap();
        let st = boot.handle.status().unwrap();
        let mq = st
            .members
            .iter()
            .find(|m| m.guid == q_pu.as_guid())
            .unwrap();
        assert_eq!(mq.state, MemberState::Syncing);
        assert_eq!(mq.health, DiskHealth::Failed);
        assert!(
            !q_intent.exists(),
            "read-only boot must not create missing intent file"
        );
        stop_clean(boot);
    }

    // Part C (`boot.rs:1714-1719`): Oversized clearing disk with `CLEAR_PHASE_PARITY_TAIL`
    // checkpoint clamps unaligned / out-of-bounds cursors into `[existing_cover..=eff_end]`
    // and resumes cleanly to promotion.
    {
        let (fx, _parity_pus, existing_cover) = create_oversized_clear_fixture(
            "tailclamp",
            4 << 20,
            8 << 20,
            64 << 10,
            &[ParityKind::P],
        );
        let d1_path = fx._dir.path().join("d1_big.img");
        let (d1_pu, d1_mu, _, d1_usable) =
            attach_clearing_data_to_fixture(&fx, &d1_path, 1, 8 << 20, None);
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
        let io_align = u64::from(DEFAULT_IO_ALIGN);
        let eff_end = ferraid_core::layout::align_up(d1_usable, io_align).max(existing_cover);

        let mut opts = StartOptions::for_pool("tailclamp");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();

        for (raw_cursor, expected_cursor) in [
            (0u64, existing_cover),
            (existing_cover + io_align + 512, existing_cover + io_align),
            (u64::MAX, eff_end),
        ] {
            write_checkpoints(
                &cp_path,
                &TaskCheckpoints::single(
                    PoolGuid::try_new(fx.array_guid).unwrap(),
                    TaskCheckpoint {
                        task_kind: TaskKind::ClearData,
                        clean_pause: true,
                        phase: CLEAR_PHASE_PARITY_TAIL,
                        old_part_uuid: d1_pu,
                        new_part_uuid: d1_pu,
                        new_meta_part_uuid: Some(d1_mu),
                        new_intent_part_uuid: None,
                        cursor_bytes: raw_cursor,
                        parity_epoch: 0,
                    },
                ),
            )
            .unwrap();
            let reactor = UringReactor::new(64).unwrap();
            let exe = Rc::new(smol::LocalExecutor::new());
            let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
            let mut doorbell_buf = Box::new(0u64);
            let (state, _) = build_inprocess_coord_state_full(
                &opts,
                &reactor,
                &exe,
                &channel,
                &mut doorbell_buf,
            );
            let plans = state.pending_clear_data.borrow();
            assert_eq!(plans.len(), 1);
            assert_eq!(
                plans[0].start_phase,
                ferraid_core::array::ClearPhase::ParityTail
            );
            assert_eq!(plans[0].start_cursor_bytes, expected_cursor);
            drop(plans);
            drop(state);
            reactor.cancel_and_drain();
        }
    }

    // Part D (`boot.rs:1337-1345`): `checkpoints.state` carrying a mismatched `array_guid`
    // is discarded on R/O boot (file preserved) and discarded + removed on R/W boot.
    {
        let fx = create_gpt_fixture_sized("cp_mismatch", "cpmis", 4 << 20, 64 << 10);
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
        let foreign_pool = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let bogus_pu =
            ferraid_core::meta::PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(
                foreign_pool,
                TaskCheckpoint {
                    task_kind: TaskKind::ClearData,
                    clean_pause: false,
                    phase: 0,
                    old_part_uuid: bogus_pu,
                    new_part_uuid: bogus_pu,
                    new_meta_part_uuid: None,
                    new_intent_part_uuid: None,
                    cursor_bytes: 0,
                    parity_epoch: 0,
                },
            ),
        )
        .unwrap();
        assert!(cp_path.exists());

        // R/O boot discards mismatched checkpoints without deleting the file.
        let mut opts_ro = StartOptions::for_pool("cpmis");
        opts_ro.host_config_dir = Some(fx.pools_dir.clone());
        opts_ro.scan = fx.scan();
        opts_ro.read_only = true;
        let boot_ro = spawn_with_options(opts_ro).unwrap();
        boot_ro.waiter.wait().unwrap();
        assert!(
            cp_path.exists(),
            "R/O boot must not remove mismatched checkpoints.state"
        );
        stop_clean(boot_ro);

        // R/W boot discards AND removes the mismatched checkpoints.state file.
        let mut opts_rw = StartOptions::for_pool("cpmis");
        opts_rw.host_config_dir = Some(fx.pools_dir.clone());
        opts_rw.scan = fx.scan();
        let boot_rw = spawn_with_options(opts_rw).unwrap();
        boot_rw.waiter.wait().unwrap();
        assert!(
            !cp_path.exists(),
            "R/W boot must remove checkpoints.state with mismatched array_guid"
        );
        stop_clean(boot_rw);
    }
}

#[test]
fn clear_job_promotion_fences_failed_syncing_parity_and_handles_setup_and_step_errors() {
    // Part A (`clear.rs:296-303`): Clearing disk promotion atomically fences a runtime-failed
    // `Syncing` parity (`*was_syncing == true`), bumps its `parity_epoch`, emits
    // `FailurePersisted`, and removes that syncing parity's checkpoint entry.
    {
        let fx = create_gpt_fixture_sized("clr_fence_sync", "cfsync", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());

        let q0 = fx._dir.path().join("q0_sync.img");
        let (q_pu, q_mu, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);
        let d2 = fx._dir.path().join("d2_clr.img");
        let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, None);

        // Seed a `SyncParity` checkpoint entry for Q so `promote_target` exercises
        // `if *was_syncing { remove_checkpoint_offload(..., q_pu) }`.
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(
                PoolGuid::try_new(fx.array_guid).unwrap(),
                TaskCheckpoint {
                    task_kind: TaskKind::SyncParity,
                    clean_pause: true,
                    phase: 0,
                    old_part_uuid: q_pu,
                    new_part_uuid: q_pu,
                    new_meta_part_uuid: Some(q_mu),
                    new_intent_part_uuid: None,
                    cursor_bytes: 256 << 10,
                    parity_epoch: 0,
                },
            ),
        )
        .unwrap();

        let mut opts = StartOptions::for_pool("cfsync");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // Fail syncing parity Q (parity-1) in core BEFORE ClearJob promotes d2.
        state.core.fail_disk(DiskRef::Parity(1));
        assert!(state.maybe_start_pending_clear_data());
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "clear promotes d2 and fences failed syncing parity Q",
            || (!state.jobs.clear.running()).then_some(()),
        );

        let (doc, _) = state.config.current();
        assert_eq!(doc.member(d2_pu).unwrap().state, MemberState::Ok);
        let q_m = doc.member(q_pu).unwrap();
        assert_eq!(q_m.state, MemberState::Failed);
        assert_eq!(q_m.parity_epoch(), 1);
        assert!(
            no_active_checkpoints(&cp_path),
            "fencing a failed Syncing parity during Clear promotion must remove its checkpoint"
        );
        reactor.cancel_and_drain();
    }

    // Part B (`clear.rs:217-221`): `resolve_extra_replica` error (`meta_part_uuid = Some`,
    // `meta_dev = None`) aborts promotion cleanly without panicking.
    {
        let fx = create_gpt_fixture_sized("clr_rep_err", "crerr", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let d2 = fx._dir.path().join("d2_clr.img");
        let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, None);

        let mut opts = StartOptions::for_pool("crerr");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // Drop `meta_dev` while keeping `meta_part_uuid = Some(...)` to exercise error arm.
        state.pending_clear_data.borrow_mut()[0].meta_dev = None;
        assert!(state.maybe_start_pending_clear_data());
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "clear replica setup error",
            || (!state.jobs.clear.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Clear)
            .expect("Clear completed")
            .clone();
        assert!(
            matches!(
                done.terminal,
                JobTerminalState::Failed { ref message }
                    if message.contains("missing Partition 2 device slice")
            ),
            "expected replica setup error, got {done:?}"
        );
        assert_eq!(
            state.config.current().0.member(d2_pu).unwrap().state,
            MemberState::Clearing
        );
        reactor.cancel_and_drain();
    }

    // Part C (`clear.rs:236-240`): Active parity with `parity_epoch == u64::MAX` triggers
    // `check_parity_epoch_overflow` and fails promotion cleanly without panicking.
    {
        let fx = create_gpt_fixture_sized("clr_ep_ovf", "ceovf", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let d2 = fx._dir.path().join("d2_clr.img");
        let (d2_pu, _, _, _) = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, None);

        let mut opts = StartOptions::for_pool("ceovf");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c
                .commit_config(|m| {
                    for mm in &mut m.members {
                        if let ferraid_core::meta::MemberRoleSpec::Parity {
                            ref mut parity_epoch,
                            ..
                        } = mm.role_spec
                        {
                            *parity_epoch = u64::MAX;
                        }
                    }
                })
                .await
                .unwrap();
        });
        assert!(state.maybe_start_pending_clear_data());
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "clear parity_epoch overflow abort",
            || (!state.jobs.clear.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Clear)
            .expect("Clear completed")
            .clone();
        assert!(
            matches!(
                done.terminal,
                JobTerminalState::Failed { ref message } if message.contains("parity_epoch overflow")
            ),
            "expected parity_epoch overflow failure, got {done:?}"
        );
        assert_eq!(
            state.config.current().0.member(d2_pu).unwrap().state,
            MemberState::Clearing
        );
        reactor.cancel_and_drain();
    }

    // Part D (`clear.rs:727-735`): `StepJobOutcome::Failed` when `clear_step` returns Err
    // (after `core.detach_clear()` mid-job) cleanly records `JobTerminalState::Failed`.
    {
        let fx = create_gpt_fixture_sized("clr_step_err", "cserr", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let d2 = fx._dir.path().join("d2_clr.img");
        let _ = attach_clearing_data_to_fixture(&fx, &d2, 2, disk_len, None);

        let gate = TestRebuildGate::new_with_steps(1);
        let mut opts = StartOptions::for_pool("cserr");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.test_rebuild_gate = Some(gate.clone());
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        assert!(state.maybe_start_pending_clear_data());
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "clear step 1 completes",
            || state.core.clear_report().filter(|r| r.progress.cursor > 0),
        );
        // Detach core clear state so step 2 returns Err(InvalidRequest) -> StepJobOutcome::Failed.
        assert!(state.core.detach_clear().is_some());
        state.jobs.clear.set_test_step_gate(None);
        gate.release();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "clear step failure handled",
            || (!state.jobs.clear.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Clear)
            .expect("Clear failed")
            .clone();
        assert!(matches!(done.terminal, JobTerminalState::Failed { .. }));
        reactor.cancel_and_drain();
    }
}

#[test]
fn sync_parity_job_promotion_and_failure_persist_error_paths() {
    use std::os::unix::io::AsRawFd;

    // Part A (`sync_parity.rs:215-218`): `resolve_extra_replica` error aborts promotion cleanly.
    {
        let fx = create_gpt_fixture_sized("sp_rep_err", "sprerr", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let q0 = fx._dir.path().join("q0_sync.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);

        let mut opts = StartOptions::for_pool("sprerr");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        state.pending_sync_parity.borrow_mut()[0].meta_dev = None;
        state.maybe_start_pending_sync_parity();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "sync_parity replica setup error",
            || (!state.jobs.sync_parity.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::SyncParity)
            .expect("SyncParity completed")
            .clone();
        assert!(
            matches!(
                done.terminal,
                JobTerminalState::Failed { ref message }
                    if message.contains("missing Partition 2 device slice")
            ),
            "expected replica setup error, got {done:?}"
        );
        assert_eq!(
            state.config.current().0.member(q_pu).unwrap().state,
            MemberState::Syncing
        );
        reactor.cancel_and_drain();
    }

    // Part B (`sync_parity.rs:239-244`): Sealed sole host config replica fails promotion commit.
    {
        let fx = create_gpt_fixture_sized("sp_com_err", "spcerr", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let q0 = fx._dir.path().join("q0_sync.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);

        let mut opts = StartOptions::for_pool("spcerr");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (boot_state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        let (state, host_memfd) = swap_config_to_sealable_memfd(
            boot_state,
            &fx.cfg_img,
            fx._dir.path(),
            "spcerr_host_cfg",
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
        );
        for plan in state.pending_sync_parity.borrow_mut().iter_mut() {
            plan.meta_dev = None;
            plan.meta_part_uuid = None;
        }
        unsafe {
            assert_eq!(
                libc::fcntl(
                    host_memfd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
                ),
                0
            );
        }
        state.maybe_start_pending_sync_parity();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "sync_parity promotion commit failure",
            || (!state.jobs.sync_parity.running()).then_some(()),
        );
        let done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::SyncParity)
            .expect("SyncParity completed")
            .clone();
        assert!(
            matches!(
                done.terminal,
                JobTerminalState::Failed { ref message } if message.contains("config commit failed")
            ),
            "expected config commit failure, got {done:?}"
        );
        assert_eq!(
            state.config.current().0.member(q_pu).unwrap().state,
            MemberState::Syncing
        );
        reactor.cancel_and_drain();
        drop(host_memfd);
    }

    // Part C (`sync_parity.rs:264-266`): `persist_failed_target` latches
    // `pending_failure_persist = true` when failing a syncing parity cannot be persisted
    // to a sealed sole config replica, while still removing its checkpoint cleanly.
    {
        let fx = create_gpt_fixture_sized("sp_fail_per", "spfper", 4 << 20, 64 << 10);
        let disk_len = fs::metadata(&fx.p0).unwrap().len();
        let cp_path = checkpoints_path(&fx.pools_dir, &fx.array_guid.to_hex());
        let q0 = fx._dir.path().join("q0_sync.img");
        let (q_pu, _, _) =
            attach_syncing_parity_to_fixture(&fx, &q0, ParityKind::Q, disk_len, None);

        let gate = TestRebuildGate::new_with_steps(1);
        let mut opts = StartOptions::for_pool("spfper");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        opts.test_rebuild_gate = Some(gate.clone());
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (boot_state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        let (state, host_memfd) = swap_config_to_sealable_memfd(
            boot_state,
            &fx.cfg_img,
            fx._dir.path(),
            "spfper_host_cfg",
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
        );
        unsafe {
            assert_eq!(
                libc::fcntl(
                    host_memfd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
                ),
                0
            );
        }

        state.maybe_start_pending_sync_parity();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "sync_parity step 1 completes",
            || {
                state
                    .jobs
                    .sync_parity
                    .op_progress(state.boot.region_size)
                    .filter(|p| p.snapshot.progress().cursor > 0)
            },
        );
        // Fail syncing parity Q in core; next step reconciles into `persist_failed_target`,
        // which fails commit against sealed memfd and latches `pending_failure_persist = true`.
        state.core.fail_disk(DiskRef::Parity(1));
        state.jobs.sync_parity.set_test_step_gate(None);
        gate.release();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "sync_parity persist_failed_target error",
            || (!state.jobs.sync_parity.running()).then_some(()),
        );
        assert!(
            state
                .transitions
                .needs_failure_reconcile(state.core.health_transition_gen()),
            "persist_failed_target Err must latch pending_failure_persist for housekeeping retry"
        );
        assert_eq!(
            state.config.current().0.member(q_pu).unwrap().state,
            MemberState::Syncing
        );
        assert!(no_active_checkpoints(&cp_path));
        reactor.cancel_and_drain();
        drop(host_memfd);
    }
}

#[test]
fn coordinator_guest_flush_error_reconcile_retry_ublk_hash_degraded_and_idle_clear_failure() {
    use crate::disk::pool_lock::{UblkDeviceEntry, UblkRecoveryTable, write_ublk_table};
    use std::os::unix::io::AsRawFd;

    // Part A (`guest_io.rs:60-61`, `admin_ops.rs:1367-1369`, `coordinator/mod.rs:375-392, 720-722`,
    // `replace.rs:1055-1066`):
    // 1. `VdevOp::Flush` returning Err (`-EIO`) when data + parity are failed.
    // 2. `reconcile_failed_members` retrying (`pending_failure_persist = true`) on sealed config.
    // 3. `sync_ublk_config_hash` `Ok(true)` and `Err` (`ConfigMirrorDegraded` event).
    // 4. `on_housekeeping_tick` `run_idle_clear` Err emitting `IdleClearFailed`.
    // 5. `ReplaceJob::run` `commit_config_adding_replica` Err on host-only sealed config.
    {
        let fx = create_gpt_fixture_sized("coord_misc", "cmisc", 4 << 20, 64 << 10);
        let mut opts = StartOptions::for_pool("cmisc");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // 1. `sync_ublk_config_hash`: valid table with stale hash updates (`Ok(true)`),
        //    corrupt table logs warn and emits `ConfigMirrorDegraded` (`Err`).
        let ublk_path = fx._dir.path().join("ublk.json");
        write_ublk_table(
            &ublk_path,
            &UblkRecoveryTable {
                schema_version: crate::disk::pool_lock::UBLK_TABLE_SCHEMA_VERSION,
                pool_guid: fx.array_guid.to_hex(),
                config_hash: "stale_hash".into(),
                recovery_reissue: false,
                devices: vec![UblkDeviceEntry {
                    label: "data-0".into(),
                    dev_id: 0,
                    size_bytes: state.boot.vdevs[0].size_bytes,
                }],
            },
        )
        .unwrap();
        *state.ublk_json_path.borrow_mut() = Some(ublk_path.clone());
        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c.commit_config(|_| {}).await.unwrap();
        });
        let updated_tbl = crate::disk::pool_lock::read_ublk_table(&ublk_path)
            .unwrap()
            .unwrap();
        assert_ne!(updated_tbl.config_hash, "stale_hash");

        fs::write(&ublk_path, b"not-json{").unwrap();
        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c.commit_config(|_| {}).await.unwrap();
        });
        assert!(
            state.peek.events(None, None).0.iter().any(|ev| matches!(
                ev.kind,
                EventKind::ConfigMirrorDegraded { ref detail }
                    if detail.contains("ublk.json config_hash")
            )),
            "corrupt ublk.json must emit ConfigMirrorDegraded"
        );
        *state.ublk_json_path.borrow_mut() = None;

        // 2. `on_housekeeping_tick` when `core.clear_idle` returns `Err` (`recover_step` active
        //    while `jobs.recovery` is idle): records failed `IdleClear` job AND emits `IdleClearFailed`.
        let core_rec = Rc::clone(&state.core);
        let rec_task = exe.spawn(async move {
            let _ = core_rec.recover_step(1).await;
        });
        while exe.try_tick() {}
        let tick_ms = state.boot.started_at.elapsed().as_millis() as u64 + 30_000;
        state.on_housekeeping_tick(tick_ms);
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "IdleClearFailed event emitted",
            || {
                state
                    .peek
                    .events(None, None)
                    .0
                    .into_iter()
                    .find(|ev| matches!(ev.kind, EventKind::IdleClearFailed { .. }))
            },
        );
        let idle_job = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::IdleClear)
            .expect("failed IdleClear recorded")
            .clone();
        assert!(matches!(idle_job.terminal, JobTerminalState::Failed { .. }));
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "recover_step completes",
            || rec_task.is_finished().then_some(()),
        );

        // 3. `VdevOp::Flush` error propagation (`guest_io.rs:60-61`): fail both `data-0`
        //    and `parity-0` on this P = 1 pool so `core.flush(0)` returns `Err(DevError::Dead)`.
        let (doc_p, _) = state.config.current();
        let d0_pu = doc_p.members_of(MemberRole::Data).next().unwrap().part_uuid;
        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c
                .commit_config(|m| {
                    for mm in &mut m.members {
                        if mm.part_uuid == d0_pu {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await
                .unwrap();
        });
        state.core.fail_disk(DiskRef::Data(0));
        state.core.fail_disk(DiskRef::Parity(0));
        let flush_rep = drive_inprocess_on_io(
            &state,
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            0,
            VdevOp::Flush,
        );
        assert_eq!(flush_rep.result, -libc::EIO);

        drop(state);
        reactor.cancel_and_drain();
    }

    // Part B (`coordinator/mod.rs:341-343`): `CoordCommitHooks::on_host_degraded` fires when
    // a host config replica fails fatally during commit while disk replicas survive.
    {
        let fx = create_gpt_fixture_sized("host_deg_hook", "hdhook", 4 << 20, 64 << 10);
        let mut opts = StartOptions::for_pool("hdhook");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (boot_state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

        // Build a 2-replica ConfigMirror carrying a surviving disk replica + a sealable
        // host memfd replica so sealing the host memfd exercises `on_host_degraded`.
        let host_memfd = create_sealable_memfd("hdhook_cfg");
        let cfg_bytes = fs::read(&fx.cfg_img).unwrap();
        {
            let mut f = File::from(host_memfd.try_clone().unwrap());
            std::io::Write::write_all(&mut f, &cfg_bytes).unwrap();
            f.sync_all().unwrap();
        }
        let cfg_link = fx._dir.path().join("hdhook_host_memfd.img");
        symlink(
            format!("/proc/self/fd/{}", host_memfd.as_raw_fd()),
            &cfg_link,
        )
        .unwrap();
        let disk_cfg_copy = fx._dir.path().join("hdhook_disk_cfg.img");
        fs::write(&disk_cfg_copy, &cfg_bytes).unwrap();
        let (init_doc, init_seqno) = boot_state.config.current();
        let d0_m = init_doc
            .members_of(MemberRole::Data)
            .next()
            .unwrap()
            .clone();
        let d0_pu = d0_m.part_uuid;
        let d0_mu = d0_m.meta_part_uuid.unwrap();
        let pool_guid = PoolGuid::try_from(boot_state.boot.array_guid).unwrap();
        let disk_uring = UringDev::open(&disk_cfg_copy, reactor.clone()).unwrap();
        let host_uring = UringDev::open(&cfg_link, reactor.clone()).unwrap();
        let (two_mirror, _) =
            drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
                ConfigMirror::assemble_tagged(
                    vec![
                        (
                            disk_uring,
                            ReplicaId::Disk(d0_mu),
                            crate::disk::assemble::MirrorReplicaTag::Disk(d0_pu),
                        ),
                        (
                            host_uring,
                            ReplicaId::Host(0),
                            crate::disk::assemble::MirrorReplicaTag::Host(cfg_link),
                        ),
                    ],
                    Some(&pool_guid),
                )
                .await
                .unwrap()
            });
        let bs = Rc::try_unwrap(boot_state).ok().expect("sole CoordState Rc");
        let state = Rc::new(CoordState {
            config: Rc::new(config::ConfigManager::new(
                two_mirror, None, init_doc, init_seqno,
            )),
            ..bs
        });
        assert_eq!(state.config.disk_replica_count(), 1);
        assert_eq!(state.config.host_replica_count(), 1);

        // Seal the host memfd; commit ejects Host(0), invokes `on_host_degraded`, and succeeds on disk replica.
        unsafe {
            assert_eq!(
                libc::fcntl(
                    host_memfd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
                ),
                0
            );
        }
        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c.commit_config(|_| {}).await.unwrap();
        });
        assert_eq!(state.config.host_replica_count(), 0);
        assert!(state.config.degraded_host().is_some());
        assert!(
            state
                .peek
                .events(None, None)
                .0
                .iter()
                .any(|ev| matches!(ev.kind, EventKind::ConfigMirrorDegraded { .. })),
            "ejected host replica must trigger on_host_degraded -> ConfigMirrorDegraded"
        );
        reactor.cancel_and_drain();
        drop(host_memfd);
    }

    // Part C (`admin_ops.rs:1367-1369` & `replace.rs:1055-1066`):
    // - `reconcile_failed_members` on sealed sole host replica latches `pending_failure_persist`.
    // - Host-only `ReplaceJob::run` hitting sealed sole host replica on completion records
    //   `JobTerminalState::Failed { message: "...config commit failed..." }`.
    {
        let fx = create_external_fixture("rec_rep_seal", "extpool");
        let mut opts = StartOptions::for_pool("extpool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = fx.scan();
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        let (boot_state, _) =
            build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);
        let (state, host_memfd) = swap_config_to_sealable_memfd(
            boot_state,
            &fx.cfg_img,
            fx._dir.path(),
            "recrep_host_cfg",
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
        );
        // First persist data-0 failure cleanly so ReplaceJob can run on data-0; then seal
        // host_memfd and fail data-1 (for `reconcile_failed_members` retry) AND run host-only
        // ReplaceJob on data-0 (which has no P2 extra_replica, hitting `replace.rs:1055-1066`)!
        let d0_pu = state
            .config
            .current()
            .0
            .members_of(MemberRole::Data)
            .next()
            .unwrap()
            .part_uuid;
        let state_c = Rc::clone(&state);
        drive_inprocess(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            state_c
                .commit_config(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == d0_pu) {
                        mm.state = MemberState::Failed;
                    }
                })
                .await
                .unwrap();
        });
        state.core.fail_disk(DiskRef::Data(0));

        // Seal sole host config replica.
        unsafe {
            assert_eq!(
                libc::fcntl(
                    host_memfd.as_raw_fd(),
                    libc::F_ADD_SEALS,
                    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK,
                ),
                0
            );
        }

        // Trigger `reconcile_failed_members` retry on a failed parity (keeps data-1 healthy for rebuild!).
        // First test `reconcile_failed_members` on parity-0? Wait — if parity-0 fails, data-0 can't rebuild!
        // So run data-0 ReplaceJob FIRST (while data-1 and parity-0 are healthy), THEN fail data-1
        // and run `reconcile_failed_members()`!
        let spare = fx._dir.path().join("d0_hostonly_spare.img");
        make_sparse(&spare, fx.disk_len);
        let backing = open_exclusive_backing::<ReadWrite>(&spare).unwrap();
        let target =
            crate::disk::preflight::VerifiedTarget::for_existing_member(spare.clone(), backing)
                .unwrap();
        let resolved = state.resolve("data-0").unwrap();
        assert!(state.claim_replace_slot(MemberRole::Data).is_ok());
        let job = replace::ReplaceJob::new(
            Rc::clone(&state),
            replace::ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare,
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
        state.spawn(async move {
            job.run(target, |res| {
                res.expect("host-only ReplaceJob must accept before commit");
            })
            .await;
        });
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "host-only ReplaceJob fails on sealed config commit",
            || (!state.jobs.rebuild.running()).then_some(()),
        );
        let rep_done = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Rebuild)
            .expect("ReplaceJob completed")
            .clone();
        assert!(
            matches!(
                rep_done.terminal,
                JobTerminalState::Failed { ref message }
                    if message.contains("config commit failed")
            ),
            "expected ReplaceJob config commit failure, got {rep_done:?}"
        );

        // Now fail data-1 in core and trigger `reconcile_failed_members()`: commit against
        // sealed host replica fails and leaves `pending_failure_persist = true`.
        state.core.fail_disk(DiskRef::Data(1));
        state.reconcile_failed_members();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "reconcile_failed_members commit finishes",
            || (!state.config.commit_in_flight()).then_some(()),
        );
        assert!(
            state
                .transitions
                .needs_failure_reconcile(state.core.health_transition_gen()),
            "failed reconcile_failed_members commit must latch pending_failure_persist"
        );
        reactor.cancel_and_drain();
        drop(host_memfd);
    }
}
