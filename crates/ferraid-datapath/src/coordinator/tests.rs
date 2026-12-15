use super::*;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{FileExt, symlink};
use std::os::unix::io::{FromRawFd, OwnedFd};
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;

use crate::test_support::{make_sparse, tempdir};

use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy, OpKind};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, MemberMeta, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_core::meta_region::probe_anchor;
use ferraid_proto::rpc::{ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode};
use ferraid_proto::status::{CompletedJob, FailureReason, MetadataStatus, PoolWarning};

use crate::disk::device::open_locked_rw;
use crate::disk::host_config::{PosixHostConfigStore, read_verified_config_file};
use crate::disk::member_format::{
    MemberFormatMode, external_intent_path, find_member_gpt_layout, format_member_disk,
    generate_guid, intent_params_with_epoch, open_parity_intent, parity_meta_geometry,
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

fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
    let mut buf = AlignedBuf::new(len);
    buf.as_mut_slice().fill(fill);
    send_io(handle, vdev, VdevOp::Write { off, data: buf }).result
}

fn read_vdev(handle: &CoordHandle, vdev: usize, off: u64, len: u32) -> (i32, Option<Vec<u8>>) {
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

fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
    send_io(handle, vdev, VdevOp::Flush).result
}

fn stop_clean(boot: CoordinatorBoot) {
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

fn stop_unclean(boot: CoordinatorBoot) {
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

fn wait_rebuild_done(handle: &CoordHandle) -> CompletedJob {
    for _ in 0..1500 {
        let st = handle.status().unwrap();
        if st.op(OpKind::Rebuild).is_none()
            && let Some(last) = st.last_job(OpKind::Rebuild)
        {
            return last.clone();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("rebuild did not finish in time");
}

struct GptFixture {
    _dir: TempDir,
    pools_dir: PathBuf,
    d0: PathBuf,
    d1: PathBuf,
    p0: PathBuf,
    array_guid: Guid,
    p1_start: u64,
    p1_len: u64,
    p2_start: u64,
    p2_len: u64,
    region_size: u64,
}

fn create_gpt_fixture_sized(_tag: &str, name: &str, disk_len: u64, region: u64) -> GptFixture {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let granule: u64 = 4096;

    for p in [&d0, &d1, &p0] {
        make_sparse(p, disk_len);
    }

    let array_guid = generate_guid().unwrap();
    let d0_guid = generate_guid().unwrap();
    let d1_guid = generate_guid().unwrap();
    let p0_guid = generate_guid().unwrap();

    let mut members = Vec::with_capacity(3);
    let mut mirror_disks = Vec::new();
    for (i, (path, mguid)) in [(&d0, d0_guid), (&d1, d1_guid)].iter().enumerate() {
        let lock = open_locked_rw(path).unwrap();
        let fmt = format_member_disk(
            path,
            &lock,
            MemberRole::Data,
            MemberFormatMode::Gpt {
                adopt: false,
                pool_name: name,
                array_guid,
                disk_guid: *mguid,
                intent: None,
            },
        )
        .unwrap()
        .into_gpt()
        .unwrap();
        drop(lock);
        mirror_disks.push((fmt.p2_window, fmt.p2_geom));
        members.push(MemberMeta {
            guid: *mguid,
            name: format!("d{i}"),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: fmt.p1_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(fmt.p2_geom),
            identity: Some(fmt.identity),
        });
    }

    let parity_cover = members[0].usable_bytes;
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region, parity_cover, 0);
    let p_lock = open_locked_rw(&p0).unwrap();
    let p_fmt = format_member_disk(
        &p0,
        &p_lock,
        MemberRole::Parity,
        MemberFormatMode::Gpt {
            adopt: false,
            pool_name: name,
            array_guid,
            disk_guid: p0_guid,
            intent: Some(&iparams),
        },
    )
    .unwrap()
    .into_gpt()
    .unwrap();
    drop(p_lock);
    assert_eq!(members[0].usable_bytes, p_fmt.p1_len);
    assert_eq!(members[1].usable_bytes, p_fmt.p1_len);
    let p1_start = p_fmt.p1_start;
    let p1_len = p_fmt.p1_len;
    let p2_start = p_fmt.p2_start;
    let p2_len = p_fmt.p2_len;
    mirror_disks.push((p_fmt.p2_window, p_fmt.p2_geom));
    members.push(MemberMeta {
        guid: p0_guid,
        name: "p0".into(),
        role: MemberRole::Parity,
        state: MemberState::Ok,
        usable_bytes: p1_len,
        io_offset: 0,
        slot: None,
        parity_epoch: 0,
        tail_geom: Some(p_fmt.p2_geom),
        identity: Some(p_fmt.identity),
    });

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size: granule,
        region_size: region,
        members,
        replacements: Vec::new(),
        lineage: Vec::new(),
    };
    meta.validate().unwrap();

    let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
    smol::block_on(ConfigMirror::format(mirror_disks, vec![store], meta)).unwrap();

    GptFixture {
        _dir: dir,
        pools_dir,
        d0,
        d1,
        p0,
        array_guid,
        p1_start,
        p1_len,
        p2_start,
        p2_len,
        region_size: region,
    }
}

fn create_gpt_fixture(tag: &str, name: &str) -> GptFixture {
    create_gpt_fixture_sized(tag, name, 20 << 20, 64 << 10)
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
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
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

    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        opts.clone(),
    )
    .unwrap();
    let outcome = boot.waiter.wait().unwrap();
    assert!(!outcome.was_clean);
    assert!(outcome.recovered_regions > 0);

    let st = boot.handle.status().unwrap();
    assert_eq!(st.metadata_mode, MetadataMode::Gpt);
    assert_eq!(
        st.metadata,
        MetadataStatus::Gpt {
            copies: 4,
            intent_dir: None
        }
    );
    assert_eq!(st.parity_scheme, ParityScheme::Native);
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

    let boot2 = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        opts.clone(),
    )
    .unwrap();
    let outcome2 = boot2.waiter.wait().unwrap();
    assert!(outcome2.was_clean);
    assert_eq!(outcome2.recovered_regions, 0);

    // Failing data member `d1` prunes its Partition 2 from ConfigManager fanout (4 -> 3 copies).
    boot2.handle.fail("d1".into()).unwrap();
    assert_eq!(
        boot2.handle.status().unwrap().metadata,
        MetadataStatus::Gpt {
            copies: 3,
            intent_dir: None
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
    let err = boot2.handle.replace("d1".into(), dirty_spare).unwrap_err();
    assert!(
        format!("{err:#}").contains("not blank"),
        "preflight must reject non-blank spare: {err:#}"
    );

    // Replacing `d1` formats symmetric P1+P2 with Data Anchor and rejoins ConfigMirror!
    let d1_spare = fx._dir.path().join("d1_spare.img");
    make_sparse(&d1_spare, file_len);
    boot2.handle.replace("d1".into(), d1_spare.clone()).unwrap();
    let d1_rep = wait_rebuild_done(&boot2.handle);
    assert_eq!(d1_rep.error, None, "d1 rebuild failed: {d1_rep:?}");
    assert_eq!(
        boot2.handle.status().unwrap().metadata,
        MetadataStatus::Gpt {
            copies: 4,
            intent_dir: None
        }
    );

    let spare_layout = find_member_gpt_layout(&d1_spare)
        .unwrap()
        .expect("GPT on data spare");
    assert_eq!(spare_layout.partition_count, 2);
    let spare_fdev = FileDev::open(&d1_spare, false).unwrap();
    let spare_p2_win =
        WindowedDev::new(spare_fdev, spare_layout.p2_start, spare_layout.p2_len).unwrap();
    let spare_anchor = smol::block_on(probe_anchor(&spare_p2_win))
        .unwrap()
        .expect("Data anchor on replaced data spare Partition 2");
    assert_eq!(spare_anchor.role, MemberRole::Data);

    boot2.handle.fail("p0".into()).unwrap();
    let p0_spare = fx._dir.path().join("p0_spare.img");
    make_sparse(&p0_spare, file_len);
    boot2.handle.replace("p0".into(), p0_spare.clone()).unwrap();
    let p0_rep = wait_rebuild_done(&boot2.handle);
    assert_eq!(p0_rep.error, None, "p0 rebuild failed: {p0_rep:?}");
    stop_clean(boot2);

    let boot3 = spawn_with_options(vec![fx.d0.clone(), d1_spare, p0_spare], opts).unwrap();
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

    let err = match spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        StartOptions {
            host_config_dir: Some(empty_host_dir.clone()),
            allow_foreign: false,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("foreign pool must be refused without allow_foreign"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(
        msg.contains("FOREIGN") && msg.contains("ferraidd import traveler"),
        "unexpected foreign refusal error: {msg}"
    );
    assert!(
        !empty_host_dir
            .join(fx.array_guid.to_hex())
            .join("config.json")
            .exists()
    );

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        StartOptions {
            host_config_dir: Some(empty_host_dir),
            allow_foreign: true,
            ..Default::default()
        },
    )
    .unwrap();
    boot.waiter.wait().unwrap();
    stop_clean(boot);
}

#[test]
fn p1_degraded_rw_parity_epoch_fence_vs_read_only() {
    let fx = create_gpt_fixture("gpt_fence", "fencepool");
    let base_opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        pool_hint: Some("fencepool".into()),
        ..Default::default()
    };

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        base_opts.clone(),
    )
    .unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x11, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    stop_clean(boot);

    let ro_boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone()],
        StartOptions {
            allow_degraded: true,
            read_only: true,
            ..base_opts.clone()
        },
    )
    .unwrap();
    assert!(ro_boot.read_only);
    let ro_outcome = ro_boot.waiter.wait().unwrap();
    assert_eq!(ro_outcome.recovered_regions, 0);

    let ro_st = ro_boot.handle.status().unwrap();
    assert!(ro_st.read_only);
    assert_eq!(ro_st.config_seqno, 1, "read-only must NOT commit config");
    let p0_st = ro_st.members.iter().find(|m| m.name == "p0").unwrap();
    assert_eq!(p0_st.state, MemberState::Ok);
    assert_eq!(p0_st.health, DiskHealth::Absent);
    assert_eq!(p0_st.failure_reason, Some(FailureReason::AbsentOnBoot));

    let (r, bytes) = read_vdev(&ro_boot.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(bytes.unwrap(), vec![0x11; 8192]);
    assert_eq!(write_vdev(&ro_boot.handle, 0, 0, 0x99, 8192), -libc::EROFS);
    assert!(ro_boot.handle.fail("d0".into()).is_err());
    assert!(ro_boot.handle.scrub().is_err());
    assert!(ro_boot.handle.reattach("p0".into()).is_err());
    assert!(ro_boot.handle.replace("p0".into(), fx.p0.clone()).is_err());
    stop_clean(ro_boot);

    let host_cfg = read_verified_config_file(
        &fx.pools_dir
            .join(fx.array_guid.to_hex())
            .join("config.json"),
    )
    .unwrap();
    assert_eq!(host_cfg.seqno, 1);
    let host_p0 = host_cfg
        .meta
        .members
        .iter()
        .find(|m| m.name == "p0")
        .unwrap();
    assert_eq!(host_p0.state, MemberState::Ok);
    assert_eq!(host_p0.parity_epoch, 0);

    let rejoin_boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        base_opts.clone(),
    )
    .unwrap();
    let rejoin_out = rejoin_boot.waiter.wait().unwrap();
    assert!(
        rejoin_out.was_clean,
        "replug after --read-only must stay clean"
    );
    assert_eq!(rejoin_out.recovered_regions, 0);
    stop_clean(rejoin_boot);

    let rw_deg = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone()],
        StartOptions {
            allow_degraded: true,
            read_only: false,
            ..base_opts.clone()
        },
    )
    .unwrap();
    rw_deg.waiter.wait().unwrap();

    let fenced_cfg = read_verified_config_file(
        &fx.pools_dir
            .join(fx.array_guid.to_hex())
            .join("config.json"),
    )
    .unwrap();
    assert_eq!(fenced_cfg.seqno, 2);
    let fenced_p0 = fenced_cfg
        .meta
        .members
        .iter()
        .find(|m| m.name == "p0")
        .unwrap();
    assert_eq!(fenced_p0.state, MemberState::Failed);
    assert_eq!(fenced_p0.parity_epoch, 1);

    assert_eq!(write_vdev(&rw_deg.handle, 0, 0, 0x22, 8192), 8192);
    assert_eq!(flush_vdev(&rw_deg.handle, 0), 0);
    stop_clean(rw_deg);

    {
        let p0_fdev = FileDev::open(&fx.p0, false).unwrap();
        let p2_geom = parity_meta_geometry(fx.p2_len, fx.p1_len, fx.region_size).unwrap();
        let intent_win =
            WindowedDev::new(p0_fdev, fx.p2_start, p2_geom.intent_window_len()).unwrap();
        let exp1 = intent_params_with_epoch(fx.array_guid.uuid16(), fx.region_size, fx.p1_len, 1);
        let opened = smol::block_on(open_parity_intent(
            intent_win,
            fx.array_guid.uuid16(),
            Some(&exp1),
        ))
        .unwrap();
        assert!(
            opened.is_none(),
            "stale epoch 0 intent log must be fenced when expecting epoch 1"
        );
    }

    let stale_return = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        base_opts.clone(),
    )
    .unwrap();
    stale_return.waiter.wait().unwrap();
    let st_ret = stale_return.handle.status().unwrap();
    assert_eq!(st_ret.config_seqno, 2);
    let p0_ret = st_ret.members.iter().find(|m| m.name == "p0").unwrap();
    assert_eq!(p0_ret.state, MemberState::Failed);
    assert_eq!(p0_ret.health, DiskHealth::Failed);

    stale_return.handle.reattach("p0".into()).unwrap();
    let reattach_rep = wait_rebuild_done(&stale_return.handle);
    assert_eq!(
        reattach_rep.error, None,
        "reattach p0 failed: {reattach_rep:?}"
    );
    stop_clean(stale_return);

    let verify_boot =
        spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], base_opts).unwrap();
    let verify_out = verify_boot.waiter.wait().unwrap();
    assert!(verify_out.was_clean);
    assert_eq!(verify_out.recovered_regions, 0);
    verify_boot.handle.fail("d0".into()).unwrap();
    let (rr, rbytes) = read_vdev(&verify_boot.handle, 0, 0, 8192);
    assert_eq!(rr, 8192);
    assert_eq!(rbytes.unwrap(), vec![0x22; 8192]);
    stop_clean(verify_boot);
}

struct ExternalFixture {
    _dir: TempDir,
    pools_dir: PathBuf,
    d0: PathBuf,
    d1: PathBuf,
    p0: PathBuf,
    array_guid: Guid,
    disk_len: u64,
}

fn create_external_fixture(_tag: &str, name: &str) -> ExternalFixture {
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let disk_len: u64 = 2 << 20;
    for p in [&d0, &d1, &p0] {
        make_sparse(p, disk_len);
    }
    let d0_mbr = crate::disk::gpt::write_test_mbr_p1(&d0, 0xA100_0001).unwrap();
    let d1_mbr = crate::disk::gpt::write_test_mbr_p1(&d1, 0xA100_0002).unwrap();
    let p0_mbr = crate::disk::gpt::write_test_mbr_p1(&p0, 0xA100_0003).unwrap();
    let usable_len = d0_mbr.partition(1).unwrap().len_bytes(512);
    let d0 = fs::canonicalize(&d0).unwrap();
    let d1 = fs::canonicalize(&d1).unwrap();
    let p0 = fs::canonicalize(&p0).unwrap();

    let array_guid = generate_guid().unwrap();
    let make_member =
        |mname: &str, role: MemberRole, mbr: &crate::disk::gpt::MbrTable| MemberMeta {
            guid: generate_guid().unwrap(),
            name: mname.into(),
            role,
            state: MemberState::Ok,
            usable_bytes: usable_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity {
                part_uuid: Some(mbr.part_uuid_str(1)),
                disk_guid: Some(mbr.disk_guid_str()),
            }),
        };

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::External,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size: 4096,
        region_size: 64 << 10,
        members: vec![
            make_member("d0", MemberRole::Data, &d0_mbr),
            make_member("d1", MemberRole::Data, &d1_mbr),
            make_member("p0", MemberRole::Parity, &p0_mbr),
        ],
        replacements: Vec::new(),
        lineage: Vec::new(),
    };
    meta.validate().unwrap();

    let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
    smol::block_on(ConfigMirror::format(
        Vec::<(FileDev, ferraid_core::meta_region::MetaGeometry)>::new(),
        vec![store],
        meta,
    ))
    .unwrap();

    ExternalFixture {
        _dir: dir,
        pools_dir,
        d0,
        d1,
        p0,
        array_guid,
        disk_len,
    }
}

fn create_sealable_memfd(name: &str) -> OwnedFd {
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

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("extpool".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let out = boot.waiter.wait().unwrap();
    assert!(!out.was_clean);
    assert!(out.recovered_regions > 0);
    assert!(external_intent_path(&meta_dir, 0).is_file());

    let st = boot.handle.status().unwrap();
    assert_eq!(st.metadata_mode, MetadataMode::External);
    assert!(
        st.warnings
            .contains(&PoolWarning::SingleConfigCopy { parity_count: 1 })
    );
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0xCC, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    stop_clean(boot);

    for p in [&fx.d0, &fx.d1, &fx.p0] {
        let fdev = FileDev::open(p, false).unwrap();
        assert!(smol::block_on(probe_anchor(&fdev)).unwrap().is_none());
    }

    let mirror_dir = fx._dir.path().join("secondary_mirror");
    fs::create_dir_all(&mirror_dir).unwrap();
    let boot2 = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("extpool".into()),
            extra_config_mirrors: vec![mirror_dir.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    let out2 = boot2.waiter.wait().unwrap();
    assert!(out2.was_clean);
    assert_eq!(out2.recovered_regions, 0);
    assert!(boot2.handle.status().unwrap().warnings.is_empty());

    boot2.handle.fail("p0".into()).unwrap();
    let p0_new = fx._dir.path().join("p0_new.img");
    make_sparse(&p0_new, fx.disk_len);
    crate::disk::gpt::write_test_mbr_p1(&p0_new, 0xA100_0004).unwrap();
    boot2.handle.replace("p0".into(), p0_new.clone()).unwrap();
    let rep = wait_rebuild_done(&boot2.handle);
    assert_eq!(rep.error, None, "External p0 replace failed: {rep:?}");
    stop_clean(boot2);
    let p0_new_fdev = FileDev::open(&p0_new, false).unwrap();
    assert!(
        smol::block_on(probe_anchor(&p0_new_fdev))
            .unwrap()
            .is_none()
    );

    for policy in [
        ExternalIntentErrorPolicy::DegradeIntent,
        ExternalIntentErrorPolicy::FailClosed,
    ] {
        let memfd = create_sealable_memfd("external_intent");
        let intent_dir = fx._dir.path().join(format!("intent_memfd_{policy:?}"));
        fs::create_dir_all(&intent_dir).unwrap();
        let intent_link = external_intent_path(&intent_dir, 0);
        use std::os::unix::io::AsRawFd;
        symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &intent_link).unwrap();

        let b = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
            StartOptions {
                host_config_dir: Some(fx.pools_dir.clone()),
                pool_hint: Some("extpool".into()),
                intent_log_dir: Some(intent_dir.clone()),
                external_intent_policy: policy,
                extra_config_mirrors: vec![mirror_dir.clone()],
                ..Default::default()
            },
        )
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
        assert!(st_deg.intent_degraded);
        assert_eq!(st_deg.intent_degraded_members, vec!["p0".to_string()]);
        let p0_h = st_deg
            .members
            .iter()
            .find(|m| m.name == "p0")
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
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        opts.clone(),
    )
    .unwrap();
    boot.waiter.wait().unwrap();

    // Both PoolRename and DiskRename are strictly offline-only on admin.sock.
    for offline_action in [
        PlanAction::PoolRename {
            pool: "origpool".into(),
            new_name: "newpool".into(),
        },
        PlanAction::DiskRename {
            disk: "d0".into(),
            new_name: "alpha".into(),
        },
    ] {
        let prev_err = boot
            .handle
            .preview_plan_rpc(offline_action.clone())
            .unwrap();
        assert!(matches!(
            prev_err,
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            })
        ));
        let exec_err = boot
            .handle
            .execute_rpc(
                offline_action,
                "0".repeat(64),
                boot.seqno,
                ConfirmFlags::default(),
            )
            .unwrap();
        assert!(matches!(
            exec_err,
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            })
        ));
    }

    // Preview two online actions at the same config_seqno; executing the
    // first must invalidate the second with ConflictReason::StalePlan.
    let fail_d0 = PlanAction::DiskFail { disk: "d0".into() };
    let fail_d1 = PlanAction::DiskFail { disk: "d1".into() };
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
    let d0_st = st.members.iter().find(|m| m.name == "d0").unwrap();
    assert_eq!(d0_st.failure_reason, Some(FailureReason::AdminFail));

    // Fresh preview -> execute DiskReattach succeeds cleanly and starts rebuild.
    let reattach_d0 = PlanAction::DiskReattach { disk: "d0".into() };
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
    assert_eq!(
        ex3,
        ExecuteOutcome::Accepted {
            job: Some(OpKind::Rebuild)
        }
    );
    let reb = wait_rebuild_done(&boot.handle);
    assert!(
        reb.error.is_none(),
        "unexpected rebuild error: {:?}",
        reb.error
    );
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);
    stop_clean(boot);
}

#[test]
fn checkpointed_rebuild_persists_cursor_and_resumes_on_reboot() {
    let fx = create_gpt_fixture("w2_ckpt", "ckptpool");
    let file_len = fs::metadata(&fx.p0).unwrap().len();
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        rebuild_checkpoint_bytes: Some(256 << 10),
        ..Default::default()
    };

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        opts.clone(),
    )
    .unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x3C, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 0, 0xC3, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    boot.handle.fail("p0".into()).unwrap();
    let seq_before = boot.handle.status().unwrap().config_seqno;
    let p0_spare = fx._dir.path().join("p0_spare.img");
    make_sparse(&p0_spare, file_len);
    boot.handle.replace("p0".into(), p0_spare.clone()).unwrap();
    let rep = wait_rebuild_done(&boot.handle);
    assert_eq!(rep.error, None);
    let seq_after = boot.handle.status().unwrap().config_seqno;
    assert!(
        seq_after >= seq_before + 4,
        "expected durable cursor_granule checkpoints (before={seq_before}, after={seq_after})"
    );
    stop_clean(boot);

    let boot2 = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), p0_spare.clone()],
        opts.clone(),
    )
    .unwrap();
    boot2.waiter.wait().unwrap();
    boot2.handle.fail("p0".into()).unwrap();
    let p0_spare2 = fx._dir.path().join("p0_spare2.img");
    make_sparse(&p0_spare2, file_len);

    boot2
        .handle
        .replace("p0".into(), p0_spare2.clone())
        .unwrap();
    let _ = boot2.handle.job_control(OpKind::Rebuild, JobAction::Pause);
    stop_unclean(boot2);

    let cfg_mid = read_verified_config_file(
        &fx.pools_dir
            .join(fx.array_guid.to_hex())
            .join("config.json"),
    )
    .unwrap();
    if !cfg_mid.meta.replacements.is_empty() {
        let boot3 = spawn_with_options(
            vec![
                fx.d0.clone(),
                fx.d1.clone(),
                p0_spare.clone(),
                p0_spare2.clone(),
            ],
            opts,
        )
        .unwrap();
        boot3.waiter.wait().unwrap();
        let resumed_rep = wait_rebuild_done(&boot3.handle);
        assert_eq!(resumed_rep.error, None, "resumed rebuild failed");
        boot3.handle.fail("d0".into()).unwrap();
        let (r, bytes) = read_vdev(&boot3.handle, 0, 0, 8192);
        assert_eq!(r, 8192);
        assert_eq!(bytes.unwrap(), vec![0x3C; 8192]);
        stop_clean(boot3);
    }
}

#[test]
fn job_control_errors_and_deterministic_resume_from_cursor_and_cancel_rollback() {
    let fx = create_gpt_fixture("w2_jobctl", "jctlpool");
    let file_len = fs::metadata(&fx.p0).unwrap().len();
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        rebuild_checkpoint_bytes: Some(4096),
        ..Default::default()
    };

    let boot = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        opts.clone(),
    )
    .unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x7E, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 0, 32 * 4096, 0xE7, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);

    assert!(matches!(
        boot.handle
            .job_control_rpc(OpKind::Recovery, JobAction::Cancel)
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

    boot.handle.fail("p0".into()).unwrap();
    let spare = fx._dir.path().join("p0_cancel_spare.img");
    make_sparse(&spare, file_len);
    boot.handle.replace("p0".into(), spare.clone()).unwrap();

    let paused = boot
        .handle
        .job_control_rpc(OpKind::Rebuild, JobAction::Pause)
        .unwrap()
        .is_ok();
    if paused {
        let st_p = boot.handle.status().unwrap();
        if let Some(op) = st_p.op(OpKind::Rebuild) {
            assert!(
                op.paused,
                "paused job must surface paused=true in OpProgress"
            );
        }
        let _ = boot.handle.job_control(OpKind::Rebuild, JobAction::Resume);
        let _ = boot.handle.job_control(OpKind::Rebuild, JobAction::Cancel);
        let rep = wait_rebuild_done(&boot.handle);
        assert!(
            rep.error
                .as_deref()
                .is_some_and(|e| e.contains("cancelled")),
            "expected cancelled rebuild summary, got {rep:?}"
        );
        let cfg_after = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert!(
            cfg_after.meta.replacements.is_empty(),
            "Cancel must roll back ReplacementMeta: {:?}",
            cfg_after.meta.replacements
        );
        let p0_st = boot
            .handle
            .status()
            .unwrap()
            .members
            .into_iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(p0_st.health, DiskHealth::Failed);
    }
    stop_clean(boot);

    let resume_spare = fx._dir.path().join("p0_resume_spare.img");
    make_sparse(&resume_spare, file_len);
    let spare_guid = generate_guid().unwrap();
    let iparams = intent_params_with_epoch(fx.array_guid.uuid16(), fx.region_size, fx.p1_len, 0);
    {
        let lock = open_locked_rw(&resume_spare).unwrap();
        let fmt = format_member_disk(
            &resume_spare,
            &lock,
            MemberRole::Parity,
            MemberFormatMode::Gpt {
                adopt: false,
                pool_name: "jctlpool",
                array_guid: fx.array_guid,
                disk_guid: spare_guid,
                intent: Some(&iparams),
            },
        )
        .unwrap()
        .into_gpt()
        .unwrap();
        let sp1_start = fmt.p1_start;
        drop(fmt);
        let sf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&resume_spare)
            .unwrap();
        let pre_ckpt = read_file_range(&fx.p0, fx.p1_start, 16 * 4096);
        sf.write_all_at(&pre_ckpt, sp1_start).unwrap();
        sf.sync_all().unwrap();
        drop(lock);
    }
    {
        let store = PosixHostConfigStore::in_base_dir(&fx.pools_dir, fx.array_guid);
        let (mirror, _) = smol::block_on(ConfigMirror::assemble(
            Vec::<(FileDev, ferraid_core::meta_region::MetaGeometry)>::new(),
            vec![store],
            Some(&fx.array_guid),
        ))
        .unwrap();
        smol::block_on(mirror.update(|m| {
            let p0_guid = m.members.iter().find(|mm| mm.name == "p0").unwrap().guid;
            m.replacements.clear();
            m.replacements.push(ferraid_core::meta::ReplacementMeta {
                old: p0_guid,
                new: spare_guid,
                role: MemberRole::Parity,
                cursor_granule: 16,
            });
        }))
        .unwrap();
    }

    let boot_res = spawn_with_options(
        vec![
            fx.d0.clone(),
            fx.d1.clone(),
            fx.p0.clone(),
            resume_spare.clone(),
        ],
        opts,
    )
    .unwrap();
    boot_res.waiter.wait().unwrap();
    let rep = wait_rebuild_done(&boot_res.handle);
    assert_eq!(rep.error, None, "boot-resumed rebuild failed: {rep:?}");
    assert!(
        boot_res.handle.status().unwrap().state == ArrayState::Healthy,
        "pool must be healthy after resumed rebuild"
    );
    let cfg_done = read_verified_config_file(
        &fx.pools_dir
            .join(fx.array_guid.to_hex())
            .join("config.json"),
    )
    .unwrap();
    assert!(cfg_done.meta.replacements.is_empty());

    boot_res.handle.fail("d0".into()).unwrap();
    let (r0, b0) = read_vdev(&boot_res.handle, 0, 0, 8192);
    assert_eq!(r0, 8192);
    assert_eq!(b0.unwrap(), vec![0x7E; 8192]);
    let (r1, b1) = read_vdev(&boot_res.handle, 0, 32 * 4096, 8192);
    assert_eq!(r1, 8192);
    assert_eq!(b1.unwrap(), vec![0xE7; 8192]);
    stop_clean(boot_res);
}

#[test]
fn guest_read_absorbed_disk_failure_publishes_health_immediately_without_tick() {
    let fx = create_gpt_fixture("absorbed_fail_snap", "afsnap");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    boot.waiter.wait().unwrap();

    // Write a known pattern to vdev 1 (`d1`) and flush it cleanly so parity holds it.
    let off = 8 * 4096;
    assert_eq!(write_vdev(&boot.handle, 1, off, 0xA7, 4096), 4096);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    // Truncate `d1` behind the coordinator's open fd so the next read triggers a
    // short-read EIO on `Data(1)` while parity reconstruction still succeeds
    // (`result == 4096 > 0`).
    OpenOptions::new()
        .write(true)
        .open(&fx.d1)
        .unwrap()
        .set_len(0)
        .unwrap();

    let (rc, got) = read_vdev(&boot.handle, 1, off, 4096);
    assert_eq!(rc, 4096, "parity must reconstruct read cleanly");
    assert_eq!(got.as_deref(), Some(&[0xA7; 4096][..]));

    // Immediately querying status (with NO sleep or HousekeepingTick wait) must
    // already report `Data(1)` as Failed and the array as Degraded.
    let st = boot.handle.status().unwrap();
    let d1_health = st
        .members
        .iter()
        .find(|m| m.dref == DiskRef::Data(1))
        .map(|m| m.health);
    assert_eq!(d1_health, Some(DiskHealth::Failed));
    assert_eq!(st.state, ArrayState::Degraded);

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
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    boot.waiter.wait().unwrap();

    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x4B, 8192), 8192);
    assert_eq!(write_vdev(&boot.handle, 1, 0, 0xB4, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    assert_eq!(flush_vdev(&boot.handle, 1), 0);

    assert_flock_held(&fx.d0, "healthy d0");
    assert_flock_held(&fx.p0, "healthy p0");

    // 1. Fail data disk `d0`: its fd/flock releases immediately, external lock
    //    contention fails reattach at open time, and immediate reattach holds
    //    exclusive flock from open time.
    boot.handle.fail("d0".into()).unwrap();
    assert_flock_released(&fx.d0, "failed d0");

    let ext_lock = FileDev::open_locked(&fx.d0).unwrap();
    let busy_err = boot.handle.reattach("d0".into()).unwrap_err();
    assert!(
        format!("{busy_err:#}").contains("locked by another running ferraid process"),
        "expected flock contention error at open time, got: {busy_err:#}"
    );
    drop(ext_lock);

    boot.handle.reattach("d0".into()).unwrap();
    assert_flock_held(&fx.d0, "reattaching d0 from open");
    let rep_d0 = wait_rebuild_done(&boot.handle);
    assert_eq!(rep_d0.error, None, "d0 reattach failed: {rep_d0:?}");
    assert_flock_held(&fx.d0, "reattached healthy d0");
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);

    // 2. Same lifecycle for parity disk `p0`.
    boot.handle.fail("p0".into()).unwrap();
    assert_flock_released(&fx.p0, "failed p0");

    let ext_lock = FileDev::open_locked(&fx.p0).unwrap();
    let busy_err = boot.handle.reattach("p0".into()).unwrap_err();
    assert!(
        format!("{busy_err:#}").contains("locked by another running ferraid process"),
        "expected flock contention error on parity at open time, got: {busy_err:#}"
    );
    drop(ext_lock);

    boot.handle.reattach("p0".into()).unwrap();
    assert_flock_held(&fx.p0, "reattaching p0 from open");
    let rep_p0 = wait_rebuild_done(&boot.handle);
    assert_eq!(rep_p0.error, None, "p0 reattach failed: {rep_p0:?}");
    assert_flock_held(&fx.p0, "reattached healthy p0");
    assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);

    // Verify rebuilt parity reconstructs d0 accurately.
    boot.handle.fail("d0".into()).unwrap();
    let (rc, got) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(rc, 8192);
    assert_eq!(got.as_deref(), Some(&[0x4B; 8192][..]));

    // 3. Stop with d0 Failed in config, then boot degraded with d0 present:
    //    `fail_disk_for_recovery` retains d0 during boot recovery, then
    //    `release_failed_devices` drops its fd/flock upon recovery completion
    //    so immediate `reattach("d0")` succeeds with flock held from open.
    stop_clean(boot);
    let boot2 = spawn_with_options(
        vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
        StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            allow_degraded: true,
            ..Default::default()
        },
    )
    .unwrap();
    boot2.waiter.wait().unwrap();
    assert_flock_released(&fx.d0, "after boot recovery of present-Failed d0");
    boot2.handle.reattach("d0".into()).unwrap();
    assert_flock_held(&fx.d0, "reattaching boot-failed d0 from open");
    let rep_boot_d0 = wait_rebuild_done(&boot2.handle);
    assert_eq!(
        rep_boot_d0.error, None,
        "boot-failed d0 reattach failed: {rep_boot_d0:?}"
    );
    assert_eq!(boot2.handle.status().unwrap().state, ArrayState::Healthy);

    stop_clean(boot2);
}

#[test]
fn reattach_healthy_disk_fails_fast_with_not_failed() {
    let fx = create_gpt_fixture("w36_healthy_reattach", "healthypool");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    boot.waiter.wait().unwrap();

    for disk in ["d0", "p0"] {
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
        MetadataStatus::Gpt {
            copies: 4,
            intent_dir: None
        }
    );

    stop_clean(boot);
}

#[test]
fn cancel_rebuild_then_immediate_reattach_holds_flock_from_open() {
    let fx = create_gpt_fixture_sized("w36_cancel_reattach", "cancelpool", 128 << 20, 1 << 20);
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    boot.waiter.wait().unwrap();

    for (name, path) in [("d0", &fx.d0), ("p0", &fx.p0)] {
        boot.handle.fail(name.into()).unwrap();
        assert_flock_released(path, &format!("failed {name}"));

        boot.handle.reattach(name.into()).unwrap();
        assert_flock_held(path, &format!("initial reattach {name}"));

        boot.handle
            .job_control(OpKind::Rebuild, JobAction::Cancel)
            .unwrap();
        let cancelled = wait_rebuild_done(&boot.handle);
        assert!(
            cancelled
                .error
                .as_deref()
                .is_some_and(|e| e.contains("cancelled")),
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

        boot.handle.reattach(name.into()).unwrap();
        assert_flock_held(path, &format!("reattached {name} after cancel"));
        let done = wait_rebuild_done(&boot.handle);
        assert_eq!(
            done.error, None,
            "reattach {name} after cancel failed: {done:?}"
        );
        assert_flock_held(path, &format!("healthy {name} after rebuild"));
        assert_eq!(boot.handle.status().unwrap().state, ArrayState::Healthy);
    }

    stop_clean(boot);
}
