//! Root VM conformance tests for 4Kn / mixed 512B+4Kn / uneven ragged tails
//! and multi-parity `P+Q` (double-fault) + `P+Q+R` (triple-fault) recovery.

use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::rpc::PlanAction;
use ferraid_proto::status::JobTerminalState;
use ferraid_test::array_rig::{ArrayRig, create_sized_file};
use ferraid_test::harness::{
    DaemonChild, DaemonOpts, LoopDev, admin_plan_exec, blockdev_getsz, cli_with_var_dir,
    create_short_run_dir, ferraid_binary, os, read_dev, rpc_status, scrub_assert_zero,
    wait_rpc_op_done, write_marker,
};
use ferraid_test::workload::marker;

const MARK_LEN: usize = 4096;

#[test]
#[ignore]
fn geometry_4kn_mixed_uneven_and_multiparity_pqr() -> Result<()> {
    env_logger::try_init().ok();

    // ---- Part 1: 4Kn + mixed 512B/4Kn + uneven non-64KiB-aligned sizes -----
    {
        let scratch = tempfile::tempdir()?;
        let var_dir = scratch.path().join("var");
        let host_dir = var_dir.join("pools");
        let run_dir = create_short_run_dir()?;
        std::fs::create_dir_all(&host_dir)?;
        let binary = ferraid_binary()?;

        // +3 MiB overhead covers GPT + P2 metadata while leaving ragged +4 KiB tails.
        let d0_img = scratch.path().join("d0_4k.img");
        let d1_img = scratch.path().join("d1_512.img");
        let d2_img = scratch.path().join("d2_4k.img");
        let p0_img = scratch.path().join("p0_4k.img");
        let sp_img = scratch.path().join("sp_4k.img");
        create_sized_file(&d0_img, (70 << 20) + 4096)?;
        create_sized_file(&d1_img, (78 << 20) + 4096)?;
        create_sized_file(&d2_img, (86 << 20) + 4096)?;
        create_sized_file(&p0_img, (86 << 20) + 4096)?;
        create_sized_file(&sp_img, (70 << 20) + 4096)?;

        let l_d0 = LoopDev::attach_4k(&d0_img, false)?;
        let l_d1 = LoopDev::attach_raw(&d1_img)?;
        let l_d2 = LoopDev::attach_4k(&d2_img, false)?;
        let l_p0 = LoopDev::attach_4k(&p0_img, false)?;
        let l_sp = LoopDev::attach_4k(&sp_img, false)?;

        let devices = [
            l_d0.path().to_path_buf(),
            l_d1.path().to_path_buf(),
            l_d2.path().to_path_buf(),
            l_p0.path().to_path_buf(),
        ];
        cli_with_var_dir(
            &binary,
            &var_dir,
            &[
                os("pool"),
                os("create"),
                os("geompool"),
                os("--yes"),
                os("--data"),
                devices[0].as_os_str(),
                os("--data"),
                devices[1].as_os_str(),
                os("--data"),
                devices[2].as_os_str(),
                os("--parity"),
                devices[3].as_os_str(),
                os("--run-dir"),
                run_dir.path().as_os_str(),
            ],
        )?;

        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            ..DaemonOpts::new(&binary, "geompool", None, run_dir.path(), &host_dir, 3)
        })?;
        let sock = daemon.socket_path.clone().unwrap();
        let st = rpc_status(&sock)?;
        assert_eq!(st.status.members.len(), 4);

        let mut tails = Vec::new();
        for (i, vp) in daemon.vdev_paths.iter().enumerate() {
            let p = Path::new(vp);
            let bytes = blockdev_getsz(p)? * 512;
            let tail_off = bytes - MARK_LEN as u64;
            let m_head = marker(MARK_LEN, 0x10 + i as u8);
            let m_tail = marker(MARK_LEN, 0x50 + i as u8);
            write_marker(p, 0, &m_head)?;
            write_marker(p, tail_off, &m_tail)?;
            tails.push((tail_off, m_head, m_tail));
        }

        // Fail and rebuild 4Kn data-0 onto a fresh 4Kn spare.
        admin_plan_exec(
            &sock,
            PlanAction::DiskFail {
                disk: "data-0".into(),
            },
        )?;
        admin_plan_exec(
            &sock,
            PlanAction::DiskReplace {
                disk: "data-0".into(),
                new_dev: l_sp.path().display().to_string(),
            },
        )?;
        let rb = wait_rpc_op_done(&sock, OpKind::Rebuild, Duration::from_secs(120))?;
        assert_eq!(rb.terminal, JobTerminalState::Succeeded);

        for (i, (tail_off, m_head, m_tail)) in tails.iter().enumerate() {
            let p = Path::new(&daemon.vdev_paths[i]);
            assert_eq!(&read_dev(p, 0, MARK_LEN)?, m_head);
            assert_eq!(&read_dev(p, *tail_off, MARK_LEN)?, m_tail);
        }
        scrub_assert_zero(&sock, "4Kn mixed uneven rebuild")?;
        daemon.stop()?;
    }

    // ---- Part 2: P+Q (n_parity = 2) double-fault & 3rd-fault rejection -----
    {
        let rig = ArrayRig::create_mb(&[64, 64, 64], 2)?;
        let handle = rig.start()?;
        let markers: Vec<Vec<u8>> = (0..3).map(|i| marker(MARK_LEN, 0x21 + i as u8)).collect();
        for (i, m) in markers.iter().enumerate() {
            write_marker(Path::new(&handle.vdevs()[i].bdev_path), 0, m)?;
        }

        handle.fail("data-0")?;
        handle.fail("data-1")?;
        for (i, m) in markers.iter().enumerate() {
            assert_eq!(
                &read_dev(Path::new(&handle.vdevs()[i].bdev_path), 0, MARK_LEN)?,
                m
            );
        }

        // Recover both failed data disks while still within P=2 tolerance.
        let sp_d0 = rig.make_spare(0)?;
        let sp_d1 = rig.make_spare(1)?;
        for (label, spare) in [("data-0", &sp_d0), ("data-1", &sp_d1)] {
            handle.replace(label, spare)?;
            let sum = handle.wait_rebuild()?;
            assert!(sum.ok(), "P+Q rebuild {label} failed: {sum:?}");
        }
        for (i, m) in markers.iter().enumerate() {
            assert_eq!(
                &read_dev(Path::new(&handle.vdevs()[i].bdev_path), 0, MARK_LEN)?,
                m
            );
        }
        assert_eq!(handle.scrub()?.scrub_report().unwrap().repaired_parity, 0);

        // 3rd fault exceeds P=2 tolerance: degraded read MUST fail cleanly.
        handle.fail("data-0")?;
        handle.fail("data-1")?;
        handle.fail("parity-0")?;
        let st = handle.status()?;
        assert_eq!(
            st.members
                .iter()
                .filter(|m| m.health == DiskHealth::Failed)
                .count(),
            3
        );
        assert!(
            read_dev(Path::new(&handle.vdevs()[0].bdev_path), 0, MARK_LEN).is_err(),
            "3rd failure on P+Q array must reject degraded read"
        );
        handle.stop()?;
    }

    // ---- Part 3: P+Q+R (n_parity = 3) triple-fault survival ----------------
    {
        let rig = ArrayRig::create_mb(&[64, 64, 64], 3)?;
        let handle = rig.start()?;
        let markers: Vec<Vec<u8>> = (0..3).map(|i| marker(MARK_LEN, 0x81 + i as u8)).collect();
        for (i, m) in markers.iter().enumerate() {
            write_marker(Path::new(&handle.vdevs()[i].bdev_path), 0, m)?;
        }

        // Fail all 3 data disks simultaneously (3 == P).
        for label in ["data-0", "data-1", "data-2"] {
            handle.fail(label)?;
        }
        for (i, m) in markers.iter().enumerate() {
            assert_eq!(
                &read_dev(Path::new(&handle.vdevs()[i].bdev_path), 0, MARK_LEN)?,
                m,
                "P+Q+R degraded read failed for data-{i}"
            );
        }
        let sp0 = rig.make_spare(0)?;
        let sp1 = rig.make_spare(1)?;
        let sp2 = rig.make_spare(2)?;
        for (label, spare) in [("data-0", &sp0), ("data-1", &sp1), ("data-2", &sp2)] {
            handle.replace(label, spare)?;
            let sum = handle.wait_rebuild()?;
            assert!(sum.ok(), "P+Q+R rebuild {label} failed: {sum:?}");
        }
        for (i, m) in markers.iter().enumerate() {
            assert_eq!(
                &read_dev(Path::new(&handle.vdevs()[i].bdev_path), 0, MARK_LEN)?,
                m
            );
        }
        assert_eq!(handle.scrub()?.scrub_report().unwrap().repaired_parity, 0);
        let _ = DiskRef::Data(0);
        handle.stop()?;
    }

    Ok(())
}
