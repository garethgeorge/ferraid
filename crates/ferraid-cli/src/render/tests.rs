use std::path::Path;

use super::*;
use crate::test_support::{sample_array_status, sample_mounted_vdev, status_info_from_array};
use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::array::{OpKind, OpUnit, Progress};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, MemberMeta, MemberRole};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberState};
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, EventKind, FailureReason, PlanImpact, Severity, StatusInfo,
};
use ferraid_proto::rpc::{ArrayLiveTotals, ConfirmFlags, VdevMount};
use ferraid_proto::status::{
    ArrayState, ArrayStatus, CompletedJob, JobOutcome, JobTerminalState, OpProgress,
};
use std::collections::BTreeMap;

#[test]
fn units_render() {
    assert_eq!(human_bytes(512), "512 B");
    assert_eq!(human_bytes(1536), "1.5 KiB");
    assert_eq!(human_count(999), "999");
    assert_eq!(human_count(1_200), "1.2K");
    assert_eq!(human_count(56_000_000), "56.0M");
    assert_eq!(human_duration_ms(4_200), "4.2s");
    assert_eq!(human_duration_ms(3_660_000), "1h01m");
}

#[test]
fn bar_is_fixed_width() {
    assert_eq!(bar(0).len(), 24);
    assert_eq!(bar(100).len(), 24);
    assert!(bar(50).starts_with("[###########"));
    assert!(!bar(50).contains('\x1b'));
}

#[test]
fn style_resolution_honors_no_color_plain_and_non_tty() {
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Auto, false, true, false),
        RenderStyle::FANCY
    );
    // NO_COLOR disables ANSI & Unicode.
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Auto, false, true, true),
        RenderStyle::PLAIN
    );
    // Non-TTY disables ANSI & Unicode under Auto.
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Auto, false, false, false),
        RenderStyle::PLAIN
    );
    // --plain always forces PLAIN even with --color=always.
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Always, true, true, false),
        RenderStyle::PLAIN
    );
    // --color=always enables ANSI even on non-TTY when not --plain.
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Always, false, false, true),
        RenderStyle::FANCY
    );
    // --color=never disables ANSI.
    assert_eq!(
        RenderStyle::resolve_with(ColorMode::Never, false, true, false),
        RenderStyle::PLAIN
    );
}

fn base_status() -> ArrayStatus {
    let mut st = sample_array_status("tank", Guid([0x8f; 16]));
    st.config_seqno = 17;
    st.region_size = 1 << 30;
    st.parity_cover = 4 << 30;
    st.members[0].dev_path = "/dev/sda1".into();
    st.members[0].size_bytes = 4 << 30;
    st.members[1].dev_path = "/dev/sdb1".into();
    st.members[1].size_bytes = 4 << 30;
    st
}

fn wrap_info(mut status: ArrayStatus) -> StatusInfo {
    if status.stats == ArrayStats::default() {
        status.stats = ArrayStats {
            guest_reads: 1_200,
            guest_writes: 600,
            guest_read_bytes: 26 << 20,
            guest_write_bytes: 100 << 20,
            dev_reads: 3_400,
            dev_writes: 1_800,
            dev_read_bytes: 230 << 20,
            dev_write_bytes: 580 << 20,
            intent_writes: 180,
            intent_bytes: 1 << 20,
            intent_write_bytes: 1 << 20,
            ..Default::default()
        };
    }
    if status.members.len() >= 2 && status.members[0].metrics == DiskMetrics::default() {
        status.members[0].metrics = DiskMetrics {
            guest_reads: 1_200,
            guest_writes: 600,
            guest_read_bytes: 26 << 20,
            guest_write_bytes: 100 << 20,
            dev_reads: 1_200,
            dev_writes: 600,
            dev_read_bytes: 26 << 20,
            dev_write_bytes: 100 << 20,
            ..Default::default()
        };
        status.members[1].metrics = DiskMetrics {
            dev_reads: 2_200,
            dev_writes: 1_200,
            dev_read_bytes: 204 << 20,
            dev_write_bytes: 480 << 20,
            intent_writes: 180,
            intent_bytes: 1 << 20,
            intent_write_bytes: 1 << 20,
            ..Default::default()
        };
    }
    let mut info = status_info_from_array(status);
    info.uptime_ms = 42_000;
    info.vdevs = vec![sample_mounted_vdev("d0", "tank", 4 << 30, "/mnt/d0")];
    info
}

#[test]
fn plain_vs_fancy_status_snapshots_and_exit_codes() {
    let info = wrap_info(base_status());
    let sock = Path::new("/run/ferraid/pools/8f8f/mon.sock");

    let (plain, out_plain) = format_status_styled(&info, sock, RenderStyle::PLAIN);
    assert_eq!(out_plain, StatusOutcome::Healthy);
    assert_eq!(out_plain.code(), 0);
    assert!(
        !plain.contains('\x1b'),
        "plain must have zero ANSI escapes:\n{plain}"
    );
    assert!(
        !plain.contains('╭'),
        "plain must have zero Unicode box glyphs:\n{plain}"
    );
    assert!(
        plain.contains("[OK]"),
        "plain must use ASCII badge:\n{plain}"
    );
    assert!(
        plain.is_ascii(),
        "plain status must be strictly ASCII:\n{plain}"
    );
    assert!(
        plain.contains("guid: 8f8f8f8f8f8f  meta:"),
        "plain status must show clean 12-hex pool guid without ellipsis:\n{plain}"
    );
    assert!(
        plain.contains("PARTUUID")
            && plain.contains("010101010101")
            && plain.contains("020202020202"),
        "plain status DISKS table must show PARTUUID column with 12-hex member IDs:\n{plain}"
    );
    assert!(plain.contains("ARRAY IO (cumulative)"), "got:\n{plain}");
    assert!(plain.contains("amp: 5.81x (incl. bg)"), "got:\n{plain}");
    assert!(plain.contains("flush"), "got:\n{plain}");
    assert!(plain.contains("IO(R/W)"), "got:\n{plain}");
    assert!(plain.contains("BYTES(R/W)"), "got:\n{plain}");
    assert!(plain.contains("1.2K / 600"), "got:\n{plain}");
    assert!(plain.contains("26.0 MiB / 100.0 MiB"), "got:\n{plain}");
    assert!(
        plain.contains("/dev/disk/by-ferraid/tank/d0"),
        "got:\n{plain}"
    );

    let (fancy, out_fancy) = format_status_styled(&info, sock, RenderStyle::FANCY);
    assert_eq!(out_fancy, StatusOutcome::Healthy);
    assert!(
        fancy.contains('\x1b'),
        "fancy must contain ANSI escapes:\n{fancy}"
    );
    assert!(
        fancy.contains("╭─"),
        "fancy must render rounded box:\n{fancy}"
    );
    assert!(
        fancy.contains('●'),
        "fancy must use semantic dot badge:\n{fancy}"
    );
    let fancy_stripped = strip_ansi(&fancy);
    assert!(
        fancy_stripped.contains("guid: 8f8f8f8f8f8f  meta:"),
        "unicode box header must show 12-hex pool guid:\n{fancy_stripped}"
    );
    assert!(
        fancy_stripped.contains("PARTUUID")
            && fancy_stripped.contains("010101010101")
            && fancy_stripped.contains("020202020202"),
        "unicode status DISKS table must show PARTUUID column:\n{fancy_stripped}"
    );
    assert_eq!(visible_len(&fancy_stripped), fancy_stripped.chars().count());
}

#[test]
fn status_outcome_flags_warnings_idle_clear_and_unrecoverable_bytes() {
    use ferraid_proto::status::PoolWarning;

    let ok = base_status();
    assert_eq!(status_outcome(&ok).code(), 0);

    let mut with_warn = base_status();
    with_warn
        .warnings
        .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
    assert_eq!(status_outcome(&with_warn).code(), 2);

    let mut with_mirror_deg = base_status();
    with_mirror_deg
        .warnings
        .push(PoolWarning::ConfigMirrorDegraded {
            detail: "/mnt/usb/config.img: timed out".into(),
        });
    let (mirror_txt, mirror_out) = format_status_styled(
        &wrap_info(with_mirror_deg),
        Path::new("/run/ferraid/s"),
        RenderStyle::PLAIN,
    );
    assert_eq!(mirror_out.code(), 2);
    assert!(
        mirror_txt.contains("config mirror degraded: /mnt/usb/config.img: timed out"),
        "got:\n{mirror_txt}"
    );

    let mut with_idle_err = base_status();
    with_idle_err.recent_jobs.push(CompletedJob {
        boot_id: 1,
        job_id: 2,
        outcome: JobOutcome::IdleClear { cleared_regions: 0 },
        terminal: JobTerminalState::Failed {
            message: "transient write error".into(),
        },
        duration_ms: 12,
        finished_at_unix_ms: 0,
    });
    assert_eq!(status_outcome(&with_idle_err).code(), 2);

    let mut with_unrec = base_status();
    with_unrec.recent_jobs.push(CompletedJob {
        boot_id: 1,
        job_id: 1,
        outcome: JobOutcome::Resync {
            report: ferraid_core::array::RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 1,
                    total: 1,
                    done: true,
                },
                bytes_rewritten: 0,
                unrecoverable_bytes: 3,
                total_bytes: 3,
                was_clean: false,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 5,
        finished_at_unix_ms: 0,
    });
    assert_eq!(status_outcome(&with_unrec).code(), 2);

    // A succeeded rebuild supersedes an earlier cancelled rebuild in `recent_jobs`,
    // so the pool does NOT stay stuck at exit 2.
    let mut recovered_rebuild = base_status();
    recovered_rebuild.recent_jobs = vec![
        CompletedJob {
            boot_id: 1,
            job_id: 3,
            outcome: JobOutcome::Rebuild {
                disk: "d1".into(),
                guid: None,
                dev_path: "/dev/sdf".into(),
                report: ferraid_core::array::DataRebuildReport {
                    target: DiskRef::Data(1),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    read_errors: 0,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 50,
            finished_at_unix_ms: 200,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome: JobOutcome::Rebuild {
                disk: "d1".into(),
                guid: None,
                dev_path: "/dev/sde".into(),
                report: ferraid_core::array::DataRebuildReport {
                    target: DiskRef::Data(1),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 3,
                        total: 10,
                        done: false,
                    },
                    read_errors: 0,
                },
            },
            terminal: JobTerminalState::Cancelled,
            duration_ms: 20,
            finished_at_unix_ms: 100,
        },
    ];
    assert_eq!(status_outcome(&recovered_rebuild).code(), 0);
}

#[test]
fn status_renders_slot_parity_roles_and_warnings() {
    use ferraid_proto::status::PoolWarning;

    let mut st = base_status();
    st.metadata.config_placement = ConfigPlacement::Host;
    st.members[0].slot = 2;
    st.members[1].slot = 0;
    st.warnings
        .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
    st.warnings.push(PoolWarning::IntentDegraded {
        disk: "parity-0".into(),
        detail: "EIO".into(),
    });
    st.intent_degraded_members = vec!["parity-0".into()];

    let (text, outcome) = format_status_styled(
        &wrap_info(st),
        Path::new("/run/ferraid/s"),
        RenderStyle::PLAIN,
    );
    assert_eq!(outcome.code(), 2);
    assert!(text.contains("SLOT"), "expected SLOT column:\n{text}");
    assert!(text.contains("parity-P"), "expected parity-P role:\n{text}");
    assert!(text.contains("WARNINGS (exit code 2)"), "got:\n{text}");
}

#[test]
fn action_plan_and_mounted_refusal_render_cleanly() {
    let plan = ActionPlan {
        summary: "add 1 data disk to stopped pool 'backup'".into(),
        config_seqno: 9,
        target_fingerprint: "7a9f2c11aabbccddeeff001122334455".into(),
        impacts: vec![
            PlanImpact::FullParityResync { bytes: 4 << 30 },
            PlanImpact::ZeroFillsDevice {
                device: "/dev/sde".into(),
                bytes: 2 << 30,
            },
            PlanImpact::SingleConfigCopyWarning { parity_count: 2 },
        ],
        required_confirmations: ConfirmFlags {
            adopt: true,
            force: false,
            allow_parity_invalidation: true,
            confirm_pool: None,
        },
    };
    let txt = format_action_plan(&plan, RenderStyle::PLAIN);
    assert!(txt.contains("PLAN  add 1 data disk"));
    assert!(txt.contains("seqno 9, fp 7a9f2c11aabb..."));
    assert!(txt.contains("FullParityResync"));
    assert!(txt.contains("ZeroFillsDevice: /dev/sde"));
    assert!(txt.contains("ALL EXISTING DATA WILL BE DESTROYED"));
    assert!(txt.contains("host-only pool with P=2"));
    assert!(txt.contains("--keep-existing-data --allow-parity-invalidation"));

    // Color mode must style ZeroFillsDevice in red (destructive), never cyan.
    let fancy = format_action_plan(&plan, RenderStyle::FANCY);
    let red_zero = RenderStyle::FANCY.red("ZeroFillsDevice");
    let red_bullet = RenderStyle::FANCY.red("•");
    assert!(
        fancy.contains(&format!("{red_bullet} {red_zero}: /dev/sde")),
        "ZeroFillsDevice must render in red:\n{fancy:?}"
    );

    let ref_txt = format_mounted_vdevs_refusal(
        "tank",
        &[(
            "d0".into(),
            vec![VdevMount {
                mountpoint: "/mnt/d0".into(),
                fstype: "xfs".into(),
                read_only: false,
                source: "/dev/ublkb0".into(),
            }],
        )],
        RenderStyle::PLAIN,
    );
    assert!(
        ref_txt.starts_with("pool 'tank' has mounted volumes (exit 3)\n"),
        "must not include duplicate 'error: ' prefix:\n{ref_txt}"
    );
    assert!(
        !ref_txt.contains("error: pool"),
        "must not contain lower-case 'error: pool':\n{ref_txt}"
    );
    assert!(ref_txt.contains("/mnt/d0"));
    assert!(
        ref_txt.contains("--force detaches live block devices under mounted filesystems"),
        "expected strengthened --force warning:\n{ref_txt}"
    );

    // Emit through `output::emit_error` to confirm single `Error: ` prefix.
    let err: anyhow::Error = ferraid_control::control::pool_service::CliExitError::conflict(
        ref_txt.trim_end().to_string(),
        None,
    )
    .into();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    assert_eq!(
        crate::output::emit_error(&err, false, &mut stdout, &mut stderr),
        3
    );
    let err_s = String::from_utf8(stderr).unwrap();
    assert!(
        err_s.starts_with("Error: pool 'tank' has mounted volumes (exit 3)\n"),
        "expected single Error: prefix, got:\n{err_s}"
    );
    assert!(
        !err_s.contains("Error: error:"),
        "duplicate Error: error: prefix must not appear:\n{err_s}"
    );
}

#[test]
fn render_offline_pool_displays_foreign_hint_epochs_and_warning() {
    use ferraid_core::meta::{DEFAULT_IO_ALIGN, PoolGuid, PoolName};
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(Guid([0xAA; 16])).unwrap(),
        array_name: PoolName::new("nomad").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                ferraid_core::parity::DataSlot::new(0).unwrap(),
                MemberState::Ok,
                1 << 20,
                Some(ferraid_core::meta::MetaPartUuid::try_from(Guid([11; 16])).unwrap()),
            ),
            MemberMeta::new_parity(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                ferraid_core::parity::ParityKind::P,
                MemberState::Ok,
                1 << 20,
                3,
                Some(ferraid_core::meta::MetaPartUuid::try_from(Guid([22; 16])).unwrap()),
                None,
            ),
        ],
    };
    let mut paths = BTreeMap::new();
    paths.insert(Guid([2; 16]), "/dev/sdb2".to_string());

    let text = format_offline_pool(&OfflinePoolView {
        array_guid: meta.array_guid.as_guid(),
        meta: &meta,
        seqno: 7,
        locality: PoolLocality::Foreign,
        daemon: "not running",
        config_redundancy_warning: Some("SingleConfigCopy: only 1 config copy"),
        member_paths: &paths,
        style: RenderStyle::PLAIN,
    });
    assert!(!text.contains('\x1b'), "plain must have zero ANSI escapes");
    assert!(
        text.is_ascii(),
        "plain offline status must be ASCII:\n{text}"
    );
    assert!(text.contains("pool nomad (guid aaaaaaaaaaaa, config seqno 7)"));
    assert!(text.contains("guid 010101010101  (device not found)"));
    assert!(text.contains("guid 020202020202  /dev/sdb2"));
    assert!(
        !text.contains("..."),
        "clean 12-hex GUIDs must omit ellipsis:\n{text}"
    );
    assert!(text.contains("ferraid pool import nomad"));
    assert!(text.contains("parity-0 [parity] ok epoch=3"));

    let fancy = format_offline_pool(&OfflinePoolView {
        array_guid: meta.array_guid.as_guid(),
        meta: &meta,
        seqno: 7,
        locality: PoolLocality::Foreign,
        daemon: "not running",
        config_redundancy_warning: Some("SingleConfigCopy: only 1 config copy"),
        member_paths: &paths,
        style: RenderStyle::FANCY,
    });
    assert!(fancy.contains('\x1b'), "fancy must emit ANSI escapes");
    assert_eq!(strip_ansi(&fancy), text);
}

#[test]
fn format_status_renders_cumulative_metrics_and_histograms() {
    use ferraid_proto::telemetry::{DevIoClassHist, DiskOsSnapshot, IoClass};

    let mut info = wrap_info(base_status());
    info.status.stats.dev_flushes = 42;
    let mut d0_hist = DevIoClassHist::default();
    d0_hist.record_read_us(IoClass::Data, 2_000);
    d0_hist.record_flush_us(IoClass::Data, 1_500);
    let mut p0_hist = DevIoClassHist::default();
    p0_hist.record_write_us(IoClass::Parity, 4_000);
    p0_hist.record_flush_us(IoClass::Parity, 8_000);
    info.disk_os = vec![
        DiskOsSnapshot {
            lat: d0_hist,
            last_error_age_ms: None,
        },
        DiskOsSnapshot {
            lat: p0_hist,
            last_error_age_ms: None,
        },
    ];
    info.vdevs[0].guest_lat.record_us(6_000);

    let d0_comb = d0_hist.dev_combined_hist();
    let p0_comb = p0_hist.dev_combined_hist();
    let array_dev_comb = d0_comb.merge(&p0_comb);
    let array_flush_comb = d0_hist.data.flush.merge(&p0_hist.parity.flush);
    let expected_d0 = format!(
        "{} / {}",
        opt_us_to_ms(d0_comb.p50_us(), RenderStyle::PLAIN),
        opt_us_to_ms(d0_comb.p99_us(), RenderStyle::PLAIN)
    );
    let expected_p0 = format!(
        "{} / {}",
        opt_us_to_ms(p0_comb.p50_us(), RenderStyle::PLAIN),
        opt_us_to_ms(p0_comb.p99_us(), RenderStyle::PLAIN)
    );
    let expected_array_dev = format!(
        "{} / {} ms   amp: 5.81x (incl. bg)",
        opt_us_to_ms(array_dev_comb.p50_us(), RenderStyle::PLAIN),
        opt_us_to_ms(array_dev_comb.p99_us(), RenderStyle::PLAIN)
    );
    let expected_array_flush = format!(
        "  flush         42 ops{:44}lat p50/p99: {} / {} ms",
        "",
        opt_us_to_ms(array_flush_comb.p50_us(), RenderStyle::PLAIN),
        opt_us_to_ms(array_flush_comb.p99_us(), RenderStyle::PLAIN),
    );
    let expected_guest = format!(
        "{} / {} ms",
        opt_us_to_ms(info.vdevs[0].guest_lat.p50_us(), RenderStyle::PLAIN),
        opt_us_to_ms(info.vdevs[0].guest_lat.p99_us(), RenderStyle::PLAIN)
    );

    let (text, outcome) =
        format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    assert_eq!(outcome, StatusOutcome::Healthy);
    assert!(d0_comb.p50_us().is_some() && p0_comb.p50_us().is_some());
    assert!(array_flush_comb.p50_us().is_some());
    assert!(info.vdevs[0].guest_lat.p50_us().is_some());
    assert!(
        text.contains("ARRAY IO (cumulative)"),
        "expected cumulative ARRAY IO header:\n{text}"
    );
    assert!(
        text.contains(&expected_array_dev),
        "expected array cumulative dev latency + amp ({expected_array_dev}):\n{text}"
    );
    assert!(
        text.contains(&expected_array_flush),
        "expected array cumulative flush latency ({expected_array_flush}):\n{text}"
    );
    assert!(
        text.contains(&expected_d0),
        "expected d0 cumulative latency ({expected_d0}):\n{text}"
    );
    assert!(
        text.contains(&expected_p0),
        "expected p0 cumulative latency ({expected_p0}):\n{text}"
    );
    assert!(
        text.contains(&expected_guest),
        "expected guest cumulative latency ({expected_guest}):\n{text}"
    );
}

#[test]
fn format_watch_plain_line_covers_healthy_degraded_rates_and_empty_ticks() {
    use ferraid_core::array::ScrubReport;
    use ferraid_proto::status::{LiveJobSnapshot, WindowedRate};

    // 1. Empty idle sample on a healthy pool.
    let empty_totals = ArrayLiveTotals::default();
    let empty_line =
        format_watch_plain_line(1_700_000_000, ArrayState::Healthy, 0, &empty_totals, &[]);
    assert_eq!(
        empty_line,
        "ts=1700000000 state=healthy guest_rw_mib_s=0.0/0.0 phys_rw_mib_s=0.0/0.0 amp=- guest_p99_ms=- disk_p99_ms=- dirty=0 job=idle eta=-"
    );
    assert!(!empty_line.contains('\x1b'));

    // 2. Active I/O on a healthy pool with active scrub + ETA.
    let active_totals = ArrayLiveTotals {
        guest_read_iops: 320,
        guest_write_iops: 140,
        guest_read_bps: 26 << 20,
        guest_write_bps: 12 << 20,
        dev_read_iops: 400,
        dev_write_iops: 280,
        dev_read_bps: 52 << 20,
        dev_write_bps: 24 << 20,
        intent_writes_per_sec: 16,
        intent_bps: 64 << 10,
        write_amp_x100: Some(200),
        guest_p50_us: Some(600),
        guest_p99_us: Some(2_500),
        dev_p50_us: Some(400),
        dev_p99_us: Some(1_200),
    };
    let scrub_ops = vec![OpProgress {
        boot_id: 1,
        job_id: 2,
        snapshot: LiveJobSnapshot::Scrub(ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Bytes,
                cursor: 5,
                total: 10,
                done: false,
            },
            clean_bytes: 5,
            repaired_parity: 0,
            repaired_bytes: 0,
            repairs: Default::default(),
            aborted: false,
        }),
        elapsed_ms: 4_000,
        rate: WindowedRate {
            bytes_per_sec: 8 << 20,
            eta_ms: Some(4_200),
        },
        paused: false,
        cancellable: true,
    }];
    let healthy_line = format_watch_plain_line(
        1_700_000_005,
        ArrayState::Healthy,
        7,
        &active_totals,
        &scrub_ops,
    );
    assert_eq!(
        healthy_line,
        "ts=1700000005 state=healthy guest_rw_mib_s=26.0/12.0 phys_rw_mib_s=52.0/24.0 amp=2.00x guest_p99_ms=2.5 disk_p99_ms=1.2 dirty=7 job=scrub:50% eta=4.2s"
    );

    // 3. Degraded array with rebuild op lacking ETA yet.
    let degraded_ops = vec![OpProgress {
        boot_id: 1,
        job_id: 3,
        snapshot: LiveJobSnapshot::Rebuild(ferraid_core::array::DataRebuildReport {
            target: DiskRef::Data(0),
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Bytes,
                cursor: 3,
                total: 10,
                done: false,
            },
            read_errors: 0,
        }),
        elapsed_ms: 1_000,
        rate: WindowedRate {
            bytes_per_sec: 0,
            eta_ms: None,
        },
        paused: false,
        cancellable: true,
    }];
    let degraded_line = format_watch_plain_line(
        1_700_000_010,
        ArrayState::Degraded,
        12,
        &active_totals,
        &degraded_ops,
    );
    assert_eq!(
        degraded_line,
        "ts=1700000010 state=degraded guest_rw_mib_s=26.0/12.0 phys_rw_mib_s=52.0/24.0 amp=2.00x guest_p99_ms=2.5 disk_p99_ms=1.2 dirty=12 job=rebuild:30% eta=-"
    );
}

#[test]
fn human_count_and_human_bytes_boundary_promotion() {
    assert_eq!(human_count(0), "0");
    assert_eq!(human_count(999), "999");
    assert_eq!(human_count(1_000), "1.0K");
    assert_eq!(human_count(999_949), "999.9K");
    assert_eq!(human_count(999_950), "1.0M");
    assert_eq!(human_count(999_999), "1.0M");
    assert_eq!(human_count(1_000_000), "1.0M");
    assert_eq!(human_count(999_999_999), "1.0G");

    assert_eq!(human_bytes(0), "0 B");
    assert_eq!(human_bytes(1_023), "1023 B");
    assert_eq!(human_bytes(1_024), "1.0 KiB");
    assert_eq!(human_bytes(1_048_575), "1.0 MiB");
    assert_eq!(human_bytes(1_048_576), "1.0 MiB");
    assert_eq!(human_bytes(1_073_741_823), "1.0 GiB");
    assert_eq!(human_bytes(1_073_741_824), "1.0 GiB");
}

#[test]
fn event_age_preserves_sub_second_precision() {
    let ev = ArrayEvent {
        seq: 1,
        boot_id: 9,
        timestamp_unix_ms: 1_700_000_001_000,
        uptime_ms: 1_580,
        severity: Severity::Info,
        kind: EventKind::JobStarted {
            op: OpKind::Scrub,
            disk: None,
            guid: None,
        },
    };
    let line = format_event_line(&ev, Some(2_000), RenderStyle::PLAIN);
    assert!(line.contains("420ms ago"), "expected 420ms ago in:\n{line}");
    assert!(line.is_ascii(), "plain event line must be ASCII:\n{line}");

    let older = format_event_line(&ev, Some(3_580), RenderStyle::PLAIN);
    assert!(older.contains("2.0s ago"), "expected 2.0s ago in:\n{older}");
}

#[test]
fn format_pool_box_aborted_verify_and_plain_fancy_header_parity() {
    let mut st = base_status();
    st.warnings
        .push(ferraid_proto::status::PoolWarning::UserRecoveryUnavailable);
    st.recent_jobs.push(CompletedJob {
        boot_id: 1,
        job_id: 2,
        outcome: JobOutcome::Verify {
            report: ferraid_core::array::VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Bytes,
                    cursor: 5,
                    total: 10,
                    done: false,
                },
                clean_bytes: 5,
                mismatched_bytes: 0,
                mismatches: Default::default(),
                aborted: true,
            },
        },
        terminal: ferraid_proto::status::JobTerminalState::Cancelled,
        duration_ms: 1_200,
        finished_at_unix_ms: 0,
    });
    st.recent_jobs.push(CompletedJob {
        boot_id: 1,
        job_id: 3,
        outcome: JobOutcome::IdleClear { cleared_regions: 0 },
        terminal: ferraid_proto::status::JobTerminalState::Interrupted,
        duration_ms: 250,
        finished_at_unix_ms: 0,
    });

    let info = wrap_info(st);
    let sock = Path::new("/run/ferraid/pools/8f8f/mon.sock");
    let (plain, _) = format_status_styled(&info, sock, RenderStyle::PLAIN);
    let (fancy, _) = format_status_styled(&info, sock, RenderStyle::FANCY);
    assert!(plain.is_ascii(), "plain status must be ASCII:\n{plain}");
    assert!(
        plain.contains("verified: [WARN] cancelled (1.2s)"),
        "aborted verify must not print ok:\n{plain}"
    );
    assert!(
        plain.contains("intent-settle: [WARN] interrupted (250ms)"),
        "interrupted intent-settle must not print ok:\n{plain}"
    );
    assert!(
        !plain.contains("idle-clear:"),
        "old idle-clear: label must not appear:\n{plain}"
    );
    assert!(
        plain.contains("[WARN] healthy (warnings)"),
        "plain box header must match fancy state_badge/state_text:\n{plain}"
    );
    assert!(
        strip_ansi(&fancy).contains("healthy (warnings)"),
        "fancy box header must match:\n{}",
        strip_ansi(&fancy)
    );
}

#[test]
fn plain_status_is_strictly_ascii_with_full_content() {
    let mut st = base_status();
    st.read_only = true;
    st.members[0].metrics.last_error = Some(ferraid_core::disk::metrics::CoreDiskError {
        op: ferraid_core::disk::metrics::IoOpKind::Read,
        offset: 4096,
        errno: Some(5),
        class: ferraid_core::disk::metrics::DevErrorClass::Transient,
    });
    st.members[0].metrics.read_errors = 1;
    st.warnings
        .push(ferraid_proto::status::PoolWarning::SingleConfigCopy { parity_count: 1 });
    st.intent_degraded_members = vec!["parity-0".into()];
    st.ops = vec![OpProgress {
        boot_id: 1,
        job_id: 3,
        snapshot: ferraid_proto::status::LiveJobSnapshot::Scrub(ferraid_core::array::ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Bytes,
                cursor: 2,
                total: 10,
                done: false,
            },
            clean_bytes: 2,
            repaired_parity: 0,
            repaired_bytes: 0,
            repairs: Default::default(),
            aborted: false,
        }),
        elapsed_ms: 1_500,
        rate: ferraid_proto::telemetry::WindowedRate {
            bytes_per_sec: 4 << 20,
            eta_ms: Some(5_000),
        },
        paused: false,
        cancellable: true,
    }];
    st.recent_jobs = vec![CompletedJob {
        boot_id: 1,
        job_id: 2,
        outcome: JobOutcome::Scrub {
            report: ferraid_core::array::ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: 10,
                    total: 10,
                    done: true,
                },
                clean_bytes: 9,
                repaired_parity: 1,
                repaired_bytes: 1,
                repairs: ferraid_core::array::BoundedSample {
                    items: vec![3],
                    dropped: 2,
                },
                aborted: false,
            },
        },
        terminal: ferraid_proto::status::JobTerminalState::Succeeded,
        duration_ms: 3_400,
        finished_at_unix_ms: 0,
    }];
    let mut info = wrap_info(st);
    info.uptime_ms = 2_420;
    info.recent_events = vec![ArrayEvent {
        seq: 1,
        boot_id: 1,
        timestamp_unix_ms: 1_700_000_002_000,
        uptime_ms: 2_000,
        severity: Severity::Warn,
        kind: EventKind::DiskFailed {
            disk: "data-0".into(),
            guid: None,
            reason: FailureReason::IoError,
            error: Some("EIO on /dev/disk/by-id/very-long-device-path".into()),
        },
    }];

    let (plain, _) = format_status_styled(
        &info,
        Path::new("/run/ferraid/pools/8f8f8f8f8f8f8f8f/mon.sock"),
        RenderStyle::PLAIN,
    );
    let non_ascii: Vec<(usize, char)> = plain
        .char_indices()
        .filter(|(_, c)| !c.is_ascii())
        .collect();
    assert!(
        non_ascii.is_empty(),
        "plain status must be strictly ASCII, found {non_ascii:?}:\n{plain}"
    );
    assert!(
        plain.contains("last error read @ 4.0 KiB"),
        "expected Display IoOpKind without Debug leak:\n{plain}"
    );
    assert!(
        plain.contains("420ms ago"),
        "expected sub-second age:\n{plain}"
    );
}

#[test]
fn format_errs_compact_covers_all_combinations() {
    use super::status::format_errs_compact;
    assert_eq!(format_errs_compact(0, 0, 0, RenderStyle::PLAIN), "0");
    assert_eq!(format_errs_compact(1, 0, 0, RenderStyle::PLAIN), "1R");
    assert_eq!(format_errs_compact(0, 2, 0, RenderStyle::PLAIN), "2W");
    assert_eq!(format_errs_compact(0, 0, 3, RenderStyle::PLAIN), "3I");
    assert_eq!(format_errs_compact(1, 2, 0, RenderStyle::PLAIN), "1R/2W");
    assert_eq!(format_errs_compact(1, 0, 3, RenderStyle::PLAIN), "1R/3I");
    assert_eq!(format_errs_compact(0, 2, 3, RenderStyle::PLAIN), "2W/3I");
    assert_eq!(format_errs_compact(1, 2, 3, RenderStyle::PLAIN), "1R/2W/3I");
    let fancy = format_errs_compact(1, 2, 3, RenderStyle::FANCY);
    assert!(fancy.contains("\x1b["));
    assert_eq!(strip_ansi(&fancy), "1R/2W/3I");
}

#[test]
fn status_renders_states_jobs_multiparity_failures_and_multimounts() {
    use ferraid_core::array::{
        BoundedSample, DataRebuildReport, RecoveryReport, ScrubReport, VerifyReport,
    };
    use ferraid_core::disk::metrics::{CoreDiskError, DevErrorClass, IoOpKind};
    use ferraid_proto::status::LiveJobSnapshot;

    // 1. Degraded / Rebuilding (degraded) / Recovering + IdleClear/Verify box states.
    for (state, failed_member, expected_hdr) in [
        (ArrayState::Degraded, true, "degraded"),
        (ArrayState::Rebuilding, true, "rebuilding (degraded)"),
        (ArrayState::Rebuilding, false, "rebuilding"),
        (ArrayState::Resyncing, false, "resyncing"),
    ] {
        let mut st = base_status();
        st.state = state;
        st.metadata.intent_dir = Some("/var/lib/ferraid/intents".into());
        if failed_member {
            st.members[0].health = DiskHealth::Failed;
            st.members[0].failure_reason = Some(FailureReason::IoError);
        } else {
            st.members[0].health = DiskHealth::Rebuilding;
        }
        st.ops.push(OpProgress {
            boot_id: 1,
            job_id: 1,
            snapshot: LiveJobSnapshot::Resync(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 2,
                    total: 8,
                    done: false,
                },
                bytes_rewritten: 4,
                unrecoverable_bytes: 1,
                total_bytes: 16,
                was_clean: false,
            }),
            elapsed_ms: 2_000,
            rate: ferraid_proto::telemetry::WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None,
            },
            paused: true,
            cancellable: true,
        });
        st.ops.push(OpProgress {
            boot_id: 1,
            job_id: 2,
            snapshot: LiveJobSnapshot::Verify(VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Bytes,
                    cursor: 3,
                    total: 10,
                    done: false,
                },
                clean_bytes: 2,
                mismatched_bytes: 1,
                mismatches: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 1_500,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });
        st.ops.push(OpProgress {
            boot_id: 1,
            job_id: 3,
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: 4,
                    total: 10,
                    done: false,
                },
                clean_bytes: 3,
                repaired_parity: 1,
                repaired_bytes: 1,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 1_500,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });
        st.recent_jobs = vec![
            CompletedJob {
                boot_id: 1,
                job_id: 4,
                outcome: JobOutcome::IdleClear { cleared_regions: 5 },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 100,
                finished_at_unix_ms: 0,
            },
            CompletedJob {
                boot_id: 1,
                job_id: 5,
                outcome: JobOutcome::Verify {
                    report: VerifyReport {
                        progress: Progress {
                            kind: OpKind::Verify,
                            unit: OpUnit::Bytes,
                            cursor: 10,
                            total: 10,
                            done: true,
                        },
                        clean_bytes: 8,
                        mismatched_bytes: 2,
                        mismatches: Default::default(),
                        aborted: false,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 500,
                finished_at_unix_ms: 0,
            },
        ];
        let (out, _) = format_status_styled(
            &wrap_info(st),
            Path::new("/run/a/mon.sock"),
            RenderStyle::PLAIN,
        );
        assert!(out.contains(expected_hdr), "missing {expected_hdr}:\n{out}");
        assert!(out.contains("[PAUSED]"), "missing [PAUSED]:\n{out}");
        assert!(out.contains("regions"), "missing regions unit:\n{out}");
        assert!(out.contains("intent"), "missing intent dir:\n{out}");
    }

    // 2. All FailureReason variants, parity-Q/R/parity, [config: failed], size=0,
    //    empty dev_path, last_error without errno, vdevs empty, and multi-mounts.
    let mut st = base_status();
    st.members.push(ferraid_proto::status::MemberStatus {
        guid: Guid([0xB1; 16]),
        role: MemberRole::Parity,
        state: MemberState::Failed,
        dref: DiskRef::Parity(1),
        dev_path: String::new(),
        health: DiskHealth::Healthy,
        size_bytes: 0,
        metrics: DiskMetrics {
            last_error: Some(CoreDiskError {
                op: IoOpKind::Write,
                offset: 0,
                errno: None,
                class: DevErrorClass::Fatal,
            }),
            ..Default::default()
        },
        slot: 1,
        failure_reason: Some(FailureReason::ConfigFailed),
    });
    st.members.push(ferraid_proto::status::MemberStatus {
        guid: Guid([0xB2; 16]),
        role: MemberRole::Parity,
        state: MemberState::Ok,
        dref: DiskRef::Parity(2),
        dev_path: "/dev/sdq".into(),
        health: DiskHealth::Failed,
        size_bytes: 1 << 30,
        metrics: Default::default(),
        slot: 2,
        failure_reason: Some(FailureReason::AdminFail),
    });
    st.members.push(ferraid_proto::status::MemberStatus {
        guid: Guid([0xB3; 16]),
        role: MemberRole::Parity,
        state: MemberState::Ok,
        dref: DiskRef::Parity(3),
        dev_path: "/dev/sdr".into(),
        health: DiskHealth::Absent,
        size_bytes: 1 << 30,
        metrics: Default::default(),
        slot: 3,
        failure_reason: Some(FailureReason::AbsentOnBoot),
    });
    st.members[0].health = DiskHealth::Failed;
    st.members[0].failure_reason = None;
    st.recent_jobs = vec![
        CompletedJob {
            boot_id: 1,
            job_id: 1,
            outcome: JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 2,
                        total: 4,
                        done: false,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
                    was_clean: false,
                },
            },
            terminal: JobTerminalState::Failed {
                message: "rec boom".into(),
            },
            duration_ms: 200,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome: JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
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
            terminal: JobTerminalState::Succeeded,
            duration_ms: 10,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 3,
            outcome: JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 4,
                        total: 4,
                        done: true,
                    },
                    bytes_rewritten: 3,
                    unrecoverable_bytes: 2,
                    total_bytes: 5,
                    was_clean: false,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 300,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 4,
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Bytes,
                        cursor: 1,
                        total: 4,
                        done: false,
                    },
                    clean_bytes: 1,
                    repaired_parity: 0,
                    repaired_bytes: 0,
                    repairs: BoundedSample::default(),
                    aborted: true,
                },
            },
            terminal: JobTerminalState::Cancelled,
            duration_ms: 50,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 5,
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Bytes,
                        cursor: 1,
                        total: 4,
                        done: false,
                    },
                    clean_bytes: 0,
                    repaired_parity: 0,
                    repaired_bytes: 0,
                    repairs: BoundedSample::default(),
                    aborted: false,
                },
            },
            terminal: JobTerminalState::Failed {
                message: "scrub boom".into(),
            },
            duration_ms: 60,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 6,
            outcome: JobOutcome::Verify {
                report: VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Bytes,
                        cursor: 1,
                        total: 4,
                        done: false,
                    },
                    clean_bytes: 0,
                    mismatched_bytes: 0,
                    mismatches: BoundedSample::default(),
                    aborted: false,
                },
            },
            terminal: JobTerminalState::Failed {
                message: "ver boom".into(),
            },
            duration_ms: 70,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 7,
            outcome: JobOutcome::Rebuild {
                disk: "data-0".into(),
                guid: None,
                dev_path: "/dev/sdy".into(),
                report: DataRebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 1,
                        total: 4,
                        done: false,
                    },
                    read_errors: 2,
                },
            },
            terminal: JobTerminalState::Failed {
                message: "rb boom".into(),
            },
            duration_ms: 100,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 8,
            outcome: JobOutcome::Rebuild {
                disk: "data-0".into(),
                guid: None,
                dev_path: "/dev/sdy".into(),
                report: DataRebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 2,
                        total: 4,
                        done: false,
                    },
                    read_errors: 0,
                },
            },
            terminal: JobTerminalState::Cancelled,
            duration_ms: 100,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 9,
            outcome: JobOutcome::Rebuild {
                disk: "data-0".into(),
                guid: None,
                dev_path: "/dev/sdy".into(),
                report: DataRebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 2,
                        total: 4,
                        done: false,
                    },
                    read_errors: 0,
                },
            },
            terminal: JobTerminalState::Interrupted,
            duration_ms: 100,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 10,
            outcome: JobOutcome::Rebuild {
                disk: "data-0".into(),
                guid: None,
                dev_path: "/dev/sdy".into(),
                report: DataRebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 4,
                        total: 4,
                        done: true,
                    },
                    read_errors: 1,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 400,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 11,
            outcome: JobOutcome::IdleClear { cleared_regions: 0 },
            terminal: JobTerminalState::Failed {
                message: "idle boom".into(),
            },
            duration_ms: 40,
            finished_at_unix_ms: 0,
        },
    ];
    let mut info = wrap_info(st);
    info.vdevs = vec![
        sample_mounted_vdev("data-0", "tank", 1 << 30, "/mnt/a"),
        sample_mounted_vdev("data-1", "tank", 1 << 30, "/mnt/b"),
    ];
    info.vdevs[0].mounts.push(VdevMount {
        mountpoint: "/mnt/a_ro".into(),
        fstype: "xfs".into(),
        read_only: true,
        source: "/dev/ublkb0".into(),
    });
    info.vdevs[1].mounts.clear();
    let (out, _) = format_status_styled(&info, Path::new("/run/a/mon.sock"), RenderStyle::PLAIN);
    for needle in [
        "parity-Q",
        "parity-R",
        "[config: failed]",
        "(no device)",
        "re-run replace with a fresh device",
        "(not mounted)",
        "/mnt/a_ro",
        "settle intent log   FAILED",
        "idle boom",
        "rb boom",
        "rec boom",
        "scrub boom",
        "ver boom",
        "UNRECOVERABLE",
    ] {
        assert!(out.contains(needle), "missing {needle:?} in:\n{out}");
    }

    // 3. Empty vdevs placeholder.
    let mut empty_info = wrap_info(base_status());
    empty_info.vdevs.clear();
    let (empty_out, _) = format_status_styled(
        &empty_info,
        Path::new("/run/a/mon.sock"),
        RenderStyle::PLAIN,
    );
    assert!(empty_out.contains("none published"));
}

#[test]
fn status_dirty_bytes_clamping_pluralization_and_intent_write_bytes() {
    let sock = Path::new("/run/ferraid/s");

    // 1. 0 dirty regions -> plural "0 regions (0 B)".
    let mut st0 = base_status();
    st0.region_size = 1 << 30;
    st0.parity_cover = 397 << 20;
    st0.dirty_regions = 0;
    let (out0, _) = format_status_styled(&wrap_info(st0), sock, RenderStyle::PLAIN);
    assert!(
        out0.contains("dirty: 0 regions (0 B)"),
        "expected 'dirty: 0 regions (0 B)':\n{out0}"
    );

    // 2. 1 dirty region larger than parity_cover -> singular + clamped to parity_cover.
    let mut st1 = base_status();
    st1.region_size = 1 << 30;
    st1.parity_cover = 397 << 20;
    st1.dirty_regions = 1;
    let (out1, _) = format_status_styled(&wrap_info(st1), sock, RenderStyle::PLAIN);
    assert!(
        out1.contains("dirty: 1 region (397.0 MiB)"),
        "expected singular clamped dirty bytes:\n{out1}"
    );

    // 3. Multiple dirty regions clamped to parity_cover -> plural + clamped.
    let mut st2 = base_status();
    st2.region_size = 1 << 30;
    st2.parity_cover = 397 << 20;
    st2.dirty_regions = 2;
    let (out2, _) = format_status_styled(&wrap_info(st2), sock, RenderStyle::PLAIN);
    assert!(
        out2.contains("dirty: 2 regions (397.0 MiB)"),
        "expected plural clamped dirty bytes:\n{out2}"
    );

    // 4. parity_cover == 0 falls back to dirty_regions * region_size.
    let mut st_fallback = base_status();
    st_fallback.region_size = 64 << 20;
    st_fallback.parity_cover = 0;
    st_fallback.dirty_regions = 1;
    let (out_fb, _) = format_status_styled(&wrap_info(st_fallback), sock, RenderStyle::PLAIN);
    assert!(
        out_fb.contains("dirty: 1 region (64.0 MiB)"),
        "expected fallback dirty bytes when parity_cover == 0:\n{out_fb}"
    );

    // 5. `intent W` and `amp` must use `intent_write_bytes`, NOT `intent_bytes` (reads + writes).
    let mut st_intent = base_status();
    st_intent.stats = ArrayStats {
        guest_writes: 20,
        guest_write_bytes: 100 << 10,
        dev_writes: 40,
        dev_write_bytes: 200 << 10,
        intent_reads: 64,
        intent_writes: 10,
        intent_read_bytes: 256 << 10,
        intent_write_bytes: 40 << 10,
        intent_bytes: 296 << 10,
        ..Default::default()
    };
    let (out_int, _) = format_status_styled(&wrap_info(st_intent), sock, RenderStyle::PLAIN);
    assert!(
        out_int.contains("intent        10 W (40.0 KiB)"),
        "intent W must display intent_write_bytes (40.0 KiB), not intent_bytes (296.0 KiB):\n{out_int}"
    );
    // amp = ((200 KiB + 40 KiB) * 100) / 100 KiB = 2.40x (would be 4.96x if using intent_bytes).
    assert!(
        out_int.contains("amp: 2.40x (incl. bg)"),
        "expected amp 2.40x (incl. bg):\n{out_int}"
    );
}

#[test]
fn status_retired_vs_active_errors_badge_warnings_and_exit_codes() {
    use ferraid_core::array::{RecoveryReport, VerifyReport};
    use ferraid_proto::status::PoolWarning;

    let sock = Path::new("/run/ferraid/pools/8f8f/mon.sock");

    // 1. Retired errors only (replaced disk archived in stats, active members clean):
    //    exit 0, green healthy badge, zero WARNINGS section, and `({N} retired)` annotation.
    let mut retired_only = base_status();
    retired_only.stats.read_errors = 3;
    let (ret_plain, ret_out) =
        format_status_styled(&wrap_info(retired_only.clone()), sock, RenderStyle::PLAIN);
    assert_eq!(ret_out, StatusOutcome::Healthy);
    assert_eq!(ret_out.code(), 0);
    assert!(ret_plain.is_ascii() && !ret_plain.contains('\x1b'));
    assert!(
        ret_plain.contains("[OK] healthy"),
        "retired-only status must stay green healthy:\n{ret_plain}"
    );
    assert!(
        !ret_plain.contains("healthy (warnings)") && !ret_plain.contains("WARNINGS"),
        "retired-only status must not show warnings:\n{ret_plain}"
    );
    assert!(
        ret_plain.contains("errors: 3 R / 0 W / 0 I (3 retired)"),
        "ARRAY IO intent line must annotate retired error count:\n{ret_plain}"
    );

    // 2. Active member IO errors on an otherwise Healthy array (empty st.warnings):
    //    exit 2, amber `healthy (warnings)` badge, single `WARNINGS (exit code 2)` section,
    //    and retired count if cumulative stats also carry older retired errors.
    let mut active_err = base_status();
    active_err.members[0].metrics.read_errors = 1;
    active_err.members[0].metrics.write_errors = 2;
    active_err.stats.read_errors = 4;
    active_err.stats.write_errors = 2;
    let (act_plain, act_out) =
        format_status_styled(&wrap_info(active_err.clone()), sock, RenderStyle::PLAIN);
    assert_eq!(act_out, StatusOutcome::NeedsAttention);
    assert_eq!(act_out.code(), 2);
    assert!(act_plain.is_ascii() && !act_plain.contains('\x1b'));
    assert!(
        act_plain.contains("[WARN] healthy (warnings)"),
        "active errors must switch Healthy badge to healthy (warnings):\n{act_plain}"
    );
    assert!(
        act_plain.contains("WARNINGS (exit code 2)")
            && act_plain.contains("active member IO errors: 1 R / 2 W / 0 I"),
        "WARNINGS block must explain active member IO errors:\n{act_plain}"
    );
    assert!(
        !act_plain.contains("ATTENTION"),
        "must keep single WARNINGS section without duplicate ATTENTION header:\n{act_plain}"
    );
    assert!(
        act_plain.contains("errors: 4 R / 2 W / 0 I (3 retired)"),
        "expected retired count alongside active errors:\n{act_plain}"
    );
    let (act_fancy, _) = format_status_styled(&wrap_info(active_err), sock, RenderStyle::FANCY);
    assert!(strip_ansi(&act_fancy).contains("▲ healthy (warnings)"));

    // 3. Non-PoolWarning triggers: config-failed healthy member, uncovered intent_degraded_members,
    //    verify mismatches, recovery unrecoverable bytes, and failed intent-settle.
    let mut multi = base_status();
    multi.members[0].state = MemberState::Failed;
    multi.warnings.push(PoolWarning::IntentDegraded {
        disk: "parity-0".into(),
        detail: "EIO".into(),
    });
    multi.intent_degraded_members = vec!["parity-0".into(), "parity-1".into()];
    multi.recent_jobs = vec![
        CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome: JobOutcome::Verify {
                report: VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Bytes,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    clean_bytes: 8,
                    mismatched_bytes: 2,
                    mismatches: Default::default(),
                    aborted: false,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 50,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 1,
            outcome: JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 1,
                        total: 1,
                        done: true,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 4,
                    total_bytes: 4,
                    was_clean: false,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 30,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 3,
            outcome: JobOutcome::IdleClear { cleared_regions: 0 },
            terminal: JobTerminalState::Failed {
                message: "intent flush EIO".into(),
            },
            duration_ms: 10,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 4,
            outcome: JobOutcome::Scrub {
                report: ferraid_core::array::ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Bytes,
                        cursor: 3,
                        total: 10,
                        done: false,
                    },
                    clean_bytes: 3,
                    repaired_parity: 0,
                    repaired_bytes: 0,
                    repairs: Default::default(),
                    aborted: true,
                },
            },
            terminal: JobTerminalState::Cancelled,
            duration_ms: 15,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 5,
            outcome: JobOutcome::Rebuild {
                disk: "data-1".into(),
                guid: None,
                dev_path: "/dev/sde".into(),
                report: ferraid_core::array::DataRebuildReport {
                    target: DiskRef::Data(1),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    read_errors: 2,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 25,
            finished_at_unix_ms: 0,
        },
    ];
    let (multi_plain, multi_out) =
        format_status_styled(&wrap_info(multi), sock, RenderStyle::PLAIN);
    assert_eq!(multi_out, StatusOutcome::NeedsAttention);
    assert!(multi_plain.is_ascii() && !multi_plain.contains('\x1b'));
    assert!(multi_plain.contains("[WARN] healthy (warnings)"));
    for needle in [
        "WARNINGS (exit code 2)",
        "intent degraded on parity-0: EIO",
        "intent degraded on parity-1",
        "data-0 marked failed in config (live health: healthy)",
        "last verify parity found 2 B mismatched",
        "last resync dirty parity left 4 B unrecoverable",
        "last settle intent log failed: intent flush EIO",
        "last scrub parity cancelled before completion",
        "last rebuild data disk encountered 2 survivor read error(s)",
    ] {
        assert!(
            multi_plain.contains(needle),
            "missing warning reason {needle:?}:\n{multi_plain}"
        );
    }
    // `parity-0` is already covered by PoolWarning::IntentDegraded so it appears only once.
    assert_eq!(
        multi_plain.matches("intent degraded on parity-0").count(),
        1,
        "covered intent_degraded_members entry must not duplicate:\n{multi_plain}"
    );

    // 4. Normal online rebuild (`state: Rebuilding`, rebuilding disk still `MemberState::Failed`
    //    in config until rebuild completes) must NOT emit a spurious WARNINGS block.
    let mut rebuilding = base_status();
    rebuilding.state = ArrayState::Rebuilding;
    rebuilding.members[0].state = MemberState::Failed;
    rebuilding.members[0].health = DiskHealth::Rebuilding;
    let (rb_plain, rb_out) = format_status_styled(&wrap_info(rebuilding), sock, RenderStyle::PLAIN);
    assert_eq!(rb_out, StatusOutcome::NeedsAttention);
    assert!(rb_plain.is_ascii() && !rb_plain.contains('\x1b'));
    assert!(
        rb_plain.contains("[RUN] rebuilding"),
        "expected rebuilding badge:\n{rb_plain}"
    );
    assert!(
        !rb_plain.contains("WARNINGS") && !rb_plain.contains("marked failed in config"),
        "normal online rebuild must not emit spurious WARNINGS section:\n{rb_plain}"
    );
}

#[test]
fn offline_status_missing_device_and_pools_table_12hex_guid() {
    use ferraid_control::control::errors::ExitClass;
    use ferraid_core::meta::{DEFAULT_IO_ALIGN, PoolGuid, PoolName};

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(Guid([0xeb; 16])).unwrap(),
        array_name: PoolName::new("demo").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![MemberMeta::new_data(
            ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x5a; 16])).unwrap(),
            ferraid_core::parity::DataSlot::new(0).unwrap(),
            MemberState::Ok,
            1 << 20,
            None,
        )],
    };
    let empty_paths = BTreeMap::new();

    let missing_txt = format_offline_pool(&OfflinePoolView {
        array_guid: meta.array_guid.as_guid(),
        meta: &meta,
        seqno: 1,
        locality: PoolLocality::Local,
        daemon: "stopped",
        config_redundancy_warning: None,
        member_paths: &empty_paths,
        style: RenderStyle::PLAIN,
    });
    assert!(missing_txt.is_ascii() && !missing_txt.contains('\x1b'));
    assert!(missing_txt.contains("(device not found)"));

    let row = PoolSummary {
        name: "demo".into(),
        guid: Guid([
            0xeb, 0xbb, 0xdd, 0x76, 0x45, 0xbd, 0x48, 0xc2, 0xba, 0x9d, 0x59, 0x81, 0xdf, 0x8c,
            0x76, 0xc7,
        ]),
        status: "stopped".into(),
        locality: "local".into(),
        health_kind: PoolHealthBadge::Ok,
        health: "clean".into(),
        scheme: "gf28-pq (3D+2P)".into(),
        config_placement: "on_disk".into(),
        disks: "5 configured".into(),
        note: "ferraid up demo".into(),
        exit_code: ExitClass::Ok,
        live: None,
    };
    let table = format_pools_table(&[row], RenderStyle::PLAIN);
    assert!(table.is_ascii() && !table.contains('\x1b'));
    assert!(
        table.contains("ebbbdd7645bd"),
        "POOLS table must show 12-hex short_hex GUID:\n{table}"
    );
    assert!(
        !table.contains("ebbb...76c7"),
        "POOLS table must not use short_ellipsis GUID:\n{table}"
    );
}

#[test]
fn format_status_renders_persisted_last_sweep_summary_when_present() {
    use ferraid_proto::status::LastSweepSummary;

    let mut info = wrap_info(base_status());
    info.last_sweep = Some(LastSweepSummary {
        op: OpKind::Scrub,
        finished_at_unix_ms: 1_750_000_000_000,
        duration_ms: 9_500,
        clean_bytes: 128 << 20,
        mismatched_bytes: 0,
        repaired_parity: 2,
        repaired_bytes: 512 << 10,
        terminal: JobTerminalState::Succeeded,
    });
    let (plain, outcome) =
        format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    assert_eq!(outcome, StatusOutcome::Healthy);
    assert!(
        plain.contains("last-sweep: scrub [OK] ok (clean 128.0 MiB, 2 repaired / 512.0 KiB, 9.5s)  finished_unix=1750000000"),
        "expected last-sweep line in status:\n{plain}"
    );

    info.last_sweep = Some(LastSweepSummary {
        op: OpKind::Verify,
        finished_at_unix_ms: 1_750_000_123_000,
        duration_ms: 4_000,
        clean_bytes: 60 << 20,
        mismatched_bytes: 4096,
        repaired_parity: 0,
        repaired_bytes: 0,
        terminal: JobTerminalState::Succeeded,
    });
    let (plain_v, _) = format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    assert!(
        plain_v.contains("last-sweep: verify [WARN] 4.0 KiB mismatched (clean 60.0 MiB, 4.0s)  finished_unix=1750000123"),
        "expected verify last-sweep line in status:\n{plain_v}"
    );
}

#[test]
fn progress_reporter_plain_and_non_tty_emit_ascii_newlines_without_cr_or_unicode() {
    let p0 = Progress {
        kind: OpKind::Verify,
        unit: OpUnit::Bytes,
        cursor: 0,
        total: 100 << 20,
        done: false,
    };
    let p1 = Progress {
        kind: OpKind::Verify,
        unit: OpUnit::Bytes,
        cursor: 50 << 20,
        total: 100 << 20,
        done: false,
    };

    for (style, is_tty) in [(RenderStyle::FANCY, false), (RenderStyle::PLAIN, true)] {
        let mut rep = ProgressReporter::with_style_and_tty("verify", 1, style, is_tty);
        let first = rep.format_update(p0).expect("first update emitted");
        assert!(first.is_ascii(), "expected ASCII: {first:?}");
        assert!(!first.contains('\r'), "unexpected CR: {first:?}");
        assert!(!first.contains('\x1b'), "unexpected ANSI: {first:?}");
        assert!(!first.contains('░') && !first.contains('█') && !first.contains('▓'));
        assert!(first.ends_with('\n'), "expected newline: {first:?}");
        assert!(
            rep.format_update(p0).is_none(),
            "duplicate (cursor, total) must be suppressed in plain/non-TTY mode"
        );
        let second = rep.format_update(p1).expect("changed progress emitted");
        assert!(second.contains("50%"), "got: {second:?}");
        assert!(second.ends_with('\n'));
    }

    let mut tty_rep = ProgressReporter::with_style_and_tty("verify", 1, RenderStyle::FANCY, true);
    let interactive = tty_rep.format_update(p1).expect("tty update emitted");
    assert!(
        interactive.starts_with("\r\x1b[K"),
        "expected interactive CR+EL prefix: {interactive:?}"
    );
}

#[test]
fn format_event_kind_and_rebuild_render_member_display_and_legacy_json() {
    let guid = Guid([
        0x56, 0xbd, 0x78, 0x2a, 0x40, 0x8e, 0x49, 0x31, 0xb1, 0x7d, 0x59, 0x2d, 0xe9, 0x3f, 0xf8,
        0x43,
    ]);
    let short = guid.short_hex().to_string();
    assert_eq!(short, "56bd782a408e");

    assert_eq!(
        format_event_kind(&EventKind::DiskFailed {
            disk: "data-1".into(),
            guid: Some(guid),
            reason: FailureReason::IoError,
            error: Some("EIO".into()),
        }),
        "data-1 (56bd782a408e) failed (io_error): EIO"
    );
    assert_eq!(
        format_event_kind(&EventKind::FailurePersisted {
            disk: "data-1".into(),
            guid: Some(guid),
            seqno: 7,
        }),
        "persisted failure of data-1 (56bd782a408e) to config (seqno 7)"
    );
    assert_eq!(
        format_event_kind(&EventKind::IntentDegraded {
            disk: "parity-0".into(),
            guid: Some(guid),
            detail: "ENOSPC".into(),
        }),
        "intent degraded on parity-0 (56bd782a408e): ENOSPC"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobStarted {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
        }),
        "rebuild data disk: data-1 (56bd782a408e) started"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobPaused {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
        }),
        "rebuild data disk: data-1 (56bd782a408e) paused"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobResumed {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
        }),
        "rebuild data disk: data-1 (56bd782a408e) resumed"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobFinished {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
            error: None,
            aborted: false,
        }),
        "rebuild data disk: data-1 (56bd782a408e) completed"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobFinished {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
            error: None,
            aborted: true,
        }),
        "rebuild data disk: data-1 (56bd782a408e) cancelled"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobFinished {
            op: OpKind::Rebuild,
            disk: Some("data-1".into()),
            guid: Some(guid),
            error: Some("boom".into()),
            aborted: false,
        }),
        "rebuild data disk: data-1 (56bd782a408e) failed: boom"
    );

    // Backwards-compatible legacy JSON without optional disk/guid fields.
    let legacy_started: EventKind =
        serde_json::from_str(r#"{"type":"job_started","op":"scrub"}"#).unwrap();
    assert_eq!(format_event_kind(&legacy_started), "scrub parity started");
    let legacy_failed: EventKind = serde_json::from_str(
        r#"{"type":"disk_failed","disk":"data-0","reason":"admin_fail","error":null}"#,
    )
    .unwrap();
    assert_eq!(
        format_event_kind(&legacy_failed),
        "data-0 failed (admin_fail)"
    );

    // RECENT OPS rebuild line and DISKS error note include `<label> (<12-hex>)`.
    let mut st = base_status();
    st.members[0].guid = guid;
    st.members[0].metrics.last_error = Some(ferraid_core::disk::metrics::CoreDiskError {
        op: ferraid_core::disk::metrics::IoOpKind::Read,
        offset: 4096,
        errno: Some(5),
        class: ferraid_core::disk::metrics::DevErrorClass::Transient,
    });
    st.recent_jobs = vec![CompletedJob {
        boot_id: 1,
        job_id: 9,
        outcome: JobOutcome::Rebuild {
            disk: "data-1".into(),
            guid: Some(guid),
            dev_path: "/dev/spare".into(),
            report: ferraid_core::array::DataRebuildReport {
                target: DiskRef::Data(1),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Bytes,
                    cursor: 1024,
                    total: 1024,
                    done: true,
                },
                read_errors: 0,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 100,
        finished_at_unix_ms: 0,
    }];
    let info = wrap_info(st);
    let (plain, _) = format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    assert!(
        plain.contains("rebuild data disk   data-1 (56bd782a408e) onto /dev/spare"),
        "expected member display in RECENT OPS:\n{plain}"
    );
    assert!(
        plain.contains("`- data-0 (56bd782a408e): last error read @ 4.0 KiB"),
        "expected member display in DISKS error note:\n{plain}"
    );
}

#[test]
fn format_status_renders_clearing_clearing_failed_withheld_volumes_and_clear_job() {
    use ferraid_core::array::ClearReport;
    use ferraid_core::meta::MemberState;
    use ferraid_proto::status::LiveJobSnapshot;

    let mut st = base_status();
    let mut d1 = st.members[0].clone();
    d1.slot = 1;
    d1.dref = DiskRef::Data(1);
    d1.guid = Guid([0x03; 16]);
    d1.state = MemberState::Clearing;
    d1.health = DiskHealth::ClearingFailed;
    st.members[0].state = MemberState::Clearing;
    st.members[0].health = DiskHealth::Clearing;
    st.members.insert(1, d1);
    st.ops = vec![OpProgress {
        boot_id: 1,
        job_id: 4,
        snapshot: LiveJobSnapshot::Clear(ClearReport {
            progress: Progress {
                kind: OpKind::Clear,
                unit: OpUnit::Bytes,
                cursor: 512 << 20,
                total: 1 << 30,
                done: false,
            },
            active_disks: 1,
            promoted_disks: 0,
            failed_disks: 1,
        }),
        elapsed_ms: 4_000,
        rate: Default::default(),
        paused: false,
        cancellable: false,
    }];
    st.recent_jobs = vec![CompletedJob {
        boot_id: 1,
        job_id: 3,
        outcome: JobOutcome::Clear {
            disks: "data-2".into(),
            report: ClearReport {
                progress: Progress {
                    kind: OpKind::Clear,
                    unit: OpUnit::Bytes,
                    cursor: 1 << 30,
                    total: 1 << 30,
                    done: true,
                },
                active_disks: 0,
                promoted_disks: 1,
                failed_disks: 0,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 1_500,
        finished_at_unix_ms: 0,
    }];

    let mut info = wrap_info(st);
    info.vdevs.clear();
    let (plain, outcome) =
        format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    assert_eq!(outcome, StatusOutcome::NeedsAttention);
    assert!(plain.contains("clearing 50%"), "got:\n{plain}");
    assert!(plain.contains("clearing-failed"), "got:\n{plain}");
    assert!(
        plain.contains("failed during online clearing"),
        "expected ClearingFailed warning:\n{plain}"
    );
    assert!(
        plain.contains("withheld from ublk until clearing completes: data-0, data-1"),
        "expected withheld clearing volume note:\n{plain}"
    );
    assert!(
        plain.contains("clear new disk      data-2 -- ok: 1.0 GiB (1 promoted) in 1.5s"),
        "expected completed clear line:\n{plain}"
    );
}

#[test]
fn format_status_attributes_parity_sync_progress_only_to_active_targets() {
    use ferraid_core::array::ParitySyncReport;
    use ferraid_core::meta::MemberState;
    use ferraid_proto::status::LiveJobSnapshot;

    let mut st = base_status();
    let guid = Guid([0x44; 16]);
    let mut p1 = st.members[1].clone();
    p1.slot = 1;
    p1.dref = DiskRef::Parity(1);
    p1.guid = Guid([0x45; 16]);
    p1.dev_path = "/dev/sdc".into();
    st.members[1].state = MemberState::Syncing;
    st.members[1].health = DiskHealth::Syncing;
    p1.state = MemberState::Syncing;
    p1.health = DiskHealth::Syncing;
    st.members.push(p1);
    st.ops = vec![OpProgress {
        boot_id: 1,
        job_id: 7,
        snapshot: LiveJobSnapshot::SyncParity(ParitySyncReport {
            progress: Progress {
                kind: OpKind::SyncParity,
                unit: OpUnit::Bytes,
                cursor: 42,
                total: 100,
                done: false,
            },
            read_errors: 0,
            active_disks: 1,
            promoted_disks: 0,
            failed_disks: 0,
            active_slot_mask: 1 << 0,
        }),
        elapsed_ms: 2_000,
        rate: Default::default(),
        paused: false,
        cancellable: true,
    }];
    st.recent_jobs = vec![CompletedJob {
        boot_id: 1,
        job_id: 6,
        outcome: JobOutcome::SyncParity {
            disks: "parity-0".into(),
            guid: Some(guid),
            dev_path: Some("/dev/parity-spare".into()),
            report: ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 1024,
                    total: 1024,
                    done: true,
                },
                read_errors: 0,
                active_disks: 0,
                promoted_disks: 1,
                failed_disks: 0,
                active_slot_mask: 0,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 100,
        finished_at_unix_ms: 0,
    }];

    let info = wrap_info(st);
    let (plain, _) = format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
    let p0_line = plain
        .lines()
        .find(|l| l.contains("parity-0") && l.contains("parity-P"))
        .expect("parity-0 row must render");
    let p1_line = plain
        .lines()
        .find(|l| l.contains("parity-1") && l.contains("parity-Q"))
        .expect("parity-1 row must render");
    assert!(
        p0_line.contains("syncing 42%"),
        "active parity-0 must show 42%:\n{p0_line}"
    );
    assert!(
        p1_line.contains("syncing (queued)") && !p1_line.contains("42%"),
        "queued parity-1 must show syncing (queued) without 42%:\n{p1_line}"
    );
    assert!(
        plain.contains("parity-0 (444444444444) onto /dev/parity-spare"),
        "completed parity replacement sync must display member and dev_path:\n{plain}"
    );
}

#[test]
fn format_status_covers_last_sweep_attention_jobs_rebuild_pct_and_queued_sync() {
    use ferraid_core::array::{ClearReport, DataRebuildReport, ParitySyncReport};
    use ferraid_proto::status::{LastSweepSummary, LiveJobSnapshot};

    let sock = Path::new("/run/ferraid/s");

    // 1. All remaining last-sweep summary arms: Failed, Cancelled, Interrupted, clean Verify,
    //    clean Scrub, and Scrub with repaired_parity > 0 && repaired_bytes == 0.
    let sweep_cases = [
        (
            LastSweepSummary {
                op: OpKind::Scrub,
                finished_at_unix_ms: 1_750_000_001_000,
                duration_ms: 2_000,
                clean_bytes: 0,
                mismatched_bytes: 0,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: JobTerminalState::Failed {
                    message: "disk EIO".into(),
                },
            },
            "last-sweep: scrub [FAIL] failed (disk EIO)  finished_unix=1750000001",
        ),
        (
            LastSweepSummary {
                op: OpKind::Verify,
                finished_at_unix_ms: 1_750_000_002_000,
                duration_ms: 3_000,
                clean_bytes: 4096,
                mismatched_bytes: 0,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: JobTerminalState::Cancelled,
            },
            "last-sweep: verify [WARN] cancelled (clean 4.0 KiB, 3.0s)  finished_unix=1750000002",
        ),
        (
            LastSweepSummary {
                op: OpKind::Scrub,
                finished_at_unix_ms: 1_750_000_003_000,
                duration_ms: 1_000,
                clean_bytes: 8192,
                mismatched_bytes: 0,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: JobTerminalState::Interrupted,
            },
            "last-sweep: scrub [WARN] interrupted (clean 8.0 KiB, 1.0s)  finished_unix=1750000003",
        ),
        (
            LastSweepSummary {
                op: OpKind::Verify,
                finished_at_unix_ms: 1_750_000_004_000,
                duration_ms: 5_000,
                clean_bytes: 16384,
                mismatched_bytes: 0,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: JobTerminalState::Succeeded,
            },
            "last-sweep: verify [OK] ok (clean 16.0 KiB, 0 mismatches, 5.0s)  finished_unix=1750000004",
        ),
        (
            LastSweepSummary {
                op: OpKind::Scrub,
                finished_at_unix_ms: 1_750_000_005_000,
                duration_ms: 6_000,
                clean_bytes: 32768,
                mismatched_bytes: 0,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: JobTerminalState::Succeeded,
            },
            "last-sweep: scrub [OK] ok (clean 32.0 KiB, 0 repaired, 6.0s)  finished_unix=1750000005",
        ),
        (
            LastSweepSummary {
                op: OpKind::Scrub,
                finished_at_unix_ms: 1_750_000_006_000,
                duration_ms: 7_000,
                clean_bytes: 32768,
                mismatched_bytes: 0,
                repaired_parity: 3,
                repaired_bytes: 0,
                terminal: JobTerminalState::Succeeded,
            },
            "last-sweep: scrub [OK] ok (clean 32.0 KiB, 3 repaired, 7.0s)  finished_unix=1750000006",
        ),
    ];
    for (sw, expected) in sweep_cases {
        let mut info = wrap_info(base_status());
        info.last_sweep = Some(sw);
        let (out, _) = format_status_styled(&info, sock, RenderStyle::PLAIN);
        assert!(out.contains(expected), "missing {expected:?} in:\n{out}");
    }

    // 2. Attention jobs for SyncParity (failed_disks > 0 and read_errors > 0) and Clear
    //    (failed_disks > 0), plus Failed with AbsentOnBoot, Rebuilding %, and Syncing queued
    //    behind Rebuild.
    let mut st = base_status();
    st.members[0].health = DiskHealth::Rebuilding;
    st.members[1].health = DiskHealth::Syncing;
    st.members[1].state = MemberState::Syncing;
    let mut absent_d = st.members[0].clone();
    absent_d.slot = 1;
    absent_d.dref = DiskRef::Data(1);
    absent_d.guid = Guid([0x91; 16]);
    absent_d.health = DiskHealth::Failed;
    absent_d.failure_reason = Some(FailureReason::AbsentOnBoot);
    st.members.push(absent_d);
    st.ops = vec![OpProgress {
        boot_id: 1,
        job_id: 1,
        snapshot: LiveJobSnapshot::Rebuild(DataRebuildReport {
            target: DiskRef::Data(0),
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Bytes,
                cursor: 37,
                total: 100,
                done: false,
            },
            read_errors: 0,
        }),
        elapsed_ms: 1_000,
        rate: Default::default(),
        paused: true,
        cancellable: true,
    }];
    st.recent_jobs = vec![
        CompletedJob {
            boot_id: 1,
            job_id: 10,
            outcome: JobOutcome::SyncParity {
                disks: "parity-0".into(),
                guid: None,
                dev_path: None,
                report: ParitySyncReport {
                    progress: Progress {
                        kind: OpKind::SyncParity,
                        unit: OpUnit::Bytes,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    read_errors: 0,
                    active_disks: 0,
                    promoted_disks: 0,
                    failed_disks: 2,
                    active_slot_mask: 0,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 100,
            finished_at_unix_ms: 0,
        },
        CompletedJob {
            boot_id: 1,
            job_id: 11,
            outcome: JobOutcome::Clear {
                disks: "data-2".into(),
                report: ClearReport {
                    progress: Progress {
                        kind: OpKind::Clear,
                        unit: OpUnit::Bytes,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    active_disks: 0,
                    promoted_disks: 0,
                    failed_disks: 1,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 100,
            finished_at_unix_ms: 0,
        },
    ];
    let info = wrap_info(st);
    let (plain, outcome) = format_status_styled(&info, sock, RenderStyle::PLAIN);
    assert_eq!(outcome, StatusOutcome::NeedsAttention);
    for needle in [
        "rebuilding 37% (paused)",
        "syncing (queued)",
        "failed (absent)",
        "last sync parity left 2 parity disk(s) failed during sync",
        "last clear new disk left 1 disk(s) failed during clearing",
    ] {
        assert!(plain.contains(needle), "missing {needle:?} in:\n{plain}");
    }

    // SyncParity with read_errors > 0 and zero failed_disks.
    let mut st2 = base_status();
    st2.members[1].health = DiskHealth::Syncing;
    st2.recent_jobs = vec![CompletedJob {
        boot_id: 1,
        job_id: 12,
        outcome: JobOutcome::SyncParity {
            disks: "parity-0".into(),
            guid: None,
            dev_path: None,
            report: ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 10,
                    total: 10,
                    done: true,
                },
                read_errors: 4,
                active_disks: 0,
                promoted_disks: 1,
                failed_disks: 0,
                active_slot_mask: 0,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 100,
        finished_at_unix_ms: 0,
    }];
    let (plain2, out2) = format_status_styled(&wrap_info(st2), sock, RenderStyle::PLAIN);
    assert_eq!(out2, StatusOutcome::NeedsAttention);
    assert!(
        plain2.contains("last sync parity encountered 4 survivor read error(s)"),
        "got:\n{plain2}"
    );

    // Call render_status directly once to cover stdout wrapper.
    let ok_info = wrap_info(base_status());
    assert_eq!(
        render_status(&ok_info, sock, RenderStyle::PLAIN),
        StatusOutcome::Healthy
    );
}

#[test]
fn format_event_kind_covers_absent_pause_resume_stop_and_worker_recovered() {
    assert_eq!(
        format_event_kind(&EventKind::DiskFailed {
            disk: "data-0".into(),
            guid: None,
            reason: FailureReason::AbsentOnBoot,
            error: None,
        }),
        "data-0 failed (absent_on_boot)"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobPaused {
            op: OpKind::Scrub,
            disk: None,
            guid: None,
        }),
        "scrub parity paused"
    );
    assert_eq!(
        format_event_kind(&EventKind::JobResumed {
            op: OpKind::Scrub,
            disk: None,
            guid: None,
        }),
        "scrub parity resumed"
    );
    assert_eq!(
        format_event_kind(&EventKind::StopPhase {
            phase: ferraid_proto::status::StopPhaseKind::DrainingUblk,
            detail: String::new(),
        }),
        "stop phase: draining ublk"
    );
    assert_eq!(
        format_event_kind(&EventKind::StopPhase {
            phase: ferraid_proto::status::StopPhaseKind::DrainingUblk,
            detail: "2 vdevs".into(),
        }),
        "stop phase draining ublk: 2 vdevs"
    );
    assert_eq!(
        format_event_kind(&EventKind::StopFailed {
            error: "EBUSY".into(),
        }),
        "stop failed: EBUSY"
    );
    assert_eq!(
        format_event_kind(&EventKind::WorkerRecovered {
            reattached_vdevs: 3,
        }),
        "worker recovered via UBLK_F_USER_RECOVERY (3 vdev(s))"
    );
}

#[test]
fn views_cover_run_badge_all_plan_impacts_and_clearing_syncing_offline_states() {
    use ferraid_control::control::errors::ExitClass;
    use ferraid_core::meta::{DEFAULT_IO_ALIGN, PoolGuid, PoolName};

    let run_row = PoolSummary {
        name: "busy".into(),
        guid: Guid([0xaa; 16]),
        status: "online".into(),
        locality: "local".into(),
        health_kind: PoolHealthBadge::Run,
        health: "rebuilding".into(),
        scheme: "gf28-p (1D+1P)".into(),
        config_placement: "on_disk".into(),
        disks: "2/2 ok".into(),
        note: "rebuild 50% (pid 9)".into(),
        exit_code: ExitClass::Attention,
        live: None,
    };
    let tbl = format_pools_table(&[run_row], RenderStyle::PLAIN);
    assert!(tbl.contains("[RUN] rebuilding"), "got:\n{tbl}");

    let plan = ActionPlan {
        summary: "multi impact plan".into(),
        config_seqno: 4,
        target_fingerprint: "abcdef0123456789".into(),
        impacts: vec![
            PlanImpact::DestroysData {
                device: "/dev/sda".into(),
                detail: "wipe".into(),
            },
            PlanImpact::ForeignSignature {
                device: "/dev/sdb".into(),
                signature: "ext4".into(),
            },
            PlanImpact::AdoptsExistingData {
                device: "/dev/sdc".into(),
                fstype: Some("xfs".into()),
            },
            PlanImpact::MountedVdev {
                vdev: "data-0".into(),
                mounts: vec![VdevMount {
                    mountpoint: "/mnt/data".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
            },
            PlanImpact::OnlineParitySync {
                parity_disks: 1,
                bytes: 4 << 30,
            },
            PlanImpact::DegradesRedundancy {
                remaining_fault_tolerance: 0,
            },
            PlanImpact::SingleConfigCopyWarning { parity_count: 2 },
        ],
        required_confirmations: ConfirmFlags {
            adopt: false,
            force: true,
            allow_parity_invalidation: false,
            confirm_pool: Some("busy".into()),
        },
    };
    let plan_txt = format_action_plan(&plan, RenderStyle::PLAIN);
    for needle in [
        "DestroysData: /dev/sda -- wipe",
        "ForeignSignature: /dev/sdb carries ext4",
        "AdoptsExistingData: /dev/sdc (xfs, read-only adoption)",
        "MountedVdev: data-0 mounted at /mnt/data",
        "OnlineParitySync: syncs 1 new parity disk(s) online (4.0 GiB)",
        "DegradesRedundancy: remaining fault tolerance = 0",
        "SingleConfigCopyWarning: host-only pool with P=2",
        "--force --confirm-pool busy",
    ] {
        assert!(
            plan_txt.contains(needle),
            "missing {needle:?} in:\n{plan_txt}"
        );
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(Guid([0xbb; 16])).unwrap(),
        array_name: PoolName::new("transition").unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                ferraid_core::parity::DataSlot::new(0).unwrap(),
                MemberState::Clearing,
                1 << 20,
                None,
            ),
            MemberMeta::new_parity(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                ferraid_core::parity::ParityKind::P,
                MemberState::Syncing,
                1 << 20,
                0,
                None,
                None,
            ),
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([3; 16])).unwrap(),
                ferraid_core::parity::DataSlot::new(1).unwrap(),
                MemberState::Failed,
                1 << 20,
                None,
            ),
        ],
    };
    let paths = BTreeMap::new();
    let off = format_offline_pool(&OfflinePoolView {
        array_guid: meta.array_guid.as_guid(),
        meta: &meta,
        seqno: 2,
        locality: PoolLocality::Local,
        daemon: "stopped",
        config_redundancy_warning: None,
        member_paths: &paths,
        style: RenderStyle::PLAIN,
    });
    assert!(off.contains("data-0 [data] clearing"), "got:\n{off}");
    assert!(off.contains("parity-0 [parity] syncing"), "got:\n{off}");
    assert!(off.contains("data-1 [data] failed"), "got:\n{off}");
}
