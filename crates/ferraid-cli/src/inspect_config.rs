//! Lockless read-only inspection of A/B [`ConfigPage`] replicas
//! (`ferraid inspect-config <TARGET>`).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;

use ferraid_core::format::config_page::{CommitPhase, DecodedConfigPage, SlotInspectStatus};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole};
use ferraid_datapath::disk::config_inspect::{
    inspect_config_location, resolve_config_replica_locations,
};
use ferraid_datapath::disk::host_config::CONFIG_IMG_FILENAME;

use crate::cli::{role_str, state_str};
use crate::output::CommandOutcome;
use crate::render::{RenderStyle, human_bytes};

/// Structured output for `ferraid inspect-config` (backing `--json` and human
/// rendering).
#[derive(Debug, Clone, Serialize)]
pub struct InspectConfigOutput {
    pub target: String,
    pub replicas: Vec<InspectedReplica>,
}

/// Staleness annotation attached to a retired on-disk replica whose
/// `part_uuid` is absent from the pool's highest-`(seqno, epoch)` active
/// `ArrayMeta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplicaStaleStatus {
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replica_seqno: Option<u64>,
    pub active_seqno: u64,
}

/// One inspected 8 KiB `ConfigPage` container (`config.img`, raw partition, or
/// auto-sliced GPT Partition 2).
#[derive(Debug, Clone, Serialize)]
pub struct InspectedReplica {
    pub path: String,
    pub source_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_guid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part_uuid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_offset_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slice_len_bytes: Option<u64>,
    pub device_len_bytes: u64,
    pub active_slot: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stale: Option<ReplicaStaleStatus>,
    pub slots: [InspectedSlot; 2],
}

/// Status and payload details of Slot A (Page 0) or Slot B (Page 1).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum InspectedSlotDetail {
    OutOfRange { error: String },
    Blank,
    ChecksumMismatch { error: &'static str },
    Invalid { error: String },
    Valid(DecodedConfigPage),
}

/// Structured status of Slot A (Page 0) or Slot B (Page 1).
#[derive(Debug, Clone, Serialize)]
pub struct InspectedSlot {
    pub slot: &'static str,
    pub offset_bytes: u64,
    #[serde(flatten)]
    pub detail: InspectedSlotDetail,
}

fn slot_label(idx: usize) -> &'static str {
    if idx == 0 { "A" } else { "B" }
}

fn phase_str(phase: CommitPhase) -> &'static str {
    match phase {
        CommitPhase::Tentative => "tentative",
        CommitPhase::Committed => "committed",
    }
}

fn build_slot(idx: usize, st: SlotInspectStatus) -> InspectedSlot {
    let detail = match st {
        SlotInspectStatus::OutOfRange => InspectedSlotDetail::OutOfRange {
            error: format!(
                "backing container smaller than {} bytes",
                (idx + 1) * PAGE_SIZE
            ),
        },
        SlotInspectStatus::Blank => InspectedSlotDetail::Blank,
        SlotInspectStatus::ChecksumMismatch => InspectedSlotDetail::ChecksumMismatch {
            error: "XXH3-128 SealedPage trailer mismatch (corrupt or torn write)",
        },
        SlotInspectStatus::Invalid { reason } => InspectedSlotDetail::Invalid { error: reason },
        SlotInspectStatus::Valid(d) => InspectedSlotDetail::Valid(d),
    };
    InspectedSlot {
        slot: slot_label(idx),
        offset_bytes: (idx * PAGE_SIZE) as u64,
        detail,
    }
}

fn is_direct_path_target(target: &str) -> bool {
    let path_shaped = target.contains('/')
        || target == "."
        || target == ".."
        || target.ends_with(".img")
        || target == CONFIG_IMG_FILENAME;
    path_shaped && Path::new(target).exists()
}

fn active_decoded_page(rep: &InspectedReplica) -> Option<&DecodedConfigPage> {
    if let Some(active) = rep.active_slot.as_deref()
        && let Some(slot) = rep.slots.iter().find(|s| s.slot == active)
        && let InspectedSlotDetail::Valid(d) = &slot.detail
    {
        return Some(d);
    }
    rep.slots
        .iter()
        .filter_map(|s| match &s.detail {
            InspectedSlotDetail::Valid(d) => Some(d),
            _ => None,
        })
        .max_by_key(|d| (d.phase, d.seqno, d.epoch))
}

fn annotate_retired_replicas(replicas: &mut [InspectedReplica]) {
    let Some(best_page) = replicas
        .iter()
        .filter_map(active_decoded_page)
        .max_by_key(|d| (d.phase, d.seqno, d.epoch))
        .cloned()
    else {
        return;
    };

    let active_meta_uuids: BTreeSet<Guid> = best_page
        .meta
        .members
        .iter()
        .filter_map(|m| m.meta_part_uuid.map(|u| u.as_guid()))
        .collect();

    for rep in replicas.iter_mut() {
        let Some(ref part_uuid_str) = rep.part_uuid else {
            continue;
        };
        let is_active_member = Guid::parse(part_uuid_str)
            .ok()
            .is_some_and(|g| active_meta_uuids.contains(&g));
        if !is_active_member {
            let replica_seqno = active_decoded_page(rep).map(|d| d.seqno);
            rep.stale = Some(ReplicaStaleStatus {
                reason: "not_in_active_config".to_string(),
                replica_seqno,
                active_seqno: best_page.seqno,
            });
        }
    }
}

/// Inspect A/B `ConfigPage` state on `target` (path or pool selector) and
/// build the full [`InspectConfigOutput`]. Strictly read-only, zero `LOCK_EX`.
pub fn inspect_config_target(
    target: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<InspectConfigOutput> {
    let trimmed = target.trim();
    let direct_path = is_direct_path_target(trimmed);
    let locs = resolve_config_replica_locations(trimmed, devices, scan_dir, host_config_dirs)?;

    let mut replicas = Vec::with_capacity(locs.len());
    for loc in &locs {
        let report = inspect_config_location(loc)?;
        let [s0, s1] = report.slots;
        replicas.push(InspectedReplica {
            path: loc.path.display().to_string(),
            source_kind: loc.kind.as_str().to_string(),
            disk_guid: loc.disk_guid.clone(),
            part_uuid: loc.part_uuid.map(|g| g.to_string()),
            slice_offset_bytes: loc.slice_offset,
            slice_len_bytes: loc.slice_len,
            device_len_bytes: report.device_len_bytes,
            active_slot: report.active_slot.map(|i| slot_label(i).to_string()),
            stale: None,
            slots: [build_slot(0, s0), build_slot(1, s1)],
        });
    }

    if !direct_path && replicas.len() > 1 {
        annotate_retired_replicas(&mut replicas);
    }

    Ok(InspectConfigOutput {
        target: trimmed.to_string(),
        replicas,
    })
}

fn format_array_meta(out: &mut String, meta: &ArrayMeta, style: RenderStyle) {
    let _ = writeln!(
        out,
        "    pool: {} (guid {})",
        style.bold(&meta.array_name),
        meta.array_guid
    );
    let _ = writeln!(
        out,
        "    format_version: {}   placement: {}   granule: {}   region: {}",
        meta.format_version,
        meta.config_placement,
        human_bytes(meta.granule_size),
        human_bytes(meta.region_size)
    );
    if !meta.lineage.is_empty() {
        let lin: Vec<String> = meta
            .lineage
            .iter()
            .map(|l| format!("{}@{}", l.seqno, l.blob_hash.short_hex()))
            .collect();
        let _ = writeln!(out, "    lineage: {}", lin.join(" -> "));
    }
    let _ = writeln!(out, "    members ({}):", meta.members.len());
    for m in &meta.members {
        let epoch_s = if m.role() == MemberRole::Parity {
            format!(" parity_epoch={}", m.parity_epoch())
        } else {
            String::new()
        };
        let meta_s = match m.meta_part_uuid {
            Some(mpu) => format!(" meta_part_uuid={mpu}"),
            None => " has_config=false".to_string(),
        };
        let intent_s = match m.intent_part_uuid() {
            Some(ipu) => format!(" intent_part_uuid={ipu}"),
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "      {} [{}] {} slot={} usable={} ({}) part_uuid={}{}{}{}",
            m.label(),
            role_str(m.role()),
            state_str(m.state),
            m.slot(),
            m.usable_bytes,
            human_bytes(m.usable_bytes),
            m.part_uuid,
            epoch_s,
            meta_s,
            intent_s
        );
    }
}

/// Format [`InspectConfigOutput`] cleanly for terminal display.
pub fn format_inspect_config(out_data: &InspectConfigOutput, style: RenderStyle) -> String {
    let mut out = String::new();
    let stale_count = out_data
        .replicas
        .iter()
        .filter(|r| r.stale.is_some())
        .count();
    let active_count = out_data.replicas.len().saturating_sub(stale_count);
    if stale_count > 0 {
        let _ = writeln!(
            out,
            "{} {} ({} active replica(s), {} retired/stale)",
            style.bold("CONFIG INSPECT"),
            out_data.target,
            active_count,
            stale_count
        );
    } else {
        let _ = writeln!(
            out,
            "{} {} ({} replica(s))",
            style.bold("CONFIG INSPECT"),
            out_data.target,
            out_data.replicas.len()
        );
    }

    for (idx, rep) in out_data.replicas.iter().enumerate() {
        if idx > 0 {
            let _ = writeln!(out);
        }
        let active_disp = rep.active_slot.as_deref().unwrap_or("none");
        let stale_tag = match &rep.stale {
            Some(st) => {
                let detail = match st.replica_seqno {
                    Some(rs) => format!(
                        "[STALE: seqno={rs}, not in active seqno={} config]",
                        st.active_seqno
                    ),
                    None => format!(
                        "[STALE: no valid slot, not in active seqno={} config]",
                        st.active_seqno
                    ),
                };
                format!("  {}", style.amber(&detail))
            }
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "replica {} [{}] ({} bytes)  active_slot={}{stale_tag}",
            style.bold(&rep.path),
            rep.source_kind,
            rep.device_len_bytes,
            active_disp
        );
        if let (Some(off), Some(len)) = (rep.slice_offset_bytes, rep.slice_len_bytes) {
            let puuid = rep.part_uuid.as_deref().unwrap_or("unknown");
            let _ = writeln!(
                out,
                "  gpt_p2: offset={} len={} part_uuid={puuid}",
                off, len
            );
        }

        let mut decoded_meta: Option<(&'static str, &ArrayMeta)> = None;
        for slot in &rep.slots {
            let is_active = rep.active_slot.as_deref() == Some(slot.slot);
            let status_tag = match &slot.detail {
                InspectedSlotDetail::Valid(_) if is_active => style.green("VALID (ACTIVE)"),
                InspectedSlotDetail::Valid(_) => style.cyan("VALID"),
                InspectedSlotDetail::Blank => style.dim("BLANK"),
                InspectedSlotDetail::ChecksumMismatch { .. } => style.red("CHECKSUM_MISMATCH"),
                InspectedSlotDetail::Invalid { .. } => style.red("INVALID"),
                InspectedSlotDetail::OutOfRange { .. } => style.amber("OUT_OF_RANGE"),
            };
            let _ = writeln!(
                out,
                "  Slot {} (offset {}): {}",
                slot.slot, slot.offset_bytes, status_tag
            );
            match &slot.detail {
                InspectedSlotDetail::OutOfRange { error }
                | InspectedSlotDetail::Invalid { error } => {
                    let _ = writeln!(out, "    error: {error}");
                }
                InspectedSlotDetail::ChecksumMismatch { error } => {
                    let _ = writeln!(out, "    error: {error}");
                }
                InspectedSlotDetail::Blank => {}
                InspectedSlotDetail::Valid(d) => {
                    let ph = phase_str(d.phase);
                    let _ = writeln!(
                        out,
                        "    seqno={} epoch={} phase={ph} payload_hash={} parent_hash={}",
                        d.seqno, d.epoch, d.payload_hash, d.parent_hash
                    );
                    if is_active || decoded_meta.is_none() {
                        decoded_meta = Some((slot.slot, &d.meta));
                    }
                }
            }
        }
        if let Some((slot_name, meta)) = decoded_meta {
            let _ = writeln!(out, "  decoded ArrayMeta (from Slot {slot_name}):");
            format_array_meta(&mut out, meta, style);
        }
    }
    out
}

/// CLI entrypoint for `ferraid inspect-config <TARGET>`.
pub fn cmd_inspect_config(
    target: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    style: RenderStyle,
) -> Result<CommandOutcome> {
    let report = inspect_config_target(target, devices, scan_dir, host_config_dirs)?;
    let human = format_inspect_config(&report, style);
    CommandOutcome::ok(human, &report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{make_disk, tempdir};
    use ferraid_control::admin::pool_admin;
    use ferraid_control::admin::pool_create::{
        CreateOptions, DataInitMode, format_pool_with_options,
    };
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    use ferraid_core::meta::{ConfigPlacement, Guid};
    use ferraid_datapath::disk::host_config::{
        CONFIG_IMG_BYTES, create_or_ensure_config_img, host_config_path,
    };
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;

    #[test]
    fn inspect_config_whole_disk_partition_and_config_img_human_and_json() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let host_dir_2 = dir.path().join("host2");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = format_pool_with_options(
            "inspectpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone(), host_dir_2],
                ..Default::default()
            },
        )
        .unwrap();

        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&run_dir).unwrap();
        // Bump seqno to 2 via offline rename so both Slot A and Slot B are populated!
        pool_admin::rename_pool_offline(
            "inspectpool",
            "inspected",
            &[d0.clone(), p0.clone()],
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();

        // 1. Whole GPT disk auto-slices Partition 2 (works while FileDev::open_locked is held!).
        let _lock = FileDev::open_locked(&d0).unwrap();
        let outcome = cmd_inspect_config(
            &d0.display().to_string(),
            &[],
            None,
            &[],
            RenderStyle::PLAIN,
        )
        .unwrap();
        let mut human_disk = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, false, &mut human_disk).unwrap(),
            0
        );
        let text = String::from_utf8(human_disk).unwrap();
        assert!(text.contains("gpt_meta_partition"), "got:\n{text}");
        assert!(text.contains("active_slot=A"), "got:\n{text}");
        assert!(text.contains("VALID (ACTIVE)"), "got:\n{text}");
        assert!(text.contains("seqno=2"), "got:\n{text}");
        assert!(text.contains("seqno=1"), "got:\n{text}");
        assert!(text.contains("pool: inspected"), "got:\n{text}");
        assert!(text.contains("placement: all"), "got:\n{text}");
        assert!(text.contains("data-0 [data]"), "got:\n{text}");
        assert!(text.contains("parity-0 [parity]"), "got:\n{text}");

        // 2. Direct Partition 2 slice file (1 MiB) + JSON output.
        let layout = find_member_gpt_layout(&d0).unwrap().unwrap();
        let p2_copy = dir.path().join("p2_raw.bin");
        {
            let mut p2_bytes = vec![0u8; layout.meta_len.unwrap() as usize];
            std::fs::File::open(&d0)
                .unwrap()
                .read_exact_at(&mut p2_bytes, layout.meta_start.unwrap())
                .unwrap();
            std::fs::write(&p2_copy, p2_bytes).unwrap();
        }
        let outcome_part = cmd_inspect_config(
            &p2_copy.display().to_string(),
            &[],
            None,
            &[],
            RenderStyle::PLAIN,
        )
        .unwrap();
        let mut json_part = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome_part, true, &mut json_part).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&json_part).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        let v = &env["data"];
        assert_eq!(v["replicas"][0]["source_kind"], "partition_or_raw");
        assert_eq!(v["replicas"][0]["active_slot"], "A");
        assert_eq!(v["replicas"][0]["slots"][0]["seqno"], 2);
        assert_eq!(v["replicas"][0]["slots"][1]["seqno"], 1);
        assert_eq!(v["replicas"][0]["slots"][0]["phase"], "committed");
        assert_eq!(
            v["replicas"][0]["slots"][0]["meta"]["array_name"],
            "inspected"
        );

        // 3. Direct host `config.img` file (must work WITHOUT flock contention!).
        let cfg_img = host_config_path(&host_dir.join(created.array_guid.to_hex()));
        let _host_lock = FileDev::open_locked(&cfg_img).unwrap();
        let outcome_img = cmd_inspect_config(
            &cfg_img.display().to_string(),
            &[],
            None,
            &[],
            RenderStyle::PLAIN,
        )
        .unwrap();
        let mut json_img = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome_img, true, &mut json_img).unwrap(),
            0
        );
        let env_img: serde_json::Value = serde_json::from_slice(&json_img).unwrap();
        assert_eq!(env_img["status"], "ok");
        assert_eq!(env_img["exit_code"], 0);
        let vi = &env_img["data"];
        assert_eq!(vi["replicas"][0]["source_kind"], "config_img");
        assert_eq!(vi["replicas"][0]["device_len_bytes"], CONFIG_MIN_BYTES);
        assert_eq!(vi["replicas"][0]["active_slot"], "A");
    }

    #[test]
    fn inspect_config_reports_corrupt_slot_blank_slot_and_pool_selector() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = format_pool_with_options(
            "corruptpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::Parity,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // Data disk under ConfigPlacement::Parity has GPT without Partition 2 -> clear error.
        let err = inspect_config_target(&d0.display().to_string(), &[], None, &[]).unwrap_err();
        assert!(
            format!("{err:#}").contains("no ferraid config partition"),
            "got: {err:#}"
        );

        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&run_dir).unwrap();
        // Bump seqno so Slot A & B are written, then corrupt Slot A in `config.img`.
        pool_admin::rename_pool_offline(
            "corruptpool",
            "corrupt2",
            std::slice::from_ref(&p0),
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        // Corrupt the active Slot (Slot A at offset 0) and confirm fallback to Slot B (seqno=1).
        let cfg_img = host_config_path(&host_dir.join(created.array_guid.to_hex()));
        let pre_rep =
            inspect_config_target(&cfg_img.display().to_string(), &[], None, &[]).unwrap();
        assert_eq!(pre_rep.replicas[0].active_slot.as_deref(), Some("A"));
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&cfg_img)
                .unwrap();
            f.write_all_at(&[0xFF; 64], 128).unwrap();
            f.sync_data().unwrap();
        }

        let rep = inspect_config_target(&cfg_img.display().to_string(), &[], None, &[]).unwrap();
        assert_eq!(rep.replicas[0].active_slot.as_deref(), Some("B"));
        assert!(matches!(
            rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::ChecksumMismatch { .. }
        ));
        assert!(matches!(
            rep.replicas[0].slots[1].detail,
            InspectedSlotDetail::Valid(ref d) if d.seqno == 1
        ));

        let rep_json: serde_json::Value = serde_json::to_value(&rep).unwrap();
        let s0_json = &rep_json["replicas"][0]["slots"][0];
        let s1_json = &rep_json["replicas"][0]["slots"][1];
        assert_eq!(s0_json["status"], "checksum_mismatch");
        assert!(s0_json["error"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(s0_json.get("seqno").is_none());
        assert_eq!(s1_json["status"], "valid");
        assert_eq!(s1_json["seqno"], 1);
        assert_eq!(s1_json["phase"], "committed");
        assert!(
            s1_json["payload_hash"]
                .as_str()
                .is_some_and(|s| s.len() == 32)
        );
        assert!(
            s1_json["parent_hash"]
                .as_str()
                .is_some_and(|s| s.len() == 32)
        );
        assert_eq!(s1_json["meta"]["array_name"], "corruptpool");
        assert!(s1_json.get("error").is_none());

        // Pool selector resolution finds BOTH host `config.img` and `--device` parity P2!
        let by_pool = inspect_config_target(
            "corrupt2",
            std::slice::from_ref(&p0),
            None,
            std::slice::from_ref(&host_dir),
        )
        .unwrap();
        assert_eq!(by_pool.replicas.len(), 2);
        assert_eq!(by_pool.replicas[0].source_kind, "config_img");
        assert_eq!(by_pool.replicas[1].source_kind, "gpt_meta_partition");

        // Fresh zeroed 8 KiB file -> both slots Blank, active_slot None.
        let blank_cfg = dir.path().join("config.img");
        make_disk(&blank_cfg, CONFIG_MIN_BYTES);
        let blank_rep =
            inspect_config_target(&blank_cfg.display().to_string(), &[], None, &[]).unwrap();
        assert_eq!(blank_rep.replicas[0].active_slot, None);
        assert!(matches!(
            blank_rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::Blank
        ));
        assert!(matches!(
            blank_rep.replicas[0].slots[1].detail,
            InspectedSlotDetail::Blank
        ));
        let blank_json: serde_json::Value = serde_json::to_value(&blank_rep).unwrap();
        assert_eq!(blank_json["replicas"][0]["slots"][0]["status"], "blank");
        assert!(blank_json["replicas"][0]["slots"][0].get("error").is_none());
        assert_eq!(blank_json["replicas"][0]["slots"][1]["status"], "blank");
        assert!(blank_json["replicas"][0]["slots"][1].get("error").is_none());
    }

    #[test]
    fn inspect_config_corrupt_both_slots_host_config_by_guid_prefix() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let pool_guid = Guid([
            0xde, 0xad, 0xbe, 0xef, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa,
            0xbb, 0xcc,
        ]);
        let cfg_img = host_config_path(&host_dir.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg_img).unwrap();
        std::fs::write(&cfg_img, vec![0xAAu8; CONFIG_IMG_BYTES as usize]).unwrap();

        let rep =
            inspect_config_target("deadbeef", &[], None, std::slice::from_ref(&host_dir)).unwrap();
        assert_eq!(rep.replicas.len(), 1);
        assert_eq!(rep.replicas[0].source_kind, "config_img");
        assert_eq!(rep.replicas[0].path, cfg_img.display().to_string());
        assert_eq!(rep.replicas[0].active_slot, None);
        assert!(matches!(
            rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::ChecksumMismatch { .. }
        ));
        assert!(matches!(
            rep.replicas[0].slots[1].detail,
            InspectedSlotDetail::ChecksumMismatch { .. }
        ));

        let v: serde_json::Value = serde_json::to_value(&rep).unwrap();
        for idx in 0..2 {
            assert_eq!(
                v["replicas"][0]["slots"][idx]["status"],
                "checksum_mismatch"
            );
            assert!(
                v["replicas"][0]["slots"][idx]["error"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            );
        }
    }

    #[test]
    fn inspect_config_discovers_all_equal_host_config_dirs() {
        let dir = tempdir();
        let host_dir_a = dir.path().join("host_a");
        let host_dir_b = dir.path().join("host_b");
        let intent_dir = dir.path().join("intent");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let host_dirs = vec![host_dir_a.clone(), host_dir_b.clone()];
        let created = format_pool_with_options(
            "equalpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dirs: host_dirs.clone(),
                intent_log_dir: Some(intent_dir),
                ..Default::default()
            },
        )
        .unwrap();

        let cfg_a = host_config_path(&host_dir_a.join(created.array_guid.to_hex()));
        let cfg_b = host_config_path(&host_dir_b.join(created.array_guid.to_hex()));

        let rep = inspect_config_target("equalpool", &[], None, &host_dirs).unwrap();
        assert_eq!(rep.replicas.len(), 2);
        assert_eq!(rep.replicas[0].source_kind, "config_img");
        assert_eq!(rep.replicas[0].path, cfg_a.display().to_string());
        assert_eq!(rep.replicas[1].source_kind, "config_img");
        assert_eq!(rep.replicas[1].path, cfg_b.display().to_string());
        assert!(matches!(
            rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::Valid(ref d) if d.meta.array_name == "equalpool"
        ));
        assert!(matches!(
            rep.replicas[1].slots[0].detail,
            InspectedSlotDetail::Valid(ref d) if d.meta.array_name == "equalpool"
        ));
    }

    #[test]
    fn inspect_config_tags_retired_stale_replicas_only_on_multi_replica_pool_target() {
        let dir = tempdir();
        let scan_dir = dir.path().join("disks");
        let host_dir = dir.path().join("host");
        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();

        let d0 = scan_dir.join("d0.img");
        let p0 = scan_dir.join("p0.img");
        let p1 = scan_dir.join("p1.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);
        make_disk(&p1, 20 << 20);

        format_pool_with_options(
            "demo",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // Remove `parity-1` WITHOUT wiping its GPT Partition 2 so it remains in
        // `scan_dir` carrying seqno=1 while active replicas advance to seqno=2.
        let remove_rep = pool_admin::remove_disk_with_wipe(
            "demo",
            &[d0.clone(), p0.clone(), p1.clone()],
            "parity-1",
            false,
            &pool_admin::RemoveOptions {
                host_config_dirs: vec![host_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .unwrap();
        assert_eq!(remove_rep.seqno, 2);

        // 1. Multi-replica pool inspection flags the retired replica clearly in
        //    both human (plain + fancy) and `--json` outputs.
        let report = inspect_config_target(
            "demo",
            &[],
            Some(&scan_dir),
            std::slice::from_ref(&host_dir),
        )
        .unwrap();
        assert_eq!(report.replicas.len(), 4);

        let stale_reps: Vec<&InspectedReplica> = report
            .replicas
            .iter()
            .filter(|r| r.stale.is_some())
            .collect();
        let active_reps: Vec<&InspectedReplica> = report
            .replicas
            .iter()
            .filter(|r| r.stale.is_none())
            .collect();
        assert_eq!(active_reps.len(), 3, "expected config.img + d0 + p0 active");
        assert_eq!(stale_reps.len(), 1, "expected retired p1 stale");
        assert!(
            stale_reps[0].path.ends_with("p1.img"),
            "unexpected stale path: {}",
            stale_reps[0].path
        );
        assert_eq!(
            stale_reps[0].stale,
            Some(ReplicaStaleStatus {
                reason: "not_in_active_config".to_string(),
                replica_seqno: Some(1),
                active_seqno: 2,
            })
        );

        let plain = format_inspect_config(&report, RenderStyle::PLAIN);
        assert!(plain.is_ascii(), "plain output must be ASCII:\n{plain}");
        assert!(
            plain.contains("CONFIG INSPECT demo (3 active replica(s), 1 retired/stale)"),
            "expected active/retired counts in header:\n{plain}"
        );
        assert!(
            plain.contains("[STALE: seqno=1, not in active seqno=2 config]"),
            "expected stale replica tag:\n{plain}"
        );
        // Active replica lines must NOT carry `[STALE:`.
        for line in plain.lines().filter(|l| l.starts_with("replica ")) {
            if line.contains("p1.img") {
                assert!(
                    line.contains("[STALE: seqno=1, not in active seqno=2 config]"),
                    "retired replica line missing stale tag:\n{line}"
                );
            } else {
                assert!(
                    !line.contains("[STALE:"),
                    "active replica line must not be tagged stale:\n{line}"
                );
            }
        }

        let json_val: serde_json::Value = serde_json::to_value(&report).unwrap();
        for rep_json in json_val["replicas"].as_array().unwrap() {
            if rep_json["path"].as_str().unwrap().ends_with("p1.img") {
                assert_eq!(rep_json["stale"]["reason"], "not_in_active_config");
                assert_eq!(rep_json["stale"]["replica_seqno"], 1);
                assert_eq!(rep_json["stale"]["active_seqno"], 2);
            } else {
                assert!(
                    rep_json.get("stale").is_none(),
                    "active replica must omit stale key in JSON: {rep_json}"
                );
            }
        }

        // 2. Inspecting the retired disk directly as a standalone single file
        //    must NOT cross-check or tag it stale.
        let single = inspect_config_target(&p1.display().to_string(), &[], None, &[]).unwrap();
        assert_eq!(single.replicas.len(), 1);
        assert!(single.replicas[0].stale.is_none());
        let single_plain = format_inspect_config(&single, RenderStyle::PLAIN);
        assert!(
            single_plain.contains("(1 replica(s))")
                && !single_plain.contains("retired/stale")
                && !single_plain.contains("[STALE:"),
            "standalone single-file inspect must not tag stale:\n{single_plain}"
        );
        let single_json: serde_json::Value = serde_json::to_value(&single).unwrap();
        assert!(single_json["replicas"][0].get("stale").is_none());

        // 3. Multi-replica pool with zero retired replicas keeps the clean `(N replica(s))` header.
        let active_only =
            inspect_config_target("demo", &[d0, p0], None, std::slice::from_ref(&host_dir))
                .unwrap();
        assert_eq!(active_only.replicas.len(), 3);
        assert!(active_only.replicas.iter().all(|r| r.stale.is_none()));
        let active_plain = format_inspect_config(&active_only, RenderStyle::PLAIN);
        assert!(
            active_plain.contains("CONFIG INSPECT demo (3 replica(s))")
                && !active_plain.contains("retired/stale"),
            "clean pool must not show retired/stale:\n{active_plain}"
        );
    }
}
