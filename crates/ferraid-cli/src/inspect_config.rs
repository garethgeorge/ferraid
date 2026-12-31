//! Lockless read-only inspection of A/B
//! [`ferraid_core::format::config_page::DecodedConfigPage`] replicas
//! (`ferraid inspect-config <TARGET>`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use serde::Serialize;

use ferraid_core::format::config_page::{CONFIG_SLOT_BYTES, DecodedConfigPage, SlotInspectStatus};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{ArrayMeta, Guid, Hash128, MemberRole, PoolGuid};
use ferraid_datapath::disk::assemble::{MissingMember, format_missing_members_lines};
use ferraid_datapath::disk::config_inspect::{
    inspect_config_location, resolve_config_replica_locations,
};
use ferraid_datapath::disk::host_config::CONFIG_IMG_FILENAME;
use ferraid_datapath::disk::probe::ScanConfig;

use crate::cli::{role_str, state_str};
use crate::output::CommandOutcome;
use crate::render::{RenderStyle, human_bytes};

/// Structured output for `ferraid inspect-config` (backing `--json` and human
/// rendering).
#[derive(Debug, Clone, Serialize)]
pub struct InspectConfigOutput {
    pub target: String,
    pub replicas: Vec<InspectedReplica>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_members: Vec<MissingMember>,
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

/// One inspected `1 MiB` (`512 KiB` A/B slot) config container (`config.img`,
/// raw partition, or auto-sliced GPT Partition 2).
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

fn build_slot(idx: usize, st: SlotInspectStatus) -> InspectedSlot {
    let offset_bytes = (idx as u64) * CONFIG_SLOT_BYTES;
    let detail = match st {
        SlotInspectStatus::OutOfRange => InspectedSlotDetail::OutOfRange {
            error: format!(
                "backing container smaller than {} bytes",
                offset_bytes + PAGE_SIZE as u64
            ),
        },
        SlotInspectStatus::Blank => InspectedSlotDetail::Blank,
        SlotInspectStatus::ChecksumMismatch => InspectedSlotDetail::ChecksumMismatch {
            error: "XXH3-128 SealedFrame checksum mismatch (corrupt or torn write)",
        },
        SlotInspectStatus::Invalid { reason } => InspectedSlotDetail::Invalid { error: reason },
        SlotInspectStatus::Valid(d) => InspectedSlotDetail::Valid(d),
    };
    InspectedSlot {
        slot: slot_label(idx),
        offset_bytes,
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
        .max_by_key(|d| (d.seqno, d.epoch))
}

fn annotate_retired_replicas(replicas: &mut [InspectedReplica]) {
    let Some(best_page) = replicas
        .iter()
        .filter_map(active_decoded_page)
        .max_by_key(|d| (d.seqno, d.epoch))
        .cloned()
    else {
        return;
    };

    let active_meta_uuids: BTreeSet<Guid> = best_page
        .meta
        .members
        .iter()
        .filter(|m| m.state.is_active())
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
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
) -> Result<InspectConfigOutput> {
    let trimmed = target.trim();
    let direct_path = is_direct_path_target(trimmed);
    let resolved = resolve_config_replica_locations(trimmed, scan, host_config_dir)?;

    let mut replicas = Vec::with_capacity(resolved.locations.len());
    for loc in &resolved.locations {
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
        target: resolved.pool_name.unwrap_or_else(|| trimmed.to_string()),
        replicas,
        missing_members: resolved.missing_members,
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
        "    format_version: {}   placement: {}   region: {}",
        meta.format_version,
        meta.config_placement,
        human_bytes(meta.region_size)
    );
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

/// Deduplication key for multi-replica `decoded ArrayMeta` rendering.
///
/// Deliberately omits per-replica `epoch` because `ConfigMirror` increments
/// `epoch` once per replica write (so active replicas at the same committed
/// `seqno` carry distinct `epoch`s for identical `ArrayMeta` bytes).
/// Including `array_guid` + `payload_hash` matches `DecodedConfigPage::same_content`.
type PayloadDedupKey = (u64, PoolGuid, Hash128);

struct DedupedPayload<'a> {
    key: PayloadDedupKey,
    max_epoch: u64,
    first_idx: usize,
    meta: &'a ArrayMeta,
    replicas: Vec<(&'a str, &'static str, u64, bool)>,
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

    let dedup_payloads = out_data.replicas.len() > 1;
    let mut payload_groups: Vec<DedupedPayload<'_>> = Vec::new();
    let mut payload_group_idx: BTreeMap<PayloadDedupKey, usize> = BTreeMap::new();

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

        let mut decoded_page: Option<(&'static str, &DecodedConfigPage)> = None;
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
                    let _ = writeln!(
                        out,
                        "    seqno={} epoch={} payload_hash={} parent_hash={}",
                        d.seqno, d.epoch, d.payload_hash, d.parent_hash
                    );
                    if is_active || decoded_page.is_none() {
                        decoded_page = Some((slot.slot, d));
                    }
                }
            }
        }
        if let Some((slot_name, page)) = decoded_page {
            if dedup_payloads {
                let key = (page.seqno, page.meta.array_guid, page.payload_hash);
                let rep_entry = (
                    rep.path.as_str(),
                    slot_name,
                    page.epoch,
                    rep.stale.is_some(),
                );
                if let Some(&group_i) = payload_group_idx.get(&key) {
                    let group = &mut payload_groups[group_i];
                    group.max_epoch = group.max_epoch.max(page.epoch);
                    group.replicas.push(rep_entry);
                } else {
                    let group_i = payload_groups.len();
                    payload_group_idx.insert(key, group_i);
                    payload_groups.push(DedupedPayload {
                        key,
                        max_epoch: page.epoch,
                        first_idx: idx,
                        meta: &page.meta,
                        replicas: vec![rep_entry],
                    });
                }
            } else {
                let _ = writeln!(out, "  decoded ArrayMeta (from Slot {slot_name}):");
                format_array_meta(&mut out, &page.meta, style);
            }
        }
    }

    if dedup_payloads && !payload_groups.is_empty() {
        payload_groups.sort_by_key(|g| (Reverse((g.key.0, g.max_epoch)), g.first_idx));
        for group in payload_groups {
            let (seqno, _, payload_hash) = group.key;
            let count = group.replicas.len();
            let rep_word = if count == 1 { "replica" } else { "replicas" };
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "{} (seqno={seqno} payload_hash={payload_hash}, {count} {rep_word}):",
                style.bold("decoded ArrayMeta"),
            );
            let _ = writeln!(out, "  replicas:");
            for (path, slot_name, epoch, is_stale) in group.replicas {
                if is_stale {
                    let _ = writeln!(
                        out,
                        "    - {path} (Slot {slot_name}, epoch={epoch}) {}",
                        style.amber("[STALE]")
                    );
                } else {
                    let _ = writeln!(out, "    - {path} (Slot {slot_name}, epoch={epoch})");
                }
            }
            let _ = writeln!(out, "  payload:");
            format_array_meta(&mut out, group.meta, style);
        }
    }
    if !out_data.missing_members.is_empty() {
        let dash = if style.unicode { "—" } else { "--" };
        let body = format_missing_members_lines(&out_data.target, &out_data.missing_members, dash);
        let _ = writeln!(out);
        let _ = writeln!(out, "{} {body}", style.amber("WARNING:"));
    }
    out
}

/// CLI entrypoint for `ferraid inspect-config <TARGET>`.
pub fn cmd_inspect_config(
    target: &str,
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    let report = inspect_config_target(target, scan, host_config_dir)?;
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
    use ferraid_control::test_support::AttachedSet;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    use ferraid_core::meta::{ConfigPlacement, Guid};
    use ferraid_datapath::disk::host_config::{create_or_ensure_config_img, host_config_path};
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;

    #[test]
    fn inspect_config_whole_disk_partition_and_config_img_human_and_json() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = format_pool_with_options(
            "inspectpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&run_dir).unwrap();
        let scan = ScanConfig::only_dir(dir.path());
        // Bump seqno to 2 via offline rename so both Slot A and Slot B are populated!
        pool_admin::rename_pool_offline(
            "inspectpool",
            "inspected",
            &scan,
            Some(&host_dir),
            Some(&run_dir),
        )
        .unwrap();

        // 1. Whole GPT disk auto-slices Partition 2 (works while FileDev::open_locked is held!).
        let _lock = FileDev::open_locked(&d0).unwrap();
        let outcome = cmd_inspect_config(
            &d0.display().to_string(),
            &ScanConfig::empty(),
            None,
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
        assert!(text.contains("placement: on_disk"), "got:\n{text}");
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
            &ScanConfig::empty(),
            None,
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
        assert_eq!(
            v["replicas"][0]["slots"][0]["meta"]["array_name"],
            "inspected"
        );

        // 3. Direct host `config.img` file (must work WITHOUT flock contention!).
        let cfg_img = host_config_path(&host_dir.join(created.array_guid.to_hex()));
        let _host_lock = FileDev::open_locked(&cfg_img).unwrap();
        let outcome_img = cmd_inspect_config(
            &cfg_img.display().to_string(),
            &ScanConfig::empty(),
            None,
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
        crate::test_support::make_gpt_disk(&d0, 8 << 20, "adopted-d0");

        let created = format_pool_with_options(
            "corruptpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Zero-touch adopted data disk has GPT without Partition 2 -> clear error.
        let empty_scan = ScanConfig::empty();
        let scan = ScanConfig::only_dir(dir.path());
        let err = inspect_config_target(&d0.display().to_string(), &empty_scan, None).unwrap_err();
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
            &scan,
            Some(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        // Corrupt the active Slot (Slot A at offset 0) and confirm fallback to Slot B (seqno=1).
        let cfg_img = host_config_path(&host_dir.join(created.array_guid.to_hex()));
        let pre_rep =
            inspect_config_target(&cfg_img.display().to_string(), &empty_scan, None).unwrap();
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

        let rep = inspect_config_target(&cfg_img.display().to_string(), &empty_scan, None).unwrap();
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

        // Pool selector resolution finds BOTH host `config.img` and scanned parity P2!
        let by_pool = inspect_config_target("corrupt2", &scan, Some(&host_dir)).unwrap();
        assert_eq!(by_pool.replicas.len(), 2);
        assert_eq!(by_pool.replicas[0].source_kind, "config_img");
        assert_eq!(by_pool.replicas[1].source_kind, "gpt_meta_partition");

        // Fresh zeroed 8 KiB file -> both slots Blank, active_slot None.
        let blank_cfg = dir.path().join("config.img");
        make_disk(&blank_cfg, CONFIG_MIN_BYTES);
        let blank_rep =
            inspect_config_target(&blank_cfg.display().to_string(), &empty_scan, None).unwrap();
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
        std::fs::write(&cfg_img, vec![0xAAu8; CONFIG_MIN_BYTES as usize]).unwrap();

        let rep = inspect_config_target("deadbeef", &ScanConfig::empty(), Some(&host_dir)).unwrap();
        assert_eq!(rep.replicas.len(), 1);
        assert_eq!(rep.replicas[0].source_kind, "config_img");
        assert_eq!(rep.replicas[0].path, cfg_img.display().to_string());
        assert_eq!(rep.replicas[0].active_slot, None);
        assert!(matches!(
            rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::Invalid { .. }
        ));
        assert!(matches!(
            rep.replicas[0].slots[1].detail,
            InspectedSlotDetail::Invalid { .. }
        ));

        let v: serde_json::Value = serde_json::to_value(&rep).unwrap();
        for idx in 0..2 {
            assert_eq!(v["replicas"][0]["slots"][idx]["status"], "invalid");
            assert!(
                v["replicas"][0]["slots"][idx]["error"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            );
        }
    }

    #[test]
    fn inspect_config_discovers_host_only_config_dir() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let intent_dir = dir.path().join("intent");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = format_pool_with_options(
            "hostonlypool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                intent_log_dir: Some(intent_dir),
                ..Default::default()
            },
        )
        .unwrap();

        let cfg = host_config_path(&host_dir.join(created.array_guid.to_hex()));

        let rep =
            inspect_config_target("hostonlypool", &ScanConfig::empty(), Some(&host_dir)).unwrap();
        assert_eq!(rep.replicas.len(), 1);
        assert_eq!(rep.replicas[0].source_kind, "config_img");
        assert_eq!(rep.replicas[0].path, cfg.display().to_string());
        assert!(matches!(
            rep.replicas[0].slots[0].detail,
            InspectedSlotDetail::Valid(ref d) if d.meta.array_name == "hostonlypool"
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
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let scan = ScanConfig::only_dir(&scan_dir);
        // Remove `parity-1` WITHOUT wiping its GPT Partition 2 so it remains in
        // `scan_dir` carrying seqno=1 while active replicas advance to seqno=2.
        let remove_rep = pool_admin::remove_disk_with_wipe(
            "demo",
            &scan,
            "parity-1",
            false,
            &pool_admin::RemoveOptions {
                host_config_dir: Some(host_dir.clone()),
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .unwrap();
        assert_eq!(remove_rep.seqno, 2);

        // 1. Multi-replica pool inspection flags the retired replica clearly in
        //    both human (plain + fancy) and `--json` outputs.
        let report = inspect_config_target("demo", &scan, Some(&host_dir)).unwrap();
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
        let single =
            inspect_config_target(&p1.display().to_string(), &ScanConfig::empty(), None).unwrap();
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
        let active_set = AttachedSet::new(&[&d0, &p0]);
        let active_only =
            inspect_config_target("demo", &active_set.scan(), Some(&host_dir)).unwrap();
        assert_eq!(active_only.replicas.len(), 3);
        assert!(active_only.replicas.iter().all(|r| r.stale.is_none()));
        let active_plain = format_inspect_config(&active_only, RenderStyle::PLAIN);
        assert!(
            active_plain.contains("CONFIG INSPECT demo (3 replica(s))")
                && !active_plain.contains("retired/stale"),
            "clean pool must not show retired/stale:\n{active_plain}"
        );
        // 3 identical active replicas deduplicate to one decoded ArrayMeta block.
        assert_eq!(
            active_plain.matches("decoded ArrayMeta").count(),
            1,
            "identical multi-replica pool must print decoded ArrayMeta once:\n{active_plain}"
        );
        // Mixed active (seqno=2) + retired/stale (seqno=1) prints 2 distinct ArrayMeta blocks.
        assert_eq!(
            plain.matches("decoded ArrayMeta").count(),
            2,
            "active + stale replicas must print 2 distinct decoded ArrayMeta blocks:\n{plain}"
        );
        // Single-replica formatting preserves the inline layout unchanged.
        assert!(
            single_plain.contains("  decoded ArrayMeta (from Slot "),
            "single-replica output must keep inline decoded ArrayMeta:\n{single_plain}"
        );
    }

    #[test]
    fn format_inspect_config_multi_replica_dedups_identical_and_isolates_divergent_payloads() {
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, MemberMeta, MemberState, MetaPartUuid,
            PayloadPartUuid, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        let make_meta = |name: &str| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(Guid([0xab; 16])).unwrap(),
            array_name: PoolName::new(name).unwrap(),
            region_size: 64 << 10,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(Guid([0x01; 16])).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(MetaPartUuid::try_from(Guid([0x11; 16])).unwrap()),
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(Guid([0x02; 16])).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    Some(MetaPartUuid::try_from(Guid([0x12; 16])).unwrap()),
                    None,
                ),
            ],
        };

        let page_v2_a = DecodedConfigPage {
            seqno: 2,
            epoch: 8,
            payload_hash: Hash128([0x22; 16]),
            parent_hash: Hash128([0x11; 16]),
            meta: make_meta("demo"),
        };
        // Same seqno + payload_hash with a different per-replica epoch.
        let page_v2_a_other_epoch = DecodedConfigPage {
            epoch: 6,
            ..page_v2_a.clone()
        };
        let page_v2_divergent = DecodedConfigPage {
            seqno: 2,
            epoch: 7,
            payload_hash: Hash128([0x33; 16]),
            parent_hash: Hash128([0x11; 16]),
            meta: make_meta("demo-divergent"),
        };
        let page_v1_stale = DecodedConfigPage {
            seqno: 1,
            epoch: 2,
            payload_hash: Hash128([0x11; 16]),
            parent_hash: Hash128::ZERO,
            meta: make_meta("demo-old"),
        };

        let make_rep =
            |path: &str,
             kind: &str,
             slot_a: InspectedSlotDetail,
             slot_b: InspectedSlotDetail,
             active: Option<&str>,
             stale: Option<ReplicaStaleStatus>| InspectedReplica {
                path: path.into(),
                source_kind: kind.into(),
                disk_guid: None,
                part_uuid: None,
                slice_offset_bytes: None,
                slice_len_bytes: None,
                device_len_bytes: 8192,
                active_slot: active.map(str::to_string),
                stale,
                slots: [
                    InspectedSlot {
                        slot: "A",
                        offset_bytes: 0,
                        detail: slot_a,
                    },
                    InspectedSlot {
                        slot: "B",
                        offset_bytes: 4096,
                        detail: slot_b,
                    },
                ],
            };

        // 1. Single-replica keeps inline `decoded ArrayMeta (from Slot A):` unchanged.
        let single = InspectConfigOutput {
            target: "/dev/mapper/demo-d0".into(),
            replicas: vec![make_rep(
                "/dev/mapper/demo-d0",
                "gpt_meta_partition",
                InspectedSlotDetail::Valid(page_v2_a.clone()),
                InspectedSlotDetail::Blank,
                Some("A"),
                None,
            )],
            missing_members: Vec::new(),
        };
        let single_text = format_inspect_config(&single, RenderStyle::PLAIN);
        assert!(single_text.is_ascii());
        assert!(single_text.contains("  decoded ArrayMeta (from Slot A):"));
        assert!(!single_text.contains("  replicas:\n"));
        assert!(!single_text.contains("  payload:\n"));

        // 2. Multi-replica with 2 identical active replicas (Slot A & Slot B),
        //    1 divergent same-seqno replica (different payload_hash), and 1 stale
        //    older replica -> 3 distinct decoded ArrayMeta blocks.
        let multi = InspectConfigOutput {
            target: "demo".into(),
            replicas: vec![
                make_rep(
                    "/var/lib/ferraid/pools/demo/config.img",
                    "config_img",
                    InspectedSlotDetail::Valid(page_v2_a.clone()),
                    InspectedSlotDetail::Valid(page_v1_stale.clone()),
                    Some("A"),
                    None,
                ),
                make_rep(
                    "/dev/mapper/demo-d0",
                    "gpt_meta_partition",
                    InspectedSlotDetail::Blank,
                    InspectedSlotDetail::Valid(page_v2_a_other_epoch),
                    Some("B"),
                    None,
                ),
                make_rep(
                    "/dev/mapper/demo-p0",
                    "gpt_meta_partition",
                    InspectedSlotDetail::Valid(page_v2_divergent),
                    InspectedSlotDetail::Blank,
                    Some("A"),
                    None,
                ),
                make_rep(
                    "/dev/mapper/demo-retired",
                    "gpt_meta_partition",
                    InspectedSlotDetail::Valid(page_v1_stale),
                    InspectedSlotDetail::Blank,
                    Some("A"),
                    Some(ReplicaStaleStatus {
                        reason: "not_in_active_config".into(),
                        replica_seqno: Some(1),
                        active_seqno: 2,
                    }),
                ),
            ],
            missing_members: Vec::new(),
        };
        let multi_text = format_inspect_config(&multi, RenderStyle::PLAIN);
        assert!(multi_text.is_ascii(), "must be plain ASCII:\n{multi_text}");
        assert_eq!(multi_text.matches("decoded ArrayMeta").count(), 3);
        assert_eq!(multi_text.matches("    pool: demo (guid ").count(), 1);
        assert_eq!(
            multi_text
                .matches("    pool: demo-divergent (guid ")
                .count(),
            1
        );
        assert_eq!(multi_text.matches("    pool: demo-old (guid ").count(), 1);
        assert!(multi_text.contains("2 replicas):"));
        assert!(multi_text.contains("- /var/lib/ferraid/pools/demo/config.img (Slot A, epoch=8)"));
        assert!(multi_text.contains("- /dev/mapper/demo-d0 (Slot B, epoch=6)"));
        assert!(multi_text.contains("- /dev/mapper/demo-p0 (Slot A, epoch=7)"));
        assert!(multi_text.contains("- /dev/mapper/demo-retired (Slot A, epoch=2) [STALE]"));
        // All 4 per-replica headers & slot listings remain intact.
        assert_eq!(
            multi_text
                .lines()
                .filter(|l| l.starts_with("replica "))
                .count(),
            4
        );
    }

    #[test]
    fn inspect_config_uses_sys_block_by_default_tags_failed_replica_stale_and_warns_missing() {
        use ferraid_core::format::config_page::{CONFIG_SLOT_BYTES, DecodedConfigPage};
        use ferraid_core::meta::MemberState;
        use ferraid_datapath::disk::host_config::read_verified_config_img;

        // 1. Default ScanConfig always includes /sys/block for pool inspection.
        let default_scan = ScanConfig::default();
        assert!(
            default_scan.includes_sys_block(),
            "default ScanConfig must scan /sys/block"
        );

        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, 20 << 20);
        }
        let created = format_pool_with_options(
            "failedinsp",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Mark `data-1` Failed on host + d0 + p0 (seqno 2 in Slot B), leaving d1's P2 at seqno 1.
        let cfg_img = host_config_path(&host_dir.join(created.array_guid.to_hex()));
        let env1 = read_verified_config_img(&cfg_img).unwrap();
        let mut next_meta = env1.meta.clone();
        next_meta
            .members
            .iter_mut()
            .find(|mm| mm.label() == "data-1")
            .unwrap()
            .state = MemberState::Failed;
        let page2 = DecodedConfigPage::encode_slot(
            &next_meta,
            env1.seqno + 1,
            env1.epoch + 1,
            env1.payload_hash,
        )
        .unwrap();
        // Write seqno=2 to Slot B (offset CONFIG_SLOT_BYTES) on host config.img, d0 P2, and p0 P2.
        let write_slot_b = |path: &std::path::Path, base_off: u64| {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            f.write_all_at(page2.as_slice(), base_off + CONFIG_SLOT_BYTES)
                .unwrap();
            f.sync_all().unwrap();
        };
        write_slot_b(&cfg_img, 0);
        for disk in [&d0, &p0] {
            let l = find_member_gpt_layout(disk).unwrap().unwrap();
            write_slot_b(disk, l.meta_start.unwrap());
        }

        // 2. Inspecting the pool with `d1` (Failed) still present tags d1's old P2 as retired/stale!
        let mut scan_all = ScanConfig::default();
        scan_all.extra_dirs.push(dir.path().to_path_buf());
        let rep = inspect_config_target("failedinsp", &scan_all, Some(&host_dir)).unwrap();
        assert!(rep.missing_members.is_empty());
        let d1_rep = rep
            .replicas
            .iter()
            .find(|r| r.path.ends_with("d1.img"))
            .expect("d1 replica inspected");
        assert_eq!(
            d1_rep.stale,
            Some(ReplicaStaleStatus {
                reason: "not_in_active_config".into(),
                replica_seqno: Some(1),
                active_seqno: 2,
            }),
            "Failed member's stale P2 replica must be tagged retired/stale"
        );

        // 3. Omitting an Ok member (`parity-0`) succeeds read-only and emits standardized warning + JSON field!
        let without_p0 = AttachedSet::new(&[&d0, &d1]);
        let rep_missing =
            inspect_config_target("failedinsp", &without_p0.scan(), Some(&host_dir)).unwrap();
        assert_eq!(rep_missing.missing_members.len(), 1);
        assert_eq!(rep_missing.missing_members[0].label, "parity-0");

        let plain = format_inspect_config(&rep_missing, RenderStyle::PLAIN);
        assert!(plain.contains("WARNING:"), "got:\n{plain}");
        assert!(plain.contains("parity-0"), "got:\n{plain}");
        assert!(plain.contains("--scan-dir"), "got:\n{plain}");
        let j: serde_json::Value = serde_json::to_value(&rep_missing).unwrap();
        assert_eq!(j["missing_members"].as_array().unwrap().len(), 1);
        assert_eq!(j["missing_members"][0]["label"], "parity-0");
    }

    #[test]
    fn inspect_config_does_not_mark_syncing_parity_blank_p2_as_stale() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        make_disk(&d0, 12 << 20);
        make_disk(&p0, 12 << 20);
        make_disk(&p1, 12 << 20);

        format_pool_with_options(
            "syncinsp",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let scan = ScanConfig::only_dir(dir.path());
        pool_admin::add_disks_with_options(
            "syncinsp",
            &scan,
            &[],
            std::slice::from_ref(&p1),
            &pool_admin::AddOptions {
                host_config_dir: Some(host_dir.clone()),
                run_dir: Some(run_dir),
                ..Default::default()
            },
        )
        .unwrap();

        let rep = inspect_config_target("syncinsp", &scan, Some(&host_dir)).unwrap();
        assert!(rep.missing_members.is_empty());
        let p1_rep = rep
            .replicas
            .iter()
            .find(|r| r.path.ends_with("p1.img"))
            .expect("syncing parity p1 blank P2 inspected");
        assert_eq!(
            p1_rep.stale, None,
            "blank P2 on Syncing parity member must NOT be tagged retired/stale"
        );
        assert!(matches!(p1_rep.slots[0].detail, InspectedSlotDetail::Blank));
        assert!(matches!(p1_rep.slots[1].detail, InspectedSlotDetail::Blank));

        let plain = format_inspect_config(&rep, RenderStyle::PLAIN);
        assert!(plain.contains("parity-1 [parity] syncing"), "got:\n{plain}");
        assert!(!plain.contains("[STALE"), "got:\n{plain}");
    }

    #[test]
    fn build_slot_out_of_range_and_slot_error_rendering() {
        let s0 = build_slot(0, SlotInspectStatus::OutOfRange);
        let s1 = build_slot(1, SlotInspectStatus::ChecksumMismatch);
        assert_eq!(s0.slot, "A");
        assert_eq!(s0.offset_bytes, 0);
        assert!(matches!(
            s0.detail,
            InspectedSlotDetail::OutOfRange { ref error }
                if error.contains(&format!("{} bytes", PAGE_SIZE))
        ));
        assert_eq!(s1.slot, "B");
        assert_eq!(s1.offset_bytes, CONFIG_SLOT_BYTES);

        let report = InspectConfigOutput {
            target: "tiny.img".into(),
            replicas: vec![InspectedReplica {
                path: "/tmp/tiny.img".into(),
                source_kind: "partition_or_raw".into(),
                disk_guid: None,
                part_uuid: None,
                slice_offset_bytes: None,
                slice_len_bytes: None,
                device_len_bytes: 512,
                active_slot: None,
                stale: None,
                slots: [s0, s1],
            }],
            missing_members: Vec::new(),
        };
        let plain = format_inspect_config(&report, RenderStyle::PLAIN);
        assert!(plain.contains("active_slot=none"), "got:\n{plain}");
        assert!(plain.contains("OUT_OF_RANGE"), "got:\n{plain}");
        assert!(
            plain.contains("backing container smaller than"),
            "got:\n{plain}"
        );
        assert!(plain.contains("CHECKSUM_MISMATCH"), "got:\n{plain}");
        assert!(
            plain.contains("XXH3-128 SealedFrame checksum mismatch"),
            "got:\n{plain}"
        );
    }

    #[test]
    fn active_decoded_page_fallback_and_zero_valid_annotate_retired_replicas() {
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, IntentPartUuid, MemberMeta, MemberState,
            PayloadPartUuid, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        let intent_uuid = IntentPartUuid::try_from(Guid([0x99; 16])).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(Guid([0xcd; 16])).unwrap(),
            array_name: PoolName::new("fallbackpool").unwrap(),
            region_size: 64 << 10,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(Guid([0x01; 16])).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(Guid([0x02; 16])).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    None,
                    Some(intent_uuid),
                ),
            ],
        };
        let p_old = DecodedConfigPage {
            seqno: 1,
            epoch: 2,
            payload_hash: Hash128([0x01; 16]),
            parent_hash: Hash128::ZERO,
            meta: meta.clone(),
        };
        let p_new = DecodedConfigPage {
            seqno: 3,
            epoch: 5,
            payload_hash: Hash128([0x02; 16]),
            parent_hash: Hash128([0x01; 16]),
            meta,
        };

        // When active_slot is None, active_decoded_page falls back to max (seqno, epoch).
        let rep = InspectedReplica {
            path: "/dev/sdz".into(),
            source_kind: "partition_or_raw".into(),
            disk_guid: None,
            part_uuid: Some(Guid([0x55; 16]).to_string()),
            slice_offset_bytes: None,
            slice_len_bytes: None,
            device_len_bytes: CONFIG_MIN_BYTES,
            active_slot: None,
            stale: None,
            slots: [
                InspectedSlot {
                    slot: "A",
                    offset_bytes: 0,
                    detail: InspectedSlotDetail::Valid(p_old),
                },
                InspectedSlot {
                    slot: "B",
                    offset_bytes: CONFIG_SLOT_BYTES,
                    detail: InspectedSlotDetail::Valid(p_new),
                },
            ],
        };
        let picked = active_decoded_page(&rep).expect("fallback must pick highest valid slot");
        assert_eq!(picked.seqno, 3);
        assert_eq!(picked.epoch, 5);

        // Rendering formats has_config=false and intent_part_uuid=... properly.
        let out_with_meta = InspectConfigOutput {
            target: "/dev/sdz".into(),
            replicas: vec![rep],
            missing_members: Vec::new(),
        };
        let text = format_inspect_config(&out_with_meta, RenderStyle::PLAIN);
        assert!(text.contains("has_config=false"), "got:\n{text}");
        assert!(
            text.contains(&format!("intent_part_uuid={intent_uuid}")),
            "got:\n{text}"
        );

        // Zero valid pages across all replicas leaves stale annotations untouched.
        let mut all_invalid = vec![InspectedReplica {
            path: "/dev/sdy".into(),
            source_kind: "gpt_meta_partition".into(),
            disk_guid: None,
            part_uuid: Some(Guid([0x66; 16]).to_string()),
            slice_offset_bytes: None,
            slice_len_bytes: None,
            device_len_bytes: CONFIG_MIN_BYTES,
            active_slot: None,
            stale: None,
            slots: [
                build_slot(0, SlotInspectStatus::Blank),
                build_slot(
                    1,
                    SlotInspectStatus::Invalid {
                        reason: "bad magic".into(),
                    },
                ),
            ],
        }];
        annotate_retired_replicas(&mut all_invalid);
        assert_eq!(all_invalid[0].stale, None);

        // Stale replica with no valid slot renders the no-valid-slot tag.
        all_invalid[0].stale = Some(ReplicaStaleStatus {
            reason: "not_in_active_config".into(),
            replica_seqno: None,
            active_seqno: 7,
        });
        let stale_text = format_inspect_config(
            &InspectConfigOutput {
                target: "fallbackpool".into(),
                replicas: all_invalid,
                missing_members: Vec::new(),
            },
            RenderStyle::PLAIN,
        );
        assert!(
            stale_text.contains("[STALE: no valid slot, not in active seqno=7 config]"),
            "got:\n{stale_text}"
        );
        assert!(stale_text.contains("INVALID"), "got:\n{stale_text}");
        assert!(stale_text.contains("bad magic"), "got:\n{stale_text}");
    }
}
