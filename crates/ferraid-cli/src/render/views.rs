use std::fmt::Write as _;

use ferraid_control::control::errors::ExitClass;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState};
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{ActionPlan, PlanImpact, StatusInfo, VdevMount};
use serde::Serialize;

use super::{Align, RenderStyle, Table, config_placement_str, human_bytes, pool_locality_str};

// ---- Multi-pool POOLS table & JSON summary ---------------------------------

fn serialize_guid_hex<S>(guid: &Guid, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&guid.to_hex())
}

fn serialize_exit_class<S>(class: &ExitClass, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_u8(class.code())
}

/// Unified pool summary powering both the `POOLS` table (`format_pools_table`)
/// and `--json` (`ferraid status --all --json` / `ferraid pool list --json`).
#[derive(Debug, Clone, Serialize)]
pub struct PoolSummary {
    pub name: String,
    #[serde(serialize_with = "serialize_guid_hex")]
    pub guid: Guid,
    pub status: String,
    pub locality: String,
    #[serde(skip)]
    pub health_kind: PoolHealthBadge,
    pub health: String,
    pub scheme: String,
    pub config_placement: String,
    pub disks: String,
    pub note: String,
    #[serde(serialize_with = "serialize_exit_class")]
    pub exit_code: ExitClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live: Option<StatusInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolHealthBadge {
    Ok,
    Run,
    Warn,
    Fail,
}

pub fn format_pools_table(rows: &[PoolSummary], style: RenderStyle) -> String {
    format_pools_table_with_hint(rows, style, false)
}

pub(crate) fn format_pools_table_with_hint(
    rows: &[PoolSummary],
    style: RenderStyle,
    show_scan_hint: bool,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}", style.bold("POOLS"));
    if rows.is_empty() {
        let _ = writeln!(out, "  (no ferraid pools found)");
        return out;
    }
    let mut t = Table::styled(
        &[
            "NAME",
            "GUID",
            "STATUS",
            "HEALTH",
            "SCHEME",
            "META",
            "DISKS",
            "ACTION / NOTE",
        ],
        &[
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
        ],
        style,
        true,
    );
    for r in rows {
        let health_cell = match r.health_kind {
            PoolHealthBadge::Ok => format!("{} {}", style.badge_ok(), style.green(&r.health)),
            PoolHealthBadge::Run => format!("{} {}", style.badge_run(), style.cyan(&r.health)),
            PoolHealthBadge::Warn => format!("{} {}", style.badge_warn(), style.amber(&r.health)),
            PoolHealthBadge::Fail => format!("{} {}", style.badge_fail(), style.red(&r.health)),
        };
        t.row(vec![
            style.bold(&r.name),
            r.guid.short_hex().to_string(),
            r.status.clone(),
            health_cell,
            r.scheme.clone(),
            r.config_placement.clone(),
            r.disks.clone(),
            r.note.clone(),
        ]);
    }
    t.write_to(&mut out);
    if show_scan_hint {
        let _ = writeln!(
            out,
            "hint: pass --scan-disks (as root) to probe block devices for stopped/foreign pools"
        );
    }
    out
}

// ---- ActionPlan & Busy-Mount Refusal ---------------------------------------

pub fn format_action_plan(plan: &ActionPlan, style: RenderStyle) -> String {
    let mut out = String::new();
    let fp = plan
        .target_fingerprint
        .get(..12)
        .unwrap_or(plan.target_fingerprint.as_str());
    let _ = writeln!(
        out,
        "{}  {} (seqno {}, fp {fp}...)",
        style.bold("PLAN"),
        plan.summary,
        plan.config_seqno
    );
    if !plan.impacts.is_empty() {
        let _ = writeln!(out, "  {}", style.bold("IMPACTS"));
        for imp in &plan.impacts {
            let bullet = if style.unicode { "•" } else { "*" };
            match imp {
                PlanImpact::DestroysData { device, detail } => {
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} -- {detail}",
                        style.red(bullet),
                        style.red("DestroysData")
                    );
                }
                PlanImpact::ForeignSignature { device, signature } => {
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} carries {signature}",
                        style.amber(bullet),
                        style.amber("ForeignSignature")
                    );
                }
                PlanImpact::AdoptsExistingData { device, fstype } => {
                    let fs = fstype.as_deref().unwrap_or("existing data");
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} ({fs}, read-only adoption)",
                        style.cyan(bullet),
                        style.cyan("AdoptsExistingData")
                    );
                }
                PlanImpact::MountedVdev { vdev, mounts } => {
                    let mpts: Vec<&str> = mounts.iter().map(|m| m.mountpoint.as_str()).collect();
                    let _ = writeln!(
                        out,
                        "    {} {}: {vdev} mounted at {}",
                        style.red(bullet),
                        style.red("MountedVdev"),
                        mpts.join(", ")
                    );
                }
                PlanImpact::FullParityResync { bytes } => {
                    let _ = writeln!(
                        out,
                        "    {} FullParityResync: marks all regions dirty ({} resync on next `ferraid up`)",
                        style.amber(bullet),
                        human_bytes(*bytes)
                    );
                }
                PlanImpact::PartialParityResync {
                    bytes,
                    start_offset,
                } => {
                    let _ = writeln!(
                        out,
                        "    {} PartialParityResync: marks tail regions from {} dirty ({} resync on next `ferraid up`)",
                        style.amber(bullet),
                        human_bytes(*start_offset),
                        human_bytes(*bytes)
                    );
                }
                PlanImpact::ZeroFillsDevice { device, bytes } => {
                    let _ = writeln!(
                        out,
                        "    {} ZeroFillsDevice: {device} -- offline zero-fill of {} before config commit",
                        style.cyan(bullet),
                        human_bytes(*bytes)
                    );
                }
                PlanImpact::PreclearedDataWarning { device } => {
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} -- skips zeroing; any non-zero payload bytes will silently invalidate existing parity",
                        style.amber(bullet),
                        style.amber("PreclearedDataWarning")
                    );
                }
                PlanImpact::DegradesRedundancy {
                    remaining_fault_tolerance,
                } => {
                    let _ = writeln!(
                        out,
                        "    {} DegradesRedundancy: remaining fault tolerance = {remaining_fault_tolerance}",
                        style.amber(bullet)
                    );
                }
                PlanImpact::SingleConfigCopyWarning { parity_count } => {
                    let _ = writeln!(
                        out,
                        "    {} SingleConfigCopyWarning: host-only pool with P={parity_count} has only 1 config copy",
                        style.amber(bullet)
                    );
                }
            }
        }
    }

    let req = &plan.required_confirmations;
    let mut flags = Vec::new();
    if req.adopt {
        flags.push("--keep-existing-data".to_string());
    }
    if req.force {
        flags.push("--force".to_string());
    }
    if let Some(ref cp) = req.confirm_pool {
        flags.push(format!("--confirm-pool {cp}"));
    }
    if !flags.is_empty() {
        let _ = writeln!(
            out,
            "  {} {}",
            style.amber("REQUIRED FLAGS:"),
            flags.join(" ")
        );
    }
    out
}

/// Format the busy-mount refusal table for `ferraid down <pool>` (exit `3`).
pub fn format_mounted_vdevs_refusal(
    pool: &str,
    vdevs: &[(String, Vec<VdevMount>)],
    style: RenderStyle,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}",
        style.red(&format!("pool '{pool}' has mounted volumes (exit 3)"))
    );
    let mut t = Table::styled(
        &["VOLUME", "SOURCE", "MOUNT", "FS", "MODE"],
        &[
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
        ],
        style,
        false,
    );
    for (vdev_name, mounts) in vdevs {
        for m in mounts {
            t.row(vec![
                vdev_name.clone(),
                m.source.clone(),
                m.mountpoint.clone(),
                m.fstype.clone(),
                if m.read_only { "ro" } else { "rw" }.into(),
            ]);
        }
    }
    t.write_to(&mut out);
    let _ = writeln!(
        out,
        "hint: unmount volumes first; re-running with --force detaches live block devices \
         under mounted filesystems (risking filesystem errors or data loss)"
    );
    out
}

// ---- Detailed offline pool view --------------------------------------------

pub(crate) struct OfflinePoolView<'a> {
    pub(crate) array_guid: Guid,
    pub(crate) meta: &'a ArrayMeta,
    pub(crate) seqno: u64,
    pub(crate) locality: PoolLocality,
    pub(crate) daemon: &'a str,
    pub(crate) config_redundancy_warning: Option<&'a str>,
    pub(crate) member_paths: &'a std::collections::BTreeMap<Guid, String>,
    pub(crate) scanned: bool,
    pub(crate) style: RenderStyle,
}

pub(crate) fn format_offline_pool(view: &OfflinePoolView<'_>) -> String {
    let mut out = String::new();
    let meta = view.meta;
    let style = view.style;
    let _ = writeln!(
        out,
        "pool {} (guid {}, config seqno {})",
        style.bold(&meta.array_name),
        view.array_guid.short_hex(),
        view.seqno
    );
    let locality_str = match view.locality {
        PoolLocality::Foreign => style.amber(pool_locality_str(view.locality)),
        PoolLocality::LocalCorrupt => style.red(pool_locality_str(view.locality)),
        PoolLocality::Local => pool_locality_str(view.locality).to_string(),
    };
    let _ = writeln!(
        out,
        "  placement: {}   locality: {}",
        config_placement_str(meta.config_placement),
        locality_str
    );
    match view.locality {
        PoolLocality::Foreign => {
            let _ = writeln!(
                out,
                "  hint: foreign pool not registered locally -- run `ferraid pool import {}` to import it",
                meta.array_name
            );
        }
        PoolLocality::LocalCorrupt => {
            let _ = writeln!(
                out,
                "  hint: local config.img is corrupt or empty -- inspect with `ferraid inspect-config` or re-import with `ferraid pool import --force {}`",
                meta.array_name
            );
        }
        PoolLocality::Local => {}
    }
    let _ = writeln!(out, "  daemon: {}", view.daemon);
    if let Some(warn) = view.config_redundancy_warning {
        let _ = writeln!(out, "  {} {warn}", style.amber("WARNING:"));
    }
    let not_scanned = !view.scanned && view.member_paths.is_empty();
    let missing_label = if not_scanned {
        "(not scanned)"
    } else {
        "(device not found)"
    };
    for m in &meta.members {
        let found = view
            .member_paths
            .get(&m.part_uuid.as_guid())
            .cloned()
            .unwrap_or_else(|| missing_label.to_string());
        let state_str = match m.state {
            MemberState::Ok => style.green(crate::cli::state_str(m.state)),
            MemberState::Failed => style.red(crate::cli::state_str(m.state)),
        };
        let epoch_tag = if m.role() == MemberRole::Parity {
            format!(" epoch={}", m.parity_epoch())
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {} [{}] {}{epoch_tag} guid {}  {}",
            m.label(),
            crate::cli::role_str(m.role()),
            state_str,
            m.part_uuid.short_hex(),
            style.dim(&found),
        );
    }
    if not_scanned {
        let _ = writeln!(
            out,
            "  hint: devices not probed; pass --scan-disks (as root) to locate member block devices"
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MetaPartUuid,
        PayloadPartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::collections::BTreeMap;

    #[test]
    fn format_offline_pool_renders_local_corrupt_locality_and_force_import_hint() {
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(Guid([0x55; 16])).unwrap(),
            array_name: PoolName::new("damaged").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(Guid([0x11; 16])).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    Some(MetaPartUuid::try_from(Guid([0x21; 16])).unwrap()),
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(Guid([0x12; 16])).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    Some(MetaPartUuid::try_from(Guid([0x22; 16])).unwrap()),
                    None,
                ),
            ],
        };
        let paths = BTreeMap::new();
        let text = format_offline_pool(&OfflinePoolView {
            array_guid: meta.array_guid.as_guid(),
            meta: &meta,
            seqno: 3,
            locality: PoolLocality::LocalCorrupt,
            daemon: "stopped",
            config_redundancy_warning: None,
            member_paths: &paths,
            scanned: true,
            style: RenderStyle::PLAIN,
        });
        assert!(text.contains("LOCAL (corrupt config.img)"), "got:\n{text}");
        assert!(
            text.contains("ferraid pool import --force damaged"),
            "got:\n{text}"
        );
    }
}
