//! OFFLINE pool administration: `add` (grow the array with fresh data
//! disks) and `remove` (drop a parity member or a failed member). Both run
//! only while no daemon serves the pool — like `create`, everything is
//! synchronous [`FileDev`] IO driven with `smol::block_on`.
//!
//! Crash-safety ordering (both verbs): anything that invalidates existing
//! parity (a change of N — the data-disk count — changes the RS
//! coefficients, making EVERY parity byte stale) marks every writable parity
//! disk's intent log ALL-DIRTY **before** the config commit. A crash between
//! the two leaves the OLD config with all-dirty parity: the next start runs
//! a full (wasted but correct) resync and the operator re-runs the verb. The
//! reverse order would let a new-N config trust old-N parity — silent
//! corruption. A geometry change of the intent log itself (region count
//! grew) is handled by recreating the log; the daemon's open path treats a
//! params mismatch as "no valid log" and recreates it all-dirty.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::ConfigMirror;
use ferraid_common::file_dev::FileDev;
use ferraid_common::intent::IntentLog;
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState};
use ferraid_common::meta_region::{Anchor, DATA_META_BYTES, MetaGeometry, probe_anchor};

use crate::create_cmd::{self, config_slot_bytes};

/// A pool opened OFFLINE from explicit member device paths: the agreed
/// config plus an open handle per located member disk.
pub struct LocatedPool {
    /// The adopted (highest-seqno) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// The config mirror over the located disks (callers re-`set_disks`
    /// before committing an update).
    pub mirror: ConfigMirror<FileDev>,
    /// Located member disks by member GUID.
    pub disks: BTreeMap<Guid, LocatedDisk>,
}

/// One located member disk (open read-write).
pub struct LocatedDisk {
    pub path: PathBuf,
    pub dev: FileDev,
    pub geom: MetaGeometry,
}

/// Open `pool` offline from explicit member device paths: probe every
/// anchor, require a single array, assemble the mirrored config, and verify
/// the config's `array_name` matches.
pub fn open_pool(pool: &str, devices: &[PathBuf]) -> Result<LocatedPool> {
    anyhow::ensure!(!devices.is_empty(), "no member devices given");

    let mut probed: Vec<(PathBuf, Anchor, FileDev, MetaGeometry)> = Vec::new();
    for path in devices {
        let dev = FileDev::open(path, true).with_context(|| format!("open {}", path.display()))?;
        let anchor = smol::block_on(probe_anchor(&dev))
            .map_err(|e| anyhow::anyhow!("probe {}: {e}", path.display()))?;
        let Some(anchor) = anchor else {
            bail!(
                "{} is not a ferraid member (no valid anchor page)",
                path.display()
            );
        };
        let geom =
            MetaGeometry::from_meta_len(dev.len_bytes(), anchor.meta_len, config_slot_bytes())
                .map_err(|e| {
                    anyhow::anyhow!(
                        "{}: anchor meta_len {} invalid: {e}",
                        path.display(),
                        anchor.meta_len
                    )
                })?;
        probed.push((path.clone(), anchor, dev, geom));
    }

    let array_guid = probed[0].1.array_guid;
    for (path, anchor, _, _) in &probed {
        if anchor.array_guid != array_guid {
            bail!(
                "the given devices belong to different arrays ({} carries {})",
                path.display(),
                anchor.array_guid
            );
        }
    }

    let mirror_input: Vec<(FileDev, MetaGeometry)> = probed
        .iter()
        .map(|(_, _, dev, geom)| (dev.clone(), *geom))
        .collect();
    let (mirror, _report) = smol::block_on(ConfigMirror::assemble(mirror_input, Some(&array_guid)))
        .map_err(|e| anyhow::anyhow!("assemble mirrored config: {e}"))?;
    let meta = mirror.current();
    if meta.array_name != pool {
        bail!(
            "the given devices belong to pool '{}', not '{pool}'",
            meta.array_name
        );
    }

    let disks: BTreeMap<Guid, LocatedDisk> = probed
        .into_iter()
        .map(|(path, anchor, dev, geom)| (anchor.disk_guid, LocatedDisk { path, dev, geom }))
        .collect();
    let seqno = mirror.seqno();
    Ok(LocatedPool {
        meta,
        seqno,
        mirror,
        disks,
    })
}

/// Require every `state: ok` member (except `skip`, if given) to be among
/// the located disks: offline commits and parity-intent updates must reach
/// all of them.
fn require_ok_members_present(lp: &LocatedPool, skip: Option<Guid>) -> Result<()> {
    for m in &lp.meta.members {
        if m.state == MemberState::Ok && Some(m.guid) != skip && !lp.disks.contains_key(&m.guid) {
            bail!(
                "member {} ({}) is not among the given/scanned devices; every ok member \
                 must be attached for offline pool changes",
                m.name,
                m.guid
            );
        }
    }
    Ok(())
}

/// The mirror fan-out set for a commit: every located `state: ok` member,
/// minus `exclude`, plus `extra`.
fn fanout_disks(
    lp: &LocatedPool,
    exclude: Option<Guid>,
    extra: &[(FileDev, MetaGeometry)],
) -> Vec<(FileDev, MetaGeometry)> {
    let mut out: Vec<(FileDev, MetaGeometry)> = lp
        .meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok && Some(m.guid) != exclude)
        .filter_map(|m| lp.disks.get(&m.guid))
        .map(|d| (d.dev.clone(), d.geom))
        .collect();
    out.extend(extra.iter().cloned());
    out
}

/// Recreate every located `state: ok` parity member's intent log ALL-DIRTY
/// with `iparams` (the geometry for the NEW config). Returns how many logs
/// were rewritten.
fn mark_all_parity_dirty(
    lp: &LocatedPool,
    iparams: &ferraid_common::intent::IntentParams,
) -> Result<usize> {
    let mut rewritten = 0usize;
    for m in &lp.meta.members {
        if m.role != MemberRole::Parity || m.state != MemberState::Ok {
            continue;
        }
        let Some(d) = lp.disks.get(&m.guid) else {
            continue; // caught earlier by require_ok_members_present
        };
        let window = d
            .geom
            .intent_window(d.dev.clone())
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", m.name))?;
        smol::block_on(async {
            // Recreate rather than open+mark: the region COUNT may have
            // changed with the new geometry, and every region must be dirty
            // anyway. `IntentLog::create` + `mark_dirty` are each durable.
            let log = IntentLog::create(window, iparams.clone())
                .await
                .with_context(|| format!("recreate intent log on {}", m.name))?;
            log.mark_dirty(0..iparams.region_count())
                .await
                .with_context(|| format!("mark all regions dirty on {}", m.name))?;
            Ok::<(), anyhow::Error>(())
        })?;
        rewritten += 1;
    }
    Ok(rewritten)
}

/// What [`add_data_disks`] did, for the CLI to print.
pub struct AddReport {
    /// `(member name, guid, path)` per added disk, in CLI order.
    pub added: Vec<(String, Guid, PathBuf)>,
    /// Parity disks whose intent logs were reset all-dirty.
    pub parity_marked: usize,
    /// Regions per parity disk that the next start will resync (all of them).
    pub regions_to_sync: u64,
    /// The committed config seqno.
    pub seqno: u64,
}

/// OFFLINE `add`: append fresh data disks to `pool`.
///
/// Flow: anchor the new disks (fresh GUIDs, names continuing the `dN`
/// sequence), validate that every parity disk still covers the new maximum
/// data usable length, mark ALL parity intent regions dirty (N changed ⇒ RS
/// coefficients changed ⇒ every parity byte is stale), and only then commit
/// the config update to old + new disks. The next start's `recover()`
/// performs the full parity resync.
pub fn add_data_disks(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
) -> Result<AddReport> {
    anyhow::ensure!(!new_data.is_empty(), "no data disks given to add");
    let mut lp = open_pool(pool, member_devices)?;
    require_ok_members_present(&lp, None)?;
    for m in &lp.meta.members {
        if m.role == MemberRole::Data && m.state == MemberState::Failed {
            bail!(
                "data member {} ({}) is marked failed; replace or remove it before \
                 growing the array",
                m.name,
                m.guid
            );
        }
    }

    // Open the new disks: they must be blank (no ferraid anchor) and big
    // enough for the fixed data tail reserve.
    struct NewDisk {
        name: String,
        guid: Guid,
        path: PathBuf,
        dev: FileDev,
        geom: MetaGeometry,
    }
    // Names continue the `dN` sequence past the highest existing index.
    let first_index = lp
        .meta
        .members_of(MemberRole::Data)
        .filter_map(|m| m.name.strip_prefix('d').and_then(|n| n.parse::<u64>().ok()))
        .max()
        .map(|n| n + 1)
        .unwrap_or_else(|| lp.meta.members_of(MemberRole::Data).count() as u64);
    let mut new_disks: Vec<NewDisk> = Vec::with_capacity(new_data.len());
    for (next_index, path) in (first_index..).zip(new_data.iter()) {
        let dev = FileDev::open(path, true).with_context(|| format!("open {}", path.display()))?;
        if smol::block_on(probe_anchor(&dev))
            .map_err(|e| anyhow::anyhow!("probe {}: {e}", path.display()))?
            .is_some()
        {
            bail!(
                "{} already carries a ferraid member anchor; refusing to overwrite it",
                path.display()
            );
        }
        let geom = MetaGeometry::data(dev.len_bytes(), DATA_META_BYTES, config_slot_bytes())
            .map_err(|e| {
                anyhow::anyhow!(
                    "{}: {e} (needs > {} bytes for its tail metadata reserve)",
                    path.display(),
                    DATA_META_BYTES
                )
            })?;
        new_disks.push(NewDisk {
            name: format!("d{next_index}"),
            guid: create_cmd::generate_guid()?,
            path: path.clone(),
            dev,
            geom,
        });
    }

    // Geometry: with the new data-disk count, every ok parity member's
    // usable prefix must still cover the (possibly larger) max data usable.
    let n_data = lp.meta.members_of(MemberRole::Data).count() + new_disks.len();
    let n_parity = lp.meta.members_of(MemberRole::Parity).count();
    let layout = ArrayLayout::new(
        lp.meta.granule_size,
        lp.meta.region_size,
        n_data as u32,
        n_parity as u32,
    )
    .map_err(|e| anyhow::anyhow!("invalid geometry after add: {e}"))?;
    let data_usables: Vec<u64> = lp
        .meta
        .members_of(MemberRole::Data)
        .map(|m| lp.disks[&m.guid].geom.usable())
        .chain(new_disks.iter().map(|d| d.geom.usable()))
        .collect();
    let parity_cover = layout.required_parity_len(data_usables);
    for m in lp.meta.members_of(MemberRole::Parity) {
        if m.state != MemberState::Ok {
            continue;
        }
        let usable = lp.disks[&m.guid].geom.usable();
        if usable < parity_cover {
            bail!(
                "parity member {} is too small for the grown array: {usable} usable bytes \
                 < required {parity_cover}; add a smaller data disk or replace the parity \
                 disk with a larger one first",
                m.name
            );
        }
    }

    // 1. Anchors on the new disks (write-once identity). A crash after this
    //    but before the config commit leaves disks that discovery warns
    //    about ("stale/ejected") — re-run `add`.
    let array_guid = lp.meta.array_guid;
    for d in &new_disks {
        smol::block_on(d.geom.write_anchor(
            &d.dev,
            &Anchor {
                array_guid,
                disk_guid: d.guid,
                meta_len: d.geom.meta_len(),
                role: MemberRole::Data,
            },
        ))
        .map_err(|e| anyhow::anyhow!("write anchor on {}: {e}", d.path.display()))?;
    }

    // 2. All parity intent logs all-dirty — BEFORE the config commit (see
    //    the module docs for the crash argument).
    let iparams = create_cmd::intent_params(array_guid.uuid16(), lp.meta.region_size, parity_cover);
    let parity_marked = mark_all_parity_dirty(&lp, &iparams)?;

    // 3. Commit the config update to old + new disks.
    let extra: Vec<(FileDev, MetaGeometry)> =
        new_disks.iter().map(|d| (d.dev.clone(), d.geom)).collect();
    let fanout = fanout_disks(&lp, None, &extra);
    lp.mirror.set_disks(fanout);
    let members: Vec<MemberMeta> = new_disks
        .iter()
        .map(|d| MemberMeta {
            guid: d.guid,
            name: d.name.clone(),
            role: MemberRole::Data,
            state: MemberState::Ok,
        })
        .collect();
    let seqno = smol::block_on(lp.mirror.update(|m| m.members.extend(members.clone())))
        .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

    Ok(AddReport {
        added: new_disks
            .into_iter()
            .map(|d| (d.name, d.guid, d.path))
            .collect(),
        parity_marked,
        regions_to_sync: iparams.region_count(),
        seqno,
    })
}

/// What [`remove_disk`] did, for the CLI to print.
pub struct RemoveReport {
    /// The removed member (as it stood in the config).
    pub removed: MemberMeta,
    /// True when the removal changed N and all parity was marked dirty (the
    /// next start performs a full resync).
    pub parity_resync: bool,
    /// The committed config seqno.
    pub seqno: u64,
}

/// OFFLINE `remove`: drop a member from `pool`'s config. v1 policy: only a
/// PARITY member, or a FAILED member of either role, may be removed —
/// removing an ok data member would orphan its data and change N. The array
/// must keep at least one data and one parity member.
pub fn remove_disk(pool: &str, member_devices: &[PathBuf], spec: &str) -> Result<RemoveReport> {
    let mut lp = open_pool(pool, member_devices)?;
    let target = crate::cli::resolve_member_spec(&lp.meta, spec).map_err(|e| anyhow::anyhow!(e))?;

    if target.role == MemberRole::Data && target.state == MemberState::Ok {
        bail!(
            "member {} is an ok data member: removing it would orphan its data and \
             change the array geometry; v1 only removes parity members or failed \
             members (fail it first if you accept losing its contents)",
            target.name
        );
    }
    let data_after = lp
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.guid != target.guid)
        .count();
    let parity_after = lp
        .meta
        .members_of(MemberRole::Parity)
        .filter(|m| m.guid != target.guid)
        .count();
    anyhow::ensure!(data_after >= 1, "cannot remove the last data member");
    anyhow::ensure!(parity_after >= 1, "cannot remove the last parity member");

    // Every OTHER ok member must be attached; the target itself may be
    // absent when it is failed.
    require_ok_members_present(&lp, Some(target.guid))?;

    // Removing a DATA member changes N ⇒ all parity is stale: mark every
    // parity log all-dirty BEFORE the config commit.
    let parity_resync = target.role == MemberRole::Data;
    if parity_resync {
        let data_usables: Vec<u64> = lp
            .meta
            .members_of(MemberRole::Data)
            .filter(|m| m.guid != target.guid)
            .map(|m| lp.disks[&m.guid].geom.usable())
            .collect();
        let layout = ArrayLayout::new(
            lp.meta.granule_size,
            lp.meta.region_size,
            data_after as u32,
            parity_after as u32,
        )
        .map_err(|e| anyhow::anyhow!("invalid geometry after remove: {e}"))?;
        let parity_cover = layout.required_parity_len(data_usables);
        let iparams = create_cmd::intent_params(
            lp.meta.array_guid.uuid16(),
            lp.meta.region_size,
            parity_cover,
        );
        mark_all_parity_dirty(&lp, &iparams)?;
    }

    // Commit: drop the member and any replacement records touching it; fan
    // out to every remaining ok member.
    let fanout = fanout_disks(&lp, Some(target.guid), &[]);
    lp.mirror.set_disks(fanout);
    let guid = target.guid;
    let seqno = smol::block_on(lp.mirror.update(|m| {
        m.members.retain(|mm| mm.guid != guid);
        m.replacements.retain(|r| r.old != guid && r.new != guid);
    }))
    .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

    Ok(RemoveReport {
        removed: target,
        parity_resync,
        seqno,
    })
}

/// True when a daemon is already serving `pool` on either conventional
/// socket path (offline verbs refuse to run then). `extra` sockets (e.g. an
/// explicit `--socket`) are checked too.
pub fn pool_daemon_running(pool: &str, extra: &[&Path]) -> Option<PathBuf> {
    let run = PathBuf::from(format!("/run/ferraid/{pool}.sock"));
    let tmp = PathBuf::from(format!("/tmp/ferraid-{pool}.sock"));
    let mut candidates: Vec<PathBuf> = extra.iter().map(|p| p.to_path_buf()).collect();
    candidates.push(run);
    candidates.push(tmp);
    for sock in candidates {
        if matches!(
            crate::ipc::request(&sock, &ferraid_common::rpc::RpcRequest::Ping),
            Ok(ferraid_common::rpc::RpcResponse::Pong)
        ) {
            return Some(sock);
        }
    }
    None
}
