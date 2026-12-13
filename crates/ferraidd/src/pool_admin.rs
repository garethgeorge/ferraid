//! OFFLINE pool administration: `add` (grow the array with fresh data
//! disks) and `remove` (drop a parity member or a failed member). Both run
//! only while no daemon serves the pool — like `create`, everything is
//! synchronous [`FileDev`] IO driven with `smol::block_on`.
//!
//! Crash-safety ordering (both verbs): all parity intent logs are marked
//! ALL-DIRTY, durably, **before** the config commit — the canonical
//! statement of the invariant (and why the reverse order is a
//! silent-corruption bug) lives in the [`crate::member_format`] module doc.
//! A geometry change of the intent log itself (region count grew) is
//! handled by recreating the log; the daemon's open path treats a params
//! mismatch as "no valid log" and recreates it all-dirty.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::ConfigMirror;
use ferraid_common::file_dev::FileDev;
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState};
use ferraid_common::meta_region::{META_RESERVE_BYTES, MetaGeometry, probe_anchor};

use crate::member_format::{
    self, data_geometry, format_parity_intent, generate_guid, write_member_anchor,
};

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

fn open_locked_file(path: &Path) -> Result<FileDev> {
    FileDev::open_locked(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::WouldBlock {
            anyhow::anyhow!(
                "device {} is locked by another running ferraid process",
                path.display()
            )
        } else {
            anyhow::Error::from(e).context(format!("open {}", path.display()))
        }
    })
}

/// Open `pool` offline from explicit member device paths: probe every
/// anchor, require a single array, assemble the mirrored config, roll forward
/// ONLY onto active `Ok` members (never mutating `Failed` or ejected disks),
/// and verify the config's `array_name` matches.
pub fn open_pool(pool: &str, devices: &[PathBuf]) -> Result<LocatedPool> {
    // The probe/agree algorithm is shared with the online `discovery::assemble`
    // path — one on-disk encoding of "a valid ferraid pool", driven here over
    // `FileDev` with `BlockOnDriver`.
    let probed = crate::discovery::probe_pool(
        devices,
        "no member devices given",
        &crate::discovery::BlockOnDriver,
        open_locked_file,
        Some(pool),
        false,
        |members| {
            // Offline addressing: name the FIRST device carrying a foreign
            // array (the same single-line message this path has always used).
            let array_guid = members[0].anchor.array_guid;
            let (path, guid) = members
                .iter()
                .find(|m| m.anchor.array_guid != array_guid)
                .map(|m| (m.path.clone(), m.anchor.array_guid))
                .expect("multi-array error only fires on a mismatch");
            anyhow::anyhow!(
                "the given devices belong to different arrays ({} carries {})",
                path.display(),
                guid
            )
        },
    )?;

    let active_guids: BTreeSet<Guid> = probed
        .meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .map(|m| m.guid)
        .collect();
    let mut mirror = probed.mirror;
    mirror.retain_disks(|i| active_guids.contains(&probed.members[i].anchor.disk_guid));
    smol::block_on(mirror.roll_forward())
        .map_err(|e| anyhow::anyhow!("roll forward mirrored config: {e}"))?;

    let disks: BTreeMap<Guid, LocatedDisk> = probed
        .members
        .into_iter()
        .map(|m| {
            (
                m.anchor.disk_guid,
                LocatedDisk {
                    path: m.path,
                    dev: m.dev,
                    geom: m.geom,
                },
            )
        })
        .collect();
    Ok(LocatedPool {
        meta: probed.meta,
        seqno: probed.seqno,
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

/// Recreate every located `state: ok` parity member's intent log (except
/// `exclude`, if given) ALL-DIRTY with `iparams` (the geometry for the NEW
/// config). Returns how many logs were rewritten. Callers run this BEFORE
/// their config commit — the ordering invariant is stated in the
/// [`crate::member_format`] module doc.
fn mark_all_parity_dirty(
    lp: &LocatedPool,
    iparams: &ferraid_common::intent::IntentParams,
    exclude: Option<Guid>,
) -> Result<usize> {
    let mut rewritten = 0usize;
    for m in &lp.meta.members {
        if m.role != MemberRole::Parity || m.state != MemberState::Ok || Some(m.guid) == exclude {
            continue;
        }
        let Some(d) = lp.disks.get(&m.guid) else {
            continue; // caught earlier by require_ok_members_present
        };
        let window = d
            .geom
            .intent_window(d.dev.clone())
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", m.name))?;
        // Recreate rather than open+mark: the region COUNT may have changed
        // with the new geometry, and every region must be dirty anyway.
        // `format_parity_intent` is durable on return.
        smol::block_on(format_parity_intent(window, iparams))
            .with_context(|| format!("recreate intent log on {}", m.name))?;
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
    // Reject duplicate devices among `new_data` and against existing members.
    let mut seen_devs: BTreeSet<PathBuf> = lp
        .disks
        .values()
        .map(|d| std::fs::canonicalize(&d.path).unwrap_or_else(|_| d.path.clone()))
        .collect();
    for path in new_data {
        let canon = std::fs::canonicalize(path)
            .with_context(|| format!("resolve device path {}", path.display()))?;
        if !seen_devs.insert(canon.clone()) {
            bail!(
                "duplicate device {} (resolves to {}): each new disk must be distinct from \
                 existing members and other new disks",
                path.display(),
                canon.display()
            );
        }
    }

    let mut new_disks: Vec<NewDisk> = Vec::with_capacity(new_data.len());
    for (next_index, path) in (first_index..).zip(new_data.iter()) {
        let dev = open_locked_file(path)?;
        if smol::block_on(probe_anchor(&dev))
            .map_err(|e| anyhow::anyhow!("probe {}: {e}", path.display()))?
            .is_some()
        {
            bail!(
                "{} already carries a ferraid member anchor; refusing to overwrite it",
                path.display()
            );
        }
        let geom = data_geometry(dev.len_bytes()).map_err(|e| {
            anyhow::anyhow!(
                "{}: {e} (needs > {} bytes for its tail metadata reserve)",
                path.display(),
                META_RESERVE_BYTES
            )
        })?;
        new_disks.push(NewDisk {
            name: format!("d{next_index}"),
            guid: generate_guid()?,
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
        smol::block_on(write_member_anchor(
            &d.dev,
            &d.geom,
            array_guid,
            d.guid,
            MemberRole::Data,
        ))
        .map_err(|e| anyhow::anyhow!("write anchor on {}: {e}", d.path.display()))?;
    }

    // 2. All parity intent logs all-dirty — BEFORE the config commit (the
    //    ordering invariant, stated in the `member_format` module doc).
    let iparams =
        member_format::intent_params(array_guid.uuid16(), lp.meta.region_size, parity_cover);
    let parity_marked = mark_all_parity_dirty(&lp, &iparams, None)?;

    // 3. Commit the config update to old + new disks.
    let extra: Vec<(FileDev, MetaGeometry)> =
        new_disks.iter().map(|d| (d.dev.clone(), d.geom)).collect();
    let fanout = fanout_disks(&lp, None, &extra);
    lp.mirror.set_disks(fanout);
    let members: Vec<MemberMeta> = new_disks
        .iter()
        .map(|d| {
            MemberMeta::legacy_tail(
                d.guid,
                d.name.clone(),
                MemberRole::Data,
                MemberState::Ok,
                d.geom,
            )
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
    let target = lp
        .meta
        .resolve_member_spec(spec)
        .map_err(|e| anyhow::anyhow!(e))?;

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

    // Removing ANY member (data OR parity) changes (N, P) or shifts positional
    // parity indices (and P=2->1 switches RS to XOR; P=3->2 changes Leopard-RS
    // FFT order), invalidating existing parity bytes: unconditionally mark
    // every REMAINING writable parity log all-dirty BEFORE the config commit.
    let parity_resync = true;
    {
        let data_usables: Vec<u64> = lp
            .meta
            .members_of(MemberRole::Data)
            .filter(|m| m.guid != target.guid)
            .map(|m| m.effective_usable())
            .collect();
        let layout = ArrayLayout::new(
            lp.meta.granule_size,
            lp.meta.region_size,
            data_after as u32,
            parity_after as u32,
        )
        .map_err(|e| anyhow::anyhow!("invalid geometry after remove: {e}"))?;
        let parity_cover = layout.required_parity_len(data_usables);
        let iparams = member_format::intent_params(
            lp.meta.array_guid.uuid16(),
            lp.meta.region_size,
            parity_cover,
        );
        mark_all_parity_dirty(&lp, &iparams, Some(target.guid))?;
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
    let mut candidates: Vec<PathBuf> = extra.iter().map(|p| p.to_path_buf()).collect();
    candidates.extend(crate::cli::candidate_sockets(pool));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::member_format::{config_slot_bytes, open_parity_intent, parity_geometry};
    use crate::pool_create::format_pool;
    use ferraid_common::config_store::read_best;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_admin_{}_{}_{tag}", std::process::id(), id));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    const DATA_LEN: u64 = META_RESERVE_BYTES + (1 << 20);
    const PARITY_LEN: u64 = META_RESERVE_BYTES + (16 << 20);
    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;

    #[test]
    fn remove_parity_marks_remaining_parity_all_dirty() {
        let dir = TmpDir::new("rmparity");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1] {
            make_disk(p, DATA_LEN);
        }
        for p in [&p0, &p1] {
            make_disk(p, PARITY_LEN);
        }
        let created = format_pool(
            "tank",
            &[d0.clone(), d1.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
        )
        .unwrap();

        // Pretend p0 was clean-settled before removing p1 (so we verify
        // remove_disk actively rewrites p0's intent log all-dirty).
        {
            let dev = FileDev::open(&p0, true).unwrap();
            let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
            let window = geom.intent_window(dev).unwrap();
            let intent = smol::block_on(open_parity_intent(
                window,
                created.array_guid.uuid16(),
                None,
            ))
            .unwrap()
            .expect("valid intent");
            let all: Vec<u64> = intent.dirty_regions();
            smol::block_on(intent.clear_dirty(&all)).unwrap();
            smol::block_on(intent.set_clean_shutdown()).unwrap();
            assert!(intent.was_clean_shutdown());
            assert!(intent.dirty_regions().is_empty());
        }

        // Remove p1 (P=2 -> P=1 shifts RS to XOR): p0 MUST be marked all-dirty.
        let rep = remove_disk(
            "tank",
            &[d0.clone(), d1.clone(), p0.clone(), p1.clone()],
            "p1",
        )
        .unwrap();
        assert_eq!(rep.removed.name, "p1");
        assert!(rep.parity_resync, "parity removal must require full resync");

        let dev = FileDev::open(&p0, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let intent = smol::block_on(open_parity_intent(
            window,
            created.array_guid.uuid16(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, created.regions_to_sync);
    }

    #[test]
    fn remove_with_second_absent_failed_data_member_does_not_panic() {
        let dir = TmpDir::new("twofailed");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let d2 = dir.join("d2.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &d2] {
            make_disk(p, DATA_LEN);
        }
        for p in [&p0, &p1] {
            make_disk(p, PARITY_LEN);
        }
        format_pool(
            "tank",
            &[d0.clone(), d1.clone(), d2.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
        )
        .unwrap();

        // Mark BOTH d1 and d2 as Failed in the committed config.
        {
            let mut lp = open_pool(
                "tank",
                &[d0.clone(), d1.clone(), d2.clone(), p0.clone(), p1.clone()],
            )
            .unwrap();
            let fanout = fanout_disks(&lp, None, &[]);
            lp.mirror.set_disks(fanout);
            smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.name == "d1" || mm.name == "d2" {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
        }

        // Now remove d1 while BOTH d1 and d2 are absent from member_devices.
        // Previously this panicked indexing `lp.disks[&d2.guid]`.
        let rep = remove_disk("tank", &[d0.clone(), p0.clone(), p1.clone()], "d1").unwrap();
        assert_eq!(rep.removed.name, "d1");
        assert!(rep.parity_resync);

        let lp = open_pool("tank", &[d0, p0, p1]).unwrap();
        let names: Vec<&str> = lp.meta.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["d0", "d2", "p0", "p1"]);
    }

    #[test]
    fn open_pool_skips_roll_forward_on_failed_disk() {
        let dir = TmpDir::new("norollfailed");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DATA_LEN);
        make_disk(&d1, DATA_LEN);
        make_disk(&p0, PARITY_LEN);
        let created = format_pool(
            "tank",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
        )
        .unwrap();

        // Mark d1 Failed and commit ONLY to [d0, p0], leaving d1 at seqno 1.
        {
            let mut lp = open_pool("tank", &[d0.clone(), d1.clone(), p0.clone()]).unwrap();
            let d1_guid = lp
                .meta
                .members
                .iter()
                .find(|m| m.name == "d1")
                .unwrap()
                .guid;
            let fanout = fanout_disks(&lp, Some(d1_guid), &[]);
            lp.mirror.set_disks(fanout);
            let seq = smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.guid == d1_guid {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
            assert_eq!(seq, 2);
        }

        // Re-open the pool with d1 still attached; roll_forward must NOT touch d1.
        let lp = open_pool("tank", &[d0, d1.clone(), p0]).unwrap();
        assert_eq!(lp.seqno, 2);
        drop(lp);

        let dev = FileDev::open(&d1, false).unwrap();
        let anchor = smol::block_on(probe_anchor(&dev)).unwrap().unwrap();
        let geom =
            MetaGeometry::from_meta_len(dev.len_bytes(), anchor.meta_len, config_slot_bytes())
                .unwrap();
        let doc = smol::block_on(read_best(&dev, &geom, Some(&created.array_guid)))
            .unwrap()
            .expect("d1 config still readable");
        assert_eq!(
            doc.seqno, 1,
            "Failed member d1 must NOT be rolled forward during open_pool"
        );
    }

    #[test]
    fn add_data_disks_rejects_duplicate_paths() {
        let dir = TmpDir::new("adddup");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d1 = dir.join("d1.img");
        make_disk(&d0, DATA_LEN);
        make_disk(&p0, PARITY_LEN);
        make_disk(&d1, DATA_LEN);
        format_pool(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
        )
        .unwrap();

        // Duplicate within new_data.
        let err = add_data_disks("tank", &[d0.clone(), p0.clone()], &[d1.clone(), d1.clone()])
            .err()
            .expect("duplicate new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        // Existing member passed again as new_data.
        let err = add_data_disks("tank", &[d0.clone(), p0.clone()], &[d0])
            .err()
            .expect("existing member as new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }
}
