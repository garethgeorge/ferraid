//! Pool discovery/assembly from explicit device paths: probe every disk's
//! identity anchor, agree on the mirrored config document, and classify each
//! config member against the disks actually present.
//!
//! Runs on the coordinator thread (before any IO is served): `UringDev` is
//! thread-local (`Rc`-based), so a [`PoolAssembly`] never crosses threads.
//! Anchor probes and the config-mirror reads park on the coordinator's own
//! reactor ring (via [`probe_pool`] + [`RingDriver`]); the returned member
//! handles are `UringDev`s on that reactor.
//!
//! The generic [`probe_pool`] (anchor-probe + single-array check +
//! mirror-assemble + optional name-verify) is the ONE encoding of "what a
//! valid ferraid pool looks like on disk", shared with the offline
//! [`crate::pool_admin`] path (which drives it over [`FileDev`] with
//! [`BlockOnDriver`]).
//!
//! Start policy (enforced here so the coordinator can trust the result):
//!
//! - Every given path must carry an anchor of ONE array. Extraneous member
//!   paths (stale/ejected disks of this array) are warned about and excluded.
//! - By default (`allow_degraded == false`) a missing or failed DATA member is
//!   a hard error, pointing the operator at `--allow-degraded`.
//! - With `allow_degraded == true`, a missing or failed DATA member is held
//!   failed instead: a present-but-failed disk is attached (held failed for
//!   `reattach`), and an ABSENT one gets a sparse STAND-IN sized from its
//!   RECORDED geometry (see [`make_data_standin`]). The coordinator fails it
//!   before recovery, so the core never reads/writes it — degraded recovery
//!   reconstructs its regions from survivors and reads route through parity.
//! - A `state: failed` PARITY member may be missing regardless of the flag: a
//!   sparse STAND-IN file fills its slot (see [`make_standin`]) purely to
//!   satisfy the core's positional geometry; the coordinator fails it before
//!   recovery, so the core never issues IO to it.

#[path = "identity_bind.rs"]
pub mod identity_bind;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result, bail};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::{AssembleReport, ConfigMirror};
use ferraid_common::file_dev::FileDev;
use ferraid_common::format::svp::PAGE_SIZE;
use ferraid_common::layout::align_up;
use ferraid_common::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState};
use ferraid_common::meta_region::{
    Anchor, FERRAID_META_TYPE_GUID, MetaGeometry, MetaParams, parse_gpt_guid, probe_anchor,
};

use crate::discovery::identity_bind::CandidateDevice;
use crate::member_format::geometry_from_anchor;
use crate::uring_dev::{UringDev, UringReactor};

/// One assembled member slot: the config entry plus the open device serving
/// it (or an inert stand-in for a missing failed parity member).
pub struct MemberDisk {
    pub member: MemberMeta,
    pub dev: UringDev,
    pub geom: MetaGeometry,
    /// The device path the member was opened from (empty for a stand-in —
    /// the real disk is absent).
    pub path: PathBuf,
    /// True when `dev` is a sparse stand-in file, NOT the real member. The
    /// coordinator MUST fail this member before recovery so the core never
    /// reads or writes it — the stand-in exists only because `ArrayCore`'s
    /// member lists are positional and need a device in every slot.
    pub standin: bool,
}

/// Everything the coordinator needs to boot an array from disks alone.
pub struct PoolAssembly {
    /// The adopted (highest-seqno) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// What the config-mirror agreement pass found/rolled forward.
    pub assemble_report: AssembleReport,
    /// Data members in role-local config order (`DiskRef::Data(i)` order).
    pub data: Vec<MemberDisk>,
    /// Parity members in role-local config order (`DiskRef::Parity(j)` order).
    pub parity: Vec<MemberDisk>,
    /// The config mirror, already narrowed to the active (state ok, present,
    /// non-stand-in) member disks. The coordinator owns it from here on.
    pub mirror: ConfigMirror<UringDev>,
}

/// One probed member disk: its anchor, the open device serving it, and the
/// tail geometry reconstructed from the anchor's `meta_len`.
pub struct ProbedMember<D> {
    pub path: PathBuf,
    pub anchor: Anchor,
    pub dev: D,
    pub geom: MetaGeometry,
}

/// What [`probe_pool`] agreed (read-only pass — roll-forward runs AFTER the
/// caller classifies and filters out `Failed`/ejected disks).
pub struct ProbedPool<D: BlockDev> {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub mirror: ConfigMirror<D>,
    pub members: Vec<ProbedMember<D>>,
}

/// Drives a member-IO future to completion on the caller's executor.
/// [`probe_pool`] is generic over this so the SAME probe/assemble algorithm
/// serves both the offline `FileDev` path (which completes without awaiting
/// real IO) and the online `UringDev` path (which parks on the coordinator's
/// reactor ring).
pub trait PoolIoDriver {
    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T>;
}

/// Offline driver: [`FileDev`] futures resolve synchronously under
/// `smol::block_on`.
pub struct BlockOnDriver;

impl PoolIoDriver for BlockOnDriver {
    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T> {
        Ok(smol::block_on(fut))
    }
}

/// Online driver: park on the coordinator's reactor ring (all `UringDev` IO,
/// anchor probes and config reads included, goes through the one ring).
pub struct RingDriver<'a> {
    pub exe: &'a Rc<smol::LocalExecutor<'static>>,
    pub reactor: &'a UringReactor,
}

impl PoolIoDriver for RingDriver<'_> {
    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T> {
        crate::coordinator::drive_to_completion(self.exe, self.reactor, fut)
    }
}

/// Probe every member path, require they all belong to one array, and perform
/// the read-only config-mirror agreement pass ([`ConfigMirror::read_agree`]) —
/// the single on-disk encoding of "a valid ferraid pool", shared by offline
/// `open_pool` ([`FileDev`]) and online `assemble` ([`UringDev`]).
///
/// No writes are issued here: callers classify members, filter `mirror` via
/// [`ConfigMirror::retain_disks`] to active `Ok` members only, and then call
/// [`ConfigMirror::roll_forward`] so `Failed` and stale/ejected disks are
/// never mutated.
///
/// When `tolerate_io_errors` is `true` (online `--allow-degraded` boot),
/// non-lock IO errors opening/probing an individual path are logged and
/// skipped so an unreadable failed disk does not wedge degraded start.
pub fn probe_pool<D, Drv>(
    paths: &[PathBuf],
    empty_msg: &str,
    driver: &Drv,
    open: impl Fn(&Path) -> Result<D>,
    expected_name: Option<&str>,
    tolerate_io_errors: bool,
    render_multi_array: impl FnOnce(&[ProbedMember<D>]) -> anyhow::Error,
) -> Result<ProbedPool<D>>
where
    D: BlockDev + Clone + 'static,
    Drv: PoolIoDriver,
{
    anyhow::ensure!(!paths.is_empty(), "{empty_msg}");

    // Deduplicate canonical devices so passing the same device twice (or two
    // symlinks / hardlinks / device nodes to one device) never double-opens or
    // self-deadlocks `flock`.
    let mut seen_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut unique_paths: Vec<PathBuf> = Vec::with_capacity(paths.len());
    for path in paths {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        let is_new = match std::fs::metadata(&canon)
            .ok()
            .and_then(|md| device_key_for(&md))
        {
            Some((key, _, _)) => seen_keys.insert(key),
            None => seen_canon.insert(canon),
        };
        if is_new {
            unique_paths.push(path.clone());
        }
    }

    // 1. Open + probe every path (the probe parks on the driver's executor).
    let mut members: Vec<ProbedMember<D>> = Vec::with_capacity(unique_paths.len());
    for path in &unique_paths {
        let dev = match open(path) {
            Ok(d) => d,
            Err(e) if tolerate_io_errors && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable device {}: {e:#}",
                    path.display()
                );
                continue;
            }
            Err(e) => return Err(e),
        };
        let probe_dev = dev.clone();
        let anchor = match driver.drive(async move { probe_anchor(&probe_dev).await })? {
            Ok(a) => a,
            Err(e) if tolerate_io_errors => {
                log::warn!(
                    "degraded probe: skipping {} after anchor IO error: {e}",
                    path.display()
                );
                continue;
            }
            Err(e) => bail!("probe {}: {e}", path.display()),
        };
        let Some(anchor) = anchor else {
            bail!(
                "{} is not a ferraid member (no valid anchor page)",
                path.display()
            );
        };
        let geom = geometry_from_anchor(dev.len_bytes(), &anchor).map_err(|e| {
            anyhow::anyhow!(
                "{}: anchor meta_len {} invalid: {e}",
                path.display(),
                anchor.meta_len
            )
        })?;
        members.push(ProbedMember {
            path: path.clone(),
            anchor,
            dev,
            geom,
        });
    }
    anyhow::ensure!(!members.is_empty(), "no readable member devices found");

    // 2. All anchors must belong to one array.
    let array_guid = members[0].anchor.array_guid;
    if members.iter().any(|m| m.anchor.array_guid != array_guid) {
        return Err(render_multi_array(&members));
    }

    // 3. Read-only config-mirror agreement over every probed disk (adopt the
    // highest valid seqno; roll-forward runs AFTER the caller filters out
    // Failed / stale / ejected disks).
    let mirror_input: Vec<(D, MetaGeometry)> =
        members.iter().map(|m| (m.dev.clone(), m.geom)).collect();
    let mirror = driver
        .drive(async move { ConfigMirror::read_agree(mirror_input, Some(&array_guid)).await })?
        .map_err(|e| anyhow::anyhow!("assemble mirrored config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    // 4. Optional name verification (offline pool addressing).
    if let Some(name) = expected_name
        && meta.array_name != name
    {
        bail!(
            "the given devices belong to pool '{}', not '{name}'",
            meta.array_name
        );
    }

    Ok(ProbedPool {
        meta,
        seqno,
        mirror,
        members,
    })
}

fn is_lock_contention(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("locked by another running ferraid process")
}

/// Assemble a pool from explicit device paths (see the module docs for the
/// start policy this enforces). `allow_degraded` relaxes the "every data
/// member must be present and ok" rule: a missing or failed data member is
/// held failed (absent ones get an inert stand-in) so the array comes online
/// degraded — reads reconstruct via parity, and `replace` restores redundancy.
pub fn assemble(
    paths: &[PathBuf],
    allow_degraded: bool,
    reactor: &UringReactor,
) -> Result<PoolAssembly> {
    // Anchor probes and the config-mirror reads run on the coordinator's own
    // ring via `RingDriver`.
    let exe = Rc::new(smol::LocalExecutor::new());
    let driver = RingDriver { exe: &exe, reactor };
    let probed = probe_pool(
        paths,
        "no devices given",
        &driver,
        |path| UringDev::open(path, reactor.clone()),
        None, // `start` verifies the pool name against `boot.meta`, not here.
        allow_degraded,
        |members| {
            let mut groups: BTreeMap<Guid, Vec<&Path>> = BTreeMap::new();
            for m in members {
                groups.entry(m.anchor.array_guid).or_default().push(&m.path);
            }
            let mut msg = String::from("the given devices belong to different arrays:");
            for (guid, paths) in &groups {
                msg.push_str(&format!(
                    "\n  array {}: {}",
                    guid,
                    paths
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            anyhow::anyhow!("{msg}")
        },
    )?;

    let ProbedPool {
        meta,
        seqno,
        mut mirror,
        members: probed,
    } = probed;

    let by_guid: BTreeMap<Guid, usize> = probed
        .iter()
        .enumerate()
        .map(|(i, p)| (p.anchor.disk_guid, i))
        .collect();

    // Cross-check anchors against the config (the config is the authority;
    // the anchor role is a hint — disagreement is loud but not fatal).
    for p in &probed {
        if let Some(m) = meta.member(p.anchor.disk_guid)
            && m.role != p.anchor.role
        {
            log::warn!(
                "{}: anchor role hint {:?} disagrees with config role {:?} for member {}; \
                 trusting the config",
                p.path.display(),
                p.anchor.role,
                m.role,
                m.name
            );
        }
    }

    // Probed disks that are neither members nor replacement spares are
    // stale/ejected members of this array — warn and exclude.
    for p in &probed {
        let g = p.anchor.disk_guid;
        let known =
            meta.member(g).is_some() || meta.replacements.iter().any(|r| r.old == g || r.new == g);
        if !known {
            log::warn!(
                "{}: carries this array's anchor but is not in the config \
                 (stale/ejected disk?) — excluding it",
                p.path.display()
            );
        }
    }

    // In-flight replacements: rebuild state is RAM-only, so a rebuild that
    // was running when the daemon died must be re-run. v1 does NOT
    // auto-resume onto the spare; the OLD member's classification stands.
    // TODO(M4): auto-resume the rebuild onto a present replacement spare.
    for r in &meta.replacements {
        let spare_present = by_guid.contains_key(&r.new);
        log::warn!(
            "replacement of {} by {} ({:?}) was in progress; rebuild state is RAM-only, \
             re-run `replace` after start{}",
            r.old,
            r.new,
            r.role,
            if spare_present {
                " (the spare is attached but will not be auto-resumed)"
            } else {
                ""
            }
        );
    }

    // 5. Classify config members. Data first (their usable lengths size the
    // parity cover any stand-in must satisfy).
    let mut data: Vec<MemberDisk> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        let present = by_guid.get(&m.guid).copied();
        match (m.state, present) {
            // Present and ok: the normal path.
            (MemberState::Ok, Some(i)) => data.push(MemberDisk {
                member: m.clone(),
                dev: probed[i].dev.clone(),
                geom: probed[i].geom,
                path: probed[i].path.clone(),
                standin: false,
            }),
            // Present but config-failed (degraded): attach the real device but
            // hold it failed — the coordinator reconstructs its reads and never
            // writes it. Kept attached so `reattach` can rebuild onto it.
            (MemberState::Failed, Some(i)) if allow_degraded => {
                log::warn!(
                    "data member {} ({}) is marked failed; attaching it held failed \
                     (reads reconstruct via parity) — `replace`/`reattach` it to restore redundancy",
                    m.name,
                    m.guid
                );
                data.push(MemberDisk {
                    member: m.clone(),
                    dev: probed[i].dev.clone(),
                    geom: probed[i].geom,
                    path: probed[i].path.clone(),
                    standin: false,
                });
            }
            // Absent (ok or failed), degraded: an inert stand-in fills the
            // slot, sized from the member's RECORDED geometry (the disk is
            // gone, so it is otherwise unknowable). The coordinator holds it
            // failed; the core never issues IO to it (reads reconstruct).
            (_, None) if allow_degraded => {
                log::warn!(
                    "data member {} ({}) is absent; attaching an inert stand-in held failed \
                     (reads reconstruct via parity) — `replace` it to restore redundancy",
                    m.name,
                    m.guid
                );
                let tail_geom = m
                    .require_tail_geom()
                    .map_err(|e| anyhow::anyhow!("data member {} ({}): {e}", m.name, m.guid))?;
                let (dev, geom) = make_data_standin(&m.name, tail_geom, reactor)?;
                data.push(MemberDisk {
                    member: m.clone(),
                    dev,
                    geom,
                    path: PathBuf::new(),
                    standin: true,
                });
            }
            // Not degraded: refuse, and point at the escape hatch.
            (MemberState::Failed, _) => bail!(
                "data member {} ({}) is marked failed; start refuses a degraded array by \
                 default. Re-run with --allow-degraded to bring it online (reads reconstruct \
                 via parity), then `replace`/`reattach` it to restore redundancy",
                m.name,
                m.guid
            ),
            (MemberState::Ok, None) => bail!(
                "data member {} ({}) is missing from the given devices; start refuses a \
                 degraded array by default. Re-run with --allow-degraded to bring it online, \
                 then `replace` it to restore redundancy",
                m.name,
                m.guid
            ),
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let parity_cover = layout.required_parity_len(data.iter().map(|d| d.member.effective_usable()));

    let mut parity: Vec<MemberDisk> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        let present = by_guid.get(&m.guid).copied();
        match (m.state, present) {
            (MemberState::Ok, Some(i)) | (MemberState::Failed, Some(i)) => {
                if m.state == MemberState::Failed {
                    log::warn!(
                        "parity member {} ({}) is marked failed; it will be attached but \
                         held failed until replaced",
                        m.name,
                        m.guid
                    );
                }
                parity.push(MemberDisk {
                    member: m.clone(),
                    dev: probed[i].dev.clone(),
                    geom: probed[i].geom,
                    path: probed[i].path.clone(),
                    standin: false,
                });
            }
            (MemberState::Ok, None) => bail!(
                "parity member {} ({}) is missing from the given devices; \
                 v1 refuses to assemble without every ok member",
                m.name,
                m.guid
            ),
            (MemberState::Failed, None) => {
                // STAND-IN: the failed parity disk is gone, but ArrayCore's
                // member lists are positional and need a device in every
                // slot. We fill it with a sparse temp file that is NEVER
                // read or written: the coordinator fails this member before
                // recover(), and the core issues no IO to a failed member.
                // The file is unlinked immediately after open, so it
                // vanishes with the daemon.
                log::warn!(
                    "parity member {} ({}) is failed and absent; attaching an inert \
                     stand-in until it is replaced",
                    m.name,
                    m.guid
                );
                let (dev, geom) = make_standin(&m.name, parity_cover, meta.region_size, reactor)?;
                parity.push(MemberDisk {
                    member: m.clone(),
                    dev,
                    geom,
                    path: PathBuf::new(),
                    standin: true,
                });
            }
        }
    }

    // 6. Narrow the mirror to the active (ok, present, non-standin) member
    // disks BEFORE rolling the adopted config forward, so Failed and
    // stale/ejected disks are NEVER written during assembly.
    let active_guids: BTreeSet<Guid> = data
        .iter()
        .chain(parity.iter())
        .filter(|d| d.member.state == MemberState::Ok && !d.standin)
        .map(|d| d.member.guid)
        .collect();
    anyhow::ensure!(
        !active_guids.is_empty(),
        "no active member disks to mirror the config to"
    );
    mirror.retain_disks(|i| active_guids.contains(&probed[i].anchor.disk_guid));
    let (mirror, assemble_report) = driver
        .drive(async move {
            let report = mirror.roll_forward().await?;
            Ok::<_, ferraid_common::config_store::ConfigStoreError>((mirror, report))
        })?
        .map_err(|e| anyhow::anyhow!("roll forward mirrored config: {e}"))?;
    if assemble_report.torn_adopted {
        log::warn!(
            "config seqno {} was not on every active disk (torn admin update); rolled forward to disk(s) {:?}",
            assemble_report.adopted_seqno,
            assemble_report.repropagated
        );
    } else {
        log::info!("adopted config seqno {}", assemble_report.adopted_seqno);
    }

    Ok(PoolAssembly {
        meta,
        seqno,
        assemble_report,
        data,
        parity,
        mirror,
    })
}

/// Default device-scan directory: stable-by-id symlinks to every disk and
/// partition (`-partN` included).
pub const DEFAULT_SCAN_DIR: &str = "/dev/disk/by-id";

/// Default udev `/dev/disk/by-partuuid` symlink directory.
pub const DEFAULT_PARTUUID_DIR: &str = "/dev/disk/by-partuuid";

/// Default udev `/dev/disk/by-parttypeuuid` symlink directory (used for $O(P)$
/// `ParityMeta` fast-path discovery).
pub const DEFAULT_PARTTYPEUUID_DIR: &str = "/dev/disk/by-parttypeuuid";

/// Default host config store base directory (`/var/lib/ferraid/pools`).
pub const DEFAULT_HOST_CONFIG_DIR: &str = "/var/lib/ferraid/pools";

/// Whether a discovered pool is registered locally on this host or foreign
/// (discovered on disk with no local `config.json`, requiring
/// `ferraid pool import` per Doc 1 §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolLocality {
    /// Matching `<host_config_dir>/<array_guid>/config.json` exists locally.
    Local,
    /// Discovered on disk with no matching local `config.json`.
    Foreign,
}

/// Classify `array_guid` as [`PoolLocality::Local`] or
/// [`PoolLocality::Foreign`] based on whether
/// `<host_config_dir>/<array_guid>/config.json` exists on disk (Doc 1 §4.2).
pub fn classify_pool_locality(array_guid: Guid, host_config_dir: &Path) -> PoolLocality {
    let config_path = host_config_dir
        .join(array_guid.to_hex())
        .join("config.json");
    if config_path.is_file() {
        PoolLocality::Local
    } else {
        PoolLocality::Foreign
    }
}

/// Canonical deduplication key for scanned block devices and regular test
/// files: `(major, minor)` for block nodes, `(st_dev, st_ino)` for regular
/// files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DeviceKey {
    Block(u32, u32),
    File(u64, u64),
}

fn device_key_for(md: &std::fs::Metadata) -> Option<(DeviceKey, (u32, u32), bool)> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let ft = md.file_type();
    if ft.is_block_device() {
        let rdev = md.rdev();
        let maj = libc::major(rdev);
        let min = libc::minor(rdev);
        Some((DeviceKey::Block(maj, min), (maj, min), true))
    } else if ft.is_file() {
        let dev = md.dev();
        let ino = md.ino();
        let dev_num = (
            (dev as u32) ^ ((dev >> 32) as u32),
            (ino as u32) ^ ((ino >> 32) as u32),
        );
        Some((DeviceKey::File(dev, ino), dev_num, false))
    } else {
        None
    }
}

fn parse_sysfs_dev_num(s: &str) -> Option<(u32, u32)> {
    let (maj, min) = s.split_once(':')?;
    Some((maj.parse().ok()?, min.parse().ok()?))
}

fn resolve_parent_dev_num(maj: u32, min: u32) -> Option<(u32, u32)> {
    let sys_node = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
    if !sys_node.join("partition").exists() {
        return None;
    }
    let parent_dev = std::fs::read_to_string(sys_node.join("../dev")).ok()?;
    parse_sysfs_dev_num(parent_dev.trim())
}

/// Directories consulted by [`scan_candidates_in`].
#[derive(Debug, Clone)]
pub struct ScanDirs {
    /// `/dev/disk/by-id`-style directory whose entry basenames (including
    /// `-partN`) are aggregated into `CandidateDevice::hw_ids`.
    pub by_id: Option<PathBuf>,
    /// Optional `/dev/disk/by-partuuid`-style directory whose entry basenames
    /// populate `CandidateDevice::part_uuid`.
    pub by_partuuid: Option<PathBuf>,
    /// Optional `/dev/disk/by-parttypeuuid`-style directory populating
    /// `CandidateDevice::gpt_type_guid` (and `part_uuid` when encoded as
    /// `<type_guid>.<part_uuid>` or `<type_guid>/<part_uuid>`).
    pub by_parttypeuuid: Option<PathBuf>,
}

impl Default for ScanDirs {
    fn default() -> Self {
        Self {
            by_id: Some(PathBuf::from(DEFAULT_SCAN_DIR)),
            by_partuuid: Some(PathBuf::from(DEFAULT_PARTUUID_DIR)),
            by_parttypeuuid: Some(PathBuf::from(DEFAULT_PARTTYPEUUID_DIR)),
        }
    }
}

struct CandidateAcc {
    path: PathBuf,
    dev_num: (u32, u32),
    is_block: bool,
    hw_ids: BTreeSet<String>,
    part_uuid: Option<String>,
    gpt_type_guid: Option<String>,
}

fn upsert_candidate_path<'a>(
    map: &'a mut BTreeMap<DeviceKey, CandidateAcc>,
    path: &Path,
) -> Option<&'a mut CandidateAcc> {
    let canon = match std::fs::canonicalize(path) {
        Ok(c) => c,
        Err(_) => {
            log::debug!("scan: cannot resolve {}", path.display());
            return None;
        }
    };
    let md = std::fs::metadata(&canon).ok()?;
    let (key, dev_num, is_block) = device_key_for(&md)?;
    Some(map.entry(key).or_insert_with(|| CandidateAcc {
        path: canon,
        dev_num,
        is_block,
        hw_ids: BTreeSet::new(),
        part_uuid: None,
        gpt_type_guid: None,
    }))
}

/// Parse a `/dev/disk/by-parttypeuuid/` flat entry name:
/// - `<type_guid>.<part_uuid>` (standard systemd-udev naming)
/// - `<type_guid>`
fn parse_parttypeuuid_entry_name(name: &str) -> Option<(String, Option<String>)> {
    if let Some((type_part, uuid_part)) = name.split_once('.') {
        if parse_gpt_guid(type_part).is_some() {
            let part_uuid = parse_gpt_guid(uuid_part).map(|_| uuid_part.to_ascii_lowercase());
            return Some((type_part.to_ascii_lowercase(), part_uuid));
        }
        return None;
    }
    parse_gpt_guid(name).map(|_| (name.to_ascii_lowercase(), None))
}

fn collect_parttypeuuid_dir(
    dir: &Path,
    filter_type_guid: Option<&str>,
    accs: &mut BTreeMap<DeviceKey, CandidateAcc>,
) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            log::debug!("scan: skipping by-parttypeuuid {}: {e}", dir.display());
            return;
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let entry_path = entry.path();
        if entry_path.is_dir() && parse_gpt_guid(&name).is_some() {
            if let Some(wanted) = filter_type_guid
                && !name.eq_ignore_ascii_case(wanted)
            {
                continue;
            }
            let type_guid = name.to_ascii_lowercase();
            let Ok(children) = std::fs::read_dir(&entry_path) else {
                continue;
            };
            for child in children.flatten() {
                let child_name = child.file_name().to_string_lossy().into_owned();
                if let Some(acc) = upsert_candidate_path(accs, &child.path()) {
                    acc.gpt_type_guid = Some(type_guid.clone());
                    if acc.part_uuid.is_none() && parse_gpt_guid(&child_name).is_some() {
                        acc.part_uuid = Some(child_name.to_ascii_lowercase());
                    }
                }
            }
            continue;
        }
        if let Some((type_guid, opt_part_uuid)) = parse_parttypeuuid_entry_name(&name) {
            if let Some(wanted) = filter_type_guid
                && !type_guid.eq_ignore_ascii_case(wanted)
            {
                continue;
            }
            if let Some(acc) = upsert_candidate_path(accs, &entry_path) {
                acc.gpt_type_guid = Some(type_guid);
                if acc.part_uuid.is_none() {
                    acc.part_uuid = opt_part_uuid;
                }
            }
        }
    }
}

fn finalize_candidates(accs: BTreeMap<DeviceKey, CandidateAcc>) -> Vec<CandidateDevice> {
    let mut out = Vec::with_capacity(accs.len());
    for acc in accs.into_values() {
        let Ok(fdev) = FileDev::open(&acc.path, false) else {
            log::debug!("scan: cannot open {}", acc.path.display());
            continue;
        };
        let dev_len_bytes = fdev.len_bytes();
        let anchor = match smol::block_on(probe_anchor(&fdev)) {
            Ok(a) => a,
            Err(e) => {
                log::debug!("scan: probe {}: {e}", acc.path.display());
                None
            }
        };
        let parent_dev_num = if acc.is_block {
            resolve_parent_dev_num(acc.dev_num.0, acc.dev_num.1)
        } else {
            None
        };
        out.push(CandidateDevice {
            path: acc.path,
            dev_len_bytes,
            dev_num: acc.dev_num,
            parent_dev_num,
            part_uuid: acc.part_uuid,
            gpt_disk_guid: None,
            gpt_type_guid: acc.gpt_type_guid,
            hw_ids: acc.hw_ids.into_iter().collect(),
            fs_sig: None,
            anchor,
        });
    }
    out
}

/// Read-only partition-aware candidate scan across [`ScanDirs`] (Doc 1 §5.3).
///
/// Scans `/dev/disk/by-id/*` **including `-partN`**, optional
/// `/dev/disk/by-partuuid/*`, and optional `/dev/disk/by-parttypeuuid/*`,
/// deduplicating by `(major(st_rdev), minor(st_rdev))` for block devices (or
/// `(st_dev, st_ino)` for regular files) and aggregating all `by-id` basenames
/// for each device into sorted, deduplicated `hw_ids`. Never writes.
pub fn scan_candidates_in(dirs: &ScanDirs) -> Result<Vec<CandidateDevice>> {
    let mut accs: BTreeMap<DeviceKey, CandidateAcc> = BTreeMap::new();

    if let Some(ref by_id_dir) = dirs.by_id {
        let entries = std::fs::read_dir(by_id_dir)
            .with_context(|| format!("scan directory {}", by_id_dir.display()))?;
        for entry in entries {
            let Ok(entry) = entry else { continue };
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(acc) = upsert_candidate_path(&mut accs, &entry.path()) {
                acc.hw_ids.insert(name);
            }
        }
    }

    if let Some(ref by_partuuid_dir) = dirs.by_partuuid {
        match std::fs::read_dir(by_partuuid_dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if let Some(acc) = upsert_candidate_path(&mut accs, &entry.path()) {
                        acc.part_uuid = Some(name.to_ascii_lowercase());
                    }
                }
            }
            Err(e) => {
                log::debug!(
                    "scan: skipping by-partuuid {}: {e}",
                    by_partuuid_dir.display()
                );
            }
        }
    }

    if let Some(ref by_parttypeuuid_dir) = dirs.by_parttypeuuid {
        collect_parttypeuuid_dir(by_parttypeuuid_dir, None, &mut accs);
    }

    Ok(finalize_candidates(accs))
}

/// Read-only partition-aware scan of a single `by-id`-style directory
/// (`-partN` included), deduplicated by `(major, minor)` / `(st_dev, st_ino)`
/// with aggregated sorted `hw_ids`.
pub fn scan_candidates(dir: &Path) -> Result<Vec<CandidateDevice>> {
    scan_candidates_in(&ScanDirs {
        by_id: Some(dir.to_path_buf()),
        by_partuuid: None,
        by_parttypeuuid: None,
    })
}

/// Fast-path $O(P)$ `ParityMeta` Partition 2 discovery (Doc 1 §5.3): scans
/// ONLY entries under `parttypeuuid_dir` matching [`FERRAID_META_TYPE_GUID`]
/// (supporting both `<dir>/<TYPE_GUID>/*` and `<dir>/<TYPE_GUID>.<PART_UUID>`)
/// without opening data disks or unrelated drives.
pub fn scan_parity_meta_fast_path(parttypeuuid_dir: &Path) -> Result<Vec<CandidateDevice>> {
    let mut accs: BTreeMap<DeviceKey, CandidateAcc> = BTreeMap::new();
    collect_parttypeuuid_dir(parttypeuuid_dir, Some(FERRAID_META_TYPE_GUID), &mut accs);
    Ok(finalize_candidates(accs))
}

/// Read-only device scan: probe every entry under `dir` (default
/// [`DEFAULT_SCAN_DIR`], including `-partN` partition entries) for a ferraid
/// member anchor. Never writes. Deduplicates symlinks/hardlinks/device nodes
/// by `(major, minor)` (or `(st_dev, st_ino)` for regular files), and silently
/// skips anything that is not a block device or regular file or that cannot be
/// opened/probed (logged at debug).
pub fn scan(dir: &Path) -> Result<Vec<(PathBuf, Anchor)>> {
    Ok(scan_candidates(dir)?
        .into_iter()
        .filter_map(|c| c.anchor.map(|a| (c.path, a)))
        .collect())
}

/// One pool found by [`scan_groups`]: the member paths carrying its anchors,
/// plus a best-effort read of its mirrored config.
pub struct ScanGroup {
    /// Best config document found (highest-seqno valid slot across all located
    /// disks); `None` if no located disk holds a readable config.
    pub meta: Option<ArrayMeta>,
    /// The seqno of `meta` (0 when `meta` is `None`).
    pub seqno: u64,
    /// Member devices found, with their anchors.
    pub members: Vec<(PathBuf, Anchor)>,
}

/// Scan `dir` and group the anchors found by array GUID, attaching each
/// group's best-effort config document. Read-only.
pub fn scan_groups(dir: &Path) -> Result<BTreeMap<Guid, ScanGroup>> {
    let mut groups: BTreeMap<Guid, ScanGroup> = BTreeMap::new();
    for (path, anchor) in scan(dir)? {
        let group = groups
            .entry(anchor.array_guid)
            .or_insert_with(|| ScanGroup {
                meta: None,
                seqno: 0,
                members: Vec::new(),
            });
        if let Ok(fdev) = FileDev::open(&path, false)
            && let Ok(geom) = geometry_from_anchor(fdev.len_bytes(), &anchor)
            && let Ok(Some(doc)) = smol::block_on(ferraid_common::config_store::read_best(
                &fdev,
                &geom,
                Some(&anchor.array_guid),
            ))
            && (group.meta.is_none() || doc.seqno > group.seqno)
        {
            group.seqno = doc.seqno;
            group.meta = Some(doc.meta);
        }
        group.members.push((path, anchor));
    }
    Ok(groups)
}

/// Scan `dir` and pick the one pool whose config `array_name` is `pool`.
/// Errors list the available pools when absent, and demand explicit
/// `--device` paths when two arrays carry the same name.
pub fn select_pool(dir: &Path, pool: &str) -> Result<ScanGroup> {
    let groups = scan_groups(dir)?;
    let names: Vec<String> = groups
        .iter()
        .map(|(guid, g)| match &g.meta {
            Some(m) => format!("{} ({}…)", m.array_name, &guid.to_hex()[..12]),
            None => format!("<unreadable config> ({}…)", &guid.to_hex()[..12]),
        })
        .collect();
    let mut matches: Vec<(Guid, ScanGroup)> = groups
        .into_iter()
        .filter(|(_, g)| g.meta.as_ref().is_some_and(|m| m.array_name == pool))
        .collect();
    match matches.len() {
        1 => Ok(matches.pop().expect("len checked").1),
        0 => {
            if names.is_empty() {
                bail!(
                    "no pool named '{pool}' found (no ferraid members under {})",
                    dir.display()
                );
            }
            bail!(
                "no pool named '{pool}' found under {}; available pools: {}",
                dir.display(),
                names.join(", ")
            );
        }
        n => bail!(
            "pool name '{pool}' is ambiguous: {n} distinct arrays carry it ({}); \
             pass the member devices explicitly with --device",
            matches
                .iter()
                .map(|(g, _)| format!("{}…", &g.to_hex()[..12]))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Create the inert stand-in for an ABSENT data member: a sparse file whose
/// length equals the member's RECORDED `aligned_end` (`usable + meta_len`) —
/// the disk is gone, so its size is only knowable from the config. Opened as a
/// `UringDev` and immediately unlinked. Like the parity stand-in it is NEVER
/// read or written (the coordinator fails the member before recovery), so its
/// content is irrelevant; it exists only to fill `ArrayCore`'s positional data
/// slot with a device of the right usable length.
fn make_data_standin(
    member_name: &str,
    geom: MetaGeometry,
    reactor: &UringReactor,
) -> Result<(UringDev, MetaGeometry)> {
    let len = geom.usable() + geom.meta_len();
    let path = std::env::temp_dir().join(format!(
        "ferraid-standin-data-{}-{}.img",
        std::process::id(),
        member_name
    ));
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .with_context(|| format!("create stand-in {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size stand-in {}", path.display()))?;
    drop(f);
    let dev = UringDev::open(&path, reactor.clone())
        .with_context(|| format!("open stand-in {}", path.display()))?;
    // Unlink now: the open fd keeps it alive; nothing outlives the daemon.
    let _ = std::fs::remove_file(&path);
    Ok((dev, geom))
}

/// Create the inert stand-in for a missing failed parity member: a sparse
/// file under the canonical temp dir, sized so its tail geometry leaves at least
/// `parity_cover` usable bytes (satisfying `ArrayCore`'s positional geometry
/// checks), opened as a `UringDev` and immediately unlinked.
fn make_standin(
    member_name: &str,
    parity_cover: u64,
    region_size: u64,
    reactor: &UringReactor,
) -> Result<(UringDev, MetaGeometry)> {
    let params = MetaParams::default();
    let page = PAGE_SIZE as u64;
    let usable = parity_cover.max(region_size);
    let len = align_up(usable, page)
        .checked_add(params.reserve_bytes)
        .ok_or_else(|| anyhow::anyhow!("parity stand-in size overflow for {member_name}"))?;
    let geom = MetaGeometry::parity(len, region_size, params)
        .map_err(|e| anyhow::anyhow!("parity stand-in geometry for {member_name}: {e}"))?;
    // Base in the canonical temp dir (env::temp_dir() honors $TMPDIR). A tmpfs
    // /tmp is fine here: the stand-in is sparse, unlinked immediately, and never
    // receives IO (the coordinator fails the member before recovery), so it
    // costs no real space and its buffered-IO backing store is irrelevant.
    let path = std::env::temp_dir().join(format!(
        "ferraid-standin-{}-{}.img",
        std::process::id(),
        member_name
    ));
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .with_context(|| format!("create stand-in {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size stand-in {}", path.display()))?;
    drop(f);
    let dev = UringDev::open(&path, reactor.clone())
        .with_context(|| format!("open stand-in {}", path.display()))?;
    // Unlink now: the open fd keeps it alive; nothing outlives the daemon.
    let _ = std::fs::remove_file(&path);
    Ok((dev, geom))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::member_format::{
        config_slot_bytes, generate_guid, parity_meta_geometry, write_member_anchor_v2,
    };
    use crate::pool_create::format_pool;
    use ferraid_common::config_store::ConfigMirror;
    use ferraid_common::meta_region::{META_RESERVE_BYTES, PARITY_META_TAIL_BYTES};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_disc_{}_{}_{tag}", std::process::id(), id));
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

    #[test]
    fn scan_groups_picks_highest_seqno_across_disks() {
        let dir = TmpDir::new("maxseq");
        let stale = dir.join("00_stale.img");
        let fresh = dir.join("zz_fresh.img");
        let parity = dir.join("mm_parity.img");
        for (p, len) in [
            (&stale, META_RESERVE_BYTES + (1 << 20)),
            (&fresh, META_RESERVE_BYTES + (1 << 20)),
            (&parity, META_RESERVE_BYTES + (16 << 20)),
        ] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(len).unwrap();
        }
        let created = format_pool(
            "tank-old",
            &[stale.clone(), fresh.clone()],
            std::slice::from_ref(&parity),
            4096,
            16384,
        )
        .unwrap();

        // Advance seqno ONLY on `zz_fresh.img` (which sorts AFTER `00_stale.img`)
        // to seqno 2 with a renamed array_name. `00_stale.img` stays at seqno 1.
        {
            let dev = FileDev::open(&fresh, true).unwrap();
            let anchor = smol::block_on(probe_anchor(&dev)).unwrap().unwrap();
            let geom =
                MetaGeometry::from_meta_len(dev.len_bytes(), anchor.meta_len, config_slot_bytes())
                    .unwrap();
            let (mirror, _) =
                smol::block_on(ConfigMirror::assemble(vec![(dev, geom)], None)).unwrap();
            let seq = smol::block_on(mirror.update(|m| {
                m.array_name = "tank-new".into();
            }))
            .unwrap();
            assert_eq!(seq, 2);
        }

        let groups = scan_groups(&dir.path).unwrap();
        let group = groups.get(&created.array_guid).expect("array found");
        assert_eq!(group.seqno, 2, "must adopt highest seqno across all disks");
        assert_eq!(
            group.meta.as_ref().unwrap().array_name,
            "tank-new",
            "must adopt metadata from highest-seqno disk"
        );
    }

    #[test]
    fn scan_includes_partn_entries_and_deduplicates_symlinks_into_hw_ids() {
        use std::os::unix::fs::symlink;

        let root = TmpDir::new("partn_dedup");
        let backing = root.join("backing");
        let by_id = root.join("by-id");
        let by_partuuid = root.join("by-partuuid");
        let by_parttypeuuid = root.join("by-parttypeuuid");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();
        std::fs::create_dir_all(&by_partuuid).unwrap();
        std::fs::create_dir_all(&by_parttypeuuid).unwrap();

        // Create a dedicated Partition 2 backing file stamped with a v2 anchor.
        let p2_file = backing.join("sda2.img");
        let f = std::fs::File::create(&p2_file).unwrap();
        f.set_len(PARITY_META_TAIL_BYTES).unwrap();
        drop(f);
        let dev = FileDev::open(&p2_file, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, 16384).unwrap();
        let array_guid = generate_guid().unwrap();
        let disk_guid = generate_guid().unwrap();
        smol::block_on(write_member_anchor_v2(
            &dev,
            &geom,
            array_guid,
            disk_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        drop(dev);

        // Create an unrelated blank partition file to verify fast-path ignores it.
        let other_file = backing.join("sdb1.img");
        let f2 = std::fs::File::create(&other_file).unwrap();
        f2.set_len(4 << 20).unwrap();
        drop(f2);

        // Multiple `-partN` by-id symlinks pointing to the same file must
        // NOT be skipped and must deduplicate into sorted `hw_ids`.
        symlink(&p2_file, by_id.join("wwn-0x5000-part2")).unwrap();
        symlink(&p2_file, by_id.join("ata-WDC_PARITY-part2")).unwrap();
        symlink(&p2_file, by_id.join("scsi-35000-part2")).unwrap();
        symlink(&other_file, by_id.join("ata-DATA0-part1")).unwrap();

        let p2_partuuid = "12345678-1234-4123-8123-123456789abc";
        symlink(&p2_file, by_partuuid.join(p2_partuuid)).unwrap();
        symlink(
            &p2_file,
            by_parttypeuuid.join(format!("{}.{p2_partuuid}", FERRAID_META_TYPE_GUID)),
        )
        .unwrap();
        symlink(
            &other_file,
            by_parttypeuuid
                .join("0fc63daf-8483-4772-8e79-3d69d8477de4.aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        )
        .unwrap();

        // 1. Legacy `scan(&by_id)` must find `-part2` once (not skipped, deduplicated).
        let hits = scan(&by_id).unwrap();
        assert_eq!(
            hits.len(),
            1,
            "-part2 anchor must be found and deduplicated"
        );
        assert_eq!(hits[0].1.array_guid, array_guid);
        assert_eq!(hits[0].1.disk_guid, disk_guid);
        assert!(hits[0].1.is_dedicated_partition());

        // 2. `scan_candidates_in` must aggregate all 3 by-id aliases + partuuid + type GUID.
        let cands = scan_candidates_in(&ScanDirs {
            by_id: Some(by_id.clone()),
            by_partuuid: Some(by_partuuid),
            by_parttypeuuid: Some(by_parttypeuuid.clone()),
        })
        .unwrap();
        assert_eq!(cands.len(), 2, "2 distinct backing files expected");
        let p2_cand = cands
            .iter()
            .find(|c| c.anchor.is_some())
            .expect("p2 candidate");
        assert_eq!(
            p2_cand.hw_ids,
            vec![
                "ata-WDC_PARITY-part2".to_string(),
                "scsi-35000-part2".to_string(),
                "wwn-0x5000-part2".to_string(),
            ]
        );
        assert_eq!(p2_cand.part_uuid.as_deref(), Some(p2_partuuid));
        assert_eq!(
            p2_cand.gpt_type_guid.as_deref(),
            Some(FERRAID_META_TYPE_GUID.to_ascii_lowercase().as_str())
        );

        // 3. Fast-path scans ONLY FERRAID_META_TYPE_GUID entries.
        let fast = scan_parity_meta_fast_path(&by_parttypeuuid).unwrap();
        assert_eq!(fast.len(), 1);
        assert_eq!(fast[0].anchor.unwrap().array_guid, array_guid);
        assert_eq!(fast[0].part_uuid.as_deref(), Some(p2_partuuid));

        // 4. Also verify directory-nested `<type_guid>/<part_uuid>` layout works.
        let nested_dir = root.join("by-parttypeuuid-nested");
        let meta_subdir = nested_dir.join(FERRAID_META_TYPE_GUID.to_ascii_lowercase());
        std::fs::create_dir_all(&meta_subdir).unwrap();
        symlink(&p2_file, meta_subdir.join(p2_partuuid)).unwrap();
        let fast_nested = scan_parity_meta_fast_path(&nested_dir).unwrap();
        assert_eq!(fast_nested.len(), 1);
        assert_eq!(fast_nested[0].anchor.unwrap().disk_guid, disk_guid);
        assert_eq!(fast_nested[0].part_uuid.as_deref(), Some(p2_partuuid));
    }

    #[test]
    fn classify_pool_locality_distinguishes_local_vs_foreign() {
        let dir = TmpDir::new("locality");
        let local_guid = generate_guid().unwrap();
        let foreign_guid = generate_guid().unwrap();

        // Missing host dir -> Foreign (never panics).
        assert_eq!(
            classify_pool_locality(local_guid, &dir.join("nonexistent")),
            PoolLocality::Foreign
        );

        // Directory without config.json -> Foreign.
        let pool_dir = dir.join(&local_guid.to_hex());
        std::fs::create_dir_all(&pool_dir).unwrap();
        assert_eq!(
            classify_pool_locality(local_guid, &dir.path),
            PoolLocality::Foreign
        );

        // Present config.json -> Local; other GUID -> Foreign.
        std::fs::write(pool_dir.join("config.json"), "{}").unwrap();
        assert_eq!(
            classify_pool_locality(local_guid, &dir.path),
            PoolLocality::Local
        );
        assert_eq!(
            classify_pool_locality(foreign_guid, &dir.path),
            PoolLocality::Foreign
        );
    }

    #[test]
    fn scan_groups_reads_v2_parity_meta_partition_behind_partn_symlink() {
        use ferraid_common::meta::{
            ARRAY_META_FORMAT_V2, DataDiskIdentity, MetadataMode, ParityScheme,
        };
        use std::os::unix::fs::symlink;

        let root = TmpDir::new("v2_part2_groups");
        let backing = root.join("backing");
        let by_id = root.join("by-id");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();

        let p2_file = backing.join("parity_part2.img");
        let f = std::fs::File::create(&p2_file).unwrap();
        f.set_len(PARITY_META_TAIL_BYTES).unwrap();
        drop(f);

        let dev = FileDev::open(&p2_file, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, 16384).unwrap();
        let array_guid = generate_guid().unwrap();
        let data_guid = generate_guid().unwrap();
        let parity_guid = generate_guid().unwrap();

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: "zero-touch".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                MemberMeta {
                    guid: data_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 16 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 16 << 20,
                        part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                        gpt_disk_guid: None,
                        hw_ids: vec!["ata-D0-part1".into()],
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: parity_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 16 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 16 << 20,
                        part_uuid: Some("22222222-2222-4222-8222-222222222222".into()),
                        gpt_disk_guid: None,
                        hw_ids: vec!["ata-P0-part1".into()],
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
            ],
            replacements: vec![],
            lineage: vec![],
        };
        meta.validate().unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(dev.clone(), geom)],
            meta.clone(),
        ))
        .unwrap();
        smol::block_on(write_member_anchor_v2(
            &dev,
            &geom,
            array_guid,
            parity_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        drop(dev);

        symlink(&p2_file, by_id.join("ata-P0-part2")).unwrap();
        symlink(&p2_file, by_id.join("wwn-0x9999-part2")).unwrap();

        let groups = scan_groups(&by_id).unwrap();
        let group = groups.get(&array_guid).expect("v2 pool found");
        assert_eq!(group.seqno, 1);
        assert_eq!(group.members.len(), 1, "duplicate symlinks must dedup");
        assert_eq!(group.meta.as_ref().unwrap().array_name, "zero-touch");
        assert_eq!(
            group.meta.as_ref().unwrap().metadata_mode,
            MetadataMode::ParityMeta
        );
    }

    #[test]
    fn parse_sysfs_dev_num_handles_valid_and_invalid_strings() {
        assert_eq!(parse_sysfs_dev_num("8:0"), Some((8, 0)));
        assert_eq!(parse_sysfs_dev_num("259:12"), Some((259, 12)));
        assert_eq!(parse_sysfs_dev_num("bad"), None);
        assert_eq!(parse_sysfs_dev_num("8:"), None);
    }
}
