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
//! [`crate::storage::pool_admin`] path (which drives it over [`FileDev`] with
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

pub use crate::storage::identity_bind;

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::{AssembleReport, ConfigMirror};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::layout::align_up;
use ferraid_core::meta::{
    ArrayMeta, FsKind, FsSignature, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
};
use ferraid_core::meta_region::{
    Anchor, FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID,
    FERRAID_PARITY_TYPE_GUID_BYTES, MetaGeometry, MetaParams, parse_gpt_guid, probe_anchor,
};

use crate::datapath::io::uring_dev::{UringDev, UringReactor};
use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::discovery::identity_bind::{
    BindPolicy, CandidateDevice, MemberBinding, bind_array_members, bind_members,
    pair_parity_meta_partition,
};
use crate::storage::gpt::{GptTable, read_gpt};
use crate::storage::host_config::{
    PosixHostConfigStore, host_pools_dir, resolve_offarray_meta_dir, scan_host_configs,
    store_for_pool,
};
use crate::storage::member_format::geometry_from_anchor;
use crate::storage::preflight::{format_uuid_be, probe_fs_signature};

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
        crate::datapath::coordinator::drive_to_completion(self.exe, self.reactor, fut)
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
    let io_align = data
        .iter()
        .map(|d| d.dev.io_align() as u64)
        .chain(probed.iter().map(|p| p.dev.io_align() as u64))
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover = layout
        .required_parity_len_aligned(data.iter().map(|d| d.member.effective_usable()), io_align);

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
            Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, report))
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

// ---- Wave 3A: Unified v2 Mode-Aware Assembly (`TailAll`, `ParityMeta`, `OffArray`) ----

/// A clonable byte-range descriptor on an open [`UringDev`], used to build
/// [`WindowedDev<UringDev>`] views on demand without requiring `WindowedDev: Clone`.
#[derive(Clone)]
pub struct UringSlice {
    pub dev: UringDev,
    pub base: u64,
    pub len: u64,
}

impl UringSlice {
    /// Whole-device slice `[0, dev.len_bytes())`.
    pub fn whole(dev: UringDev) -> Self {
        let len = dev.len_bytes();
        Self { dev, base: 0, len }
    }

    /// Sub-slice `[base, base + len)` on `dev`.
    pub fn new(dev: UringDev, base: u64, len: u64) -> Self {
        Self { dev, base, len }
    }

    /// Construct a [`WindowedDev<UringDev>`] over `[self.base, self.base + self.len)`.
    pub fn to_window(&self) -> Result<WindowedDev<UringDev>> {
        WindowedDev::new(self.dev.clone(), self.base, self.len).map_err(|e| {
            anyhow::anyhow!(
                "window slice [{}..{}): {e}",
                self.base,
                self.base.saturating_add(self.len)
            )
        })
    }
}

/// Options governing [`assemble_with_options`] across `TailAll`, `ParityMeta`,
/// and `OffArray` pools.
#[derive(Debug, Clone, Default)]
pub struct AssembleOptions {
    /// Permit degraded assembly when data or parity members are missing/failed.
    pub allow_degraded: bool,
    /// Strictly read-only assembly: skips config roll-forward writes so zero
    /// bytes are written to disks or host config.
    pub read_only: bool,
    /// Permit assembling a `PoolLocality::Foreign` pool without prior
    /// `ferraidd import <pool>`. Defaults to `false` (Doc 1 §4.2).
    pub allow_foreign: bool,
    /// Trust `HostConfigStore` over `MemberDisk` on equal-seqno divergence
    /// (Doc 1 §3.5 Row 8).
    pub trust_host_config: bool,
    /// Optional pool name or 64-hex GUID hint used to resolve the pool from
    /// `HostConfigStore` when zero on-disk anchors are present (`OffArray`, or
    /// `P=1` `ParityMeta` sole-parity-absent degraded boot).
    pub pool_hint: Option<String>,
    /// Override base directory for `PosixHostConfigStore` (defaults to
    /// `host_config::host_pools_dir(None)`).
    pub host_config_dir: Option<PathBuf>,
    /// Extra secondary config mirror targets appended to `mirrors.conf`.
    pub extra_config_mirrors: Vec<PathBuf>,
    /// Override metadata directory for `OffArray` intent logs / `clean_state.json`.
    pub offarray_meta_dir: Option<PathBuf>,
    /// Policy overrides for layered `DataDiskIdentity` binding (Doc 1 §5.2).
    pub bind_policy: BindPolicy,
    /// Optional `ScanDirs` override used when `devices` is empty or to enrich
    /// block-device `hw_ids` / `part_uuid` / `gpt_type_guid`.
    pub scan_dirs: Option<ScanDirs>,
}

/// One assembled member slot across all metadata modes (`TailAll`,
/// `ParityMeta`, `OffArray`).
pub struct MemberDiskV2 {
    pub member: MemberMeta,
    /// Open backing device carrying this member's payload (data vdev or parity payload).
    pub dev: UringDev,
    /// Byte offset inside `dev` where payload begins (`0` for partitions /
    /// `TailAll`, `p1_start + io_offset` for whole-disk GPT `.img` files,
    /// `io_offset` for raw offset adoption).
    pub payload_offset: u64,
    /// Logical payload length in bytes exposed to `ArrayCore`.
    pub payload_len: u64,
    /// On-disk metadata container slice and geometry when this member carries
    /// ferraid metadata (`TailAll`: whole disk; `ParityMeta` parity: Partition 2;
    /// `ParityMeta` data and `OffArray`: `None`).
    pub meta: Option<(UringSlice, MetaGeometry)>,
    /// Backing payload device path (empty for stand-ins).
    pub path: PathBuf,
    /// Separate metadata partition path when Partition 2 is a distinct kernel
    /// partition node (e.g. `/dev/loopXp2`), `None` for whole-disk GPT / `TailAll` / `OffArray`.
    pub meta_path: Option<PathBuf>,
    /// True when `dev` is a sparse inert stand-in for an absent member.
    pub standin: bool,
    /// True when this member was `MemberState::Ok` in the adopted config but
    /// absent on disk (drives R/W degraded parity fencing vs `--read-only`
    /// zero-fence semantics in `coordinator::boot`).
    pub absent_ok: bool,
}

/// Everything the coordinator needs to boot a pool in any [`MetadataMode`]
/// (`TailAll`, `ParityMeta`, `OffArray`) using a single monomorphized
/// `ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>` (zero `dyn Trait`).
pub struct PoolAssemblyV2 {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub assemble_report: AssembleReport,
    pub locality: PoolLocality,
    /// Data members in role-local config order (`DiskRef::Data(i)`).
    pub data: Vec<MemberDiskV2>,
    /// Parity members in role-local config order (`DiskRef::Parity(j)`).
    pub parity: Vec<MemberDiskV2>,
    /// Unified monomorphized config mirror (`TailAll` uses
    /// `PosixHostConfigStore::disabled()`, `ParityMeta` uses parity Partition 2
    /// windows + `PosixHostConfigStore`, `OffArray` uses `disks = []` +
    /// `PosixHostConfigStore`).
    pub mirror: ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>,
    /// Pending zero-touch identity refreshes (e.g. Tier 2 post-create `mkfs`
    /// or Tier 3 HBA swap) to commit in `boot.rs` when `!read_only`.
    pub pending_identity_refreshes: Vec<MemberBinding>,
    /// Resolved directory for `OffArray` intent logs (`intent_p{j}.img`) and
    /// `clean_state.json`; `None` for non-`OffArray` modes.
    pub offarray_meta_dir: Option<PathBuf>,
    /// Non-fatal `SingleOffArrayCopy` warning if `OffArray` has 0 reachable
    /// secondary config mirrors.
    pub config_redundancy_warning: Option<String>,
}

struct CandidateSource {
    key: DeviceKey,
    cand: CandidateDevice,
    /// Byte offset inside `cand.path` where this candidate slice starts.
    slice_offset: u64,
    /// If this candidate is a whole-disk/regular file that has a GPT Partition 1,
    /// record `(p1_start, p1_len)` for whole-disk `OffArray` / adopted mapping.
    gpt_p1: Option<(u64, u64)>,
}

struct AnchoredReplica {
    key: DeviceKey,
    path: PathBuf,
    anchor: Anchor,
    geom: MetaGeometry,
    meta_slice_off: u64,
    meta_slice_len: u64,
    /// Candidate snapshot representing the metadata partition (used by
    /// `pair_parity_meta_partition` for kernel partition nodes).
    meta_cand: CandidateDevice,
    /// When the anchor came from a GPT Partition 2 inside a whole-disk/regular
    /// `.img` file, the paired Partition 1 `(start, len, part_uuid)` from the
    /// same GPT table.
    paired_gpt_p1: Option<(u64, u64, String)>,
}

struct OpenDevCache {
    reactor: UringReactor,
    devs: BTreeMap<DeviceKey, UringDev>,
}

impl OpenDevCache {
    fn new(reactor: UringReactor) -> Self {
        Self {
            reactor,
            devs: BTreeMap::new(),
        }
    }

    fn open(&mut self, key: DeviceKey, path: &Path) -> Result<UringDev> {
        if let Some(dev) = self.devs.get(&key) {
            return Ok(dev.clone());
        }
        let dev = UringDev::open(path, self.reactor.clone())?;
        self.devs.insert(key, dev.clone());
        Ok(dev)
    }
}

/// Strictly read-only filesystem superblock probe at `[base, base + len)`
/// inside `file` (used for virtual GPT partition slices on regular `.img` files).
fn probe_fs_signature_at_offset(file: &std::fs::File, base: u64, len: u64) -> Option<FsSignature> {
    let read_at = |rel: u64, dst: &mut [u8]| -> bool {
        let Some(end) = rel.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > len {
            return false;
        }
        let Some(abs) = base.checked_add(rel) else {
            return false;
        };
        file.read_exact_at(dst, abs).is_ok()
    };

    // XFS @ +0 ("XFSB", sb_uuid @ 32..48)
    let mut xfs = [0u8; 48];
    if read_at(0, &mut xfs) && &xfs[0..4] == b"XFSB" {
        let uuid: [u8; 16] = xfs[32..48].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Xfs,
            uuid: format_uuid_be(&uuid),
        });
    }
    // ext2/3/4 @ +1024 (s_magic @ +56 = 0xEF53, s_uuid @ +104..+120)
    let mut ext = [0u8; 120];
    if read_at(1024, &mut ext) && u16::from_le_bytes([ext[56], ext[57]]) == 0xEF53 {
        let uuid: [u8; 16] = ext[104..120].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Ext4,
            uuid: format_uuid_be(&uuid),
        });
    }
    // btrfs @ +65536 (fsid @ +32..+48, magic @ +64..+72 = "_BHRfS_M")
    let mut btrfs = [0u8; 72];
    if read_at(65536, &mut btrfs) && &btrfs[64..72] == b"_BHRfS_M" {
        let fsid: [u8; 16] = btrfs[32..48].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Btrfs,
            uuid: format_uuid_be(&fsid),
        });
    }
    // LUKS @ +0 ("LUKS\xba\xbe", ASCII uuid @ 168..208)
    let mut luks = [0u8; 6];
    if read_at(0, &mut luks) && &luks == b"LUKS\xba\xbe" {
        let mut uuid_buf = [0u8; 40];
        let uuid = if read_at(168, &mut uuid_buf) {
            let nul = uuid_buf.iter().position(|&b| b == 0).unwrap_or(40);
            std::str::from_utf8(&uuid_buf[..nul])
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default()
        } else {
            String::new()
        };
        return Some(FsSignature {
            kind: FsKind::Luks,
            uuid,
        });
    }
    None
}

/// Best-effort lookup of GPT partition metadata `(part_uuid, gpt_type_guid, gpt_disk_guid)`
/// for a real kernel block partition node by reading its parent whole disk's GPT.
fn lookup_kernel_partition_gpt(
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<(String, String, String)> {
    let part_num: u32 = std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let uevent =
        std::fs::read_to_string(format!("/sys/dev/block/{}:{}/uevent", parent.0, parent.1)).ok()?;
    let devname = uevent
        .lines()
        .find_map(|l| l.strip_prefix("DEVNAME="))?
        .trim();
    let parent_path = PathBuf::from("/dev").join(devname);
    let file = std::fs::File::open(&parent_path).ok()?;
    let geo = backing_geometry(&file).ok()?;
    let lbs = 1u64 << geo.logical_bs_shift;
    let gpt = read_gpt(&file, geo.size_bytes, lbs).ok()??;
    let part = gpt.partition(part_num)?;
    Some((
        part.part_uuid_str(),
        part.type_guid_str(),
        gpt.disk_guid_str(),
    ))
}

fn try_read_gpt_any_lbs(
    file: &std::fs::File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
) -> Option<GptTable> {
    if let Ok(Some(g)) = read_gpt(file, dev_len, logical_bs) {
        return Some(g);
    }
    if !is_block
        && logical_bs == 512
        && let Ok(Some(g)) = read_gpt(file, dev_len, 4096)
    {
        return Some(g);
    }
    None
}

fn collect_udev_metadata(dirs: &ScanDirs) -> BTreeMap<DeviceKey, CandidateAcc> {
    let mut accs: BTreeMap<DeviceKey, CandidateAcc> = BTreeMap::new();
    if let Some(ref by_id_dir) = dirs.by_id
        && let Ok(entries) = std::fs::read_dir(by_id_dir)
    {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(acc) = upsert_candidate_path(&mut accs, &entry.path()) {
                acc.hw_ids.insert(name);
            }
        }
    }
    if let Some(ref by_partuuid_dir) = dirs.by_partuuid
        && let Ok(entries) = std::fs::read_dir(by_partuuid_dir)
    {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(acc) = upsert_candidate_path(&mut accs, &entry.path()) {
                acc.part_uuid = Some(name.to_ascii_lowercase());
            }
        }
    }
    if let Some(ref by_parttypeuuid_dir) = dirs.by_parttypeuuid {
        collect_parttypeuuid_dir(by_parttypeuuid_dir, None, &mut accs);
    }
    accs
}

/// Inspect `devices` read-only (zero writes) and produce both the candidate
/// sources for identity binding and any probed on-disk ferraid anchors
/// (supporting v1 `TailAll`, v2 `ParityMeta` kernel Partition 2 nodes, AND v2
/// `ParityMeta` whole-disk/regular `.img` GPT files).
fn inspect_devices_readonly(
    devices: &[PathBuf],
    opts: &AssembleOptions,
) -> Result<(Vec<CandidateSource>, Vec<AnchoredReplica>)> {
    let auto_scanned = devices.is_empty();
    let skip_unreadable = opts.allow_degraded || auto_scanned;

    // Optionally collect udev metadata from `scan_dirs` (explicitly requested,
    // or default udev dirs when `devices` is empty or contains block devices).
    let has_block = devices.iter().any(|p| {
        use std::os::unix::fs::FileTypeExt;
        std::fs::metadata(p).is_ok_and(|m| m.file_type().is_block_device())
    });
    let udev_map: BTreeMap<DeviceKey, CandidateAcc> = if let Some(ref dirs) = opts.scan_dirs {
        collect_udev_metadata(dirs)
    } else if auto_scanned || has_block {
        collect_udev_metadata(&ScanDirs::default())
    } else {
        BTreeMap::new()
    };

    // Build deduplicated ordered path list.
    let mut seen_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut input_paths: Vec<PathBuf> = Vec::new();
    if auto_scanned {
        for acc in udev_map.values() {
            if seen_keys.insert(
                std::fs::metadata(&acc.path)
                    .ok()
                    .and_then(|m| device_key_for(&m))
                    .map(|(k, _, _)| k)
                    .unwrap_or(DeviceKey::File(0, 0)),
            ) {
                input_paths.push(acc.path.clone());
            }
        }
    } else {
        for path in devices {
            let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            let is_new = match std::fs::metadata(&canon)
                .ok()
                .and_then(|md| device_key_for(&md))
            {
                Some((key, _, _)) => seen_keys.insert(key),
                None => seen_canon.insert(canon),
            };
            if is_new {
                input_paths.push(path.clone());
            }
        }
    }

    // First pass: collect real block parent_dev_nums present in input so we
    // never synthesize duplicate virtual GPT slices for whole disks whose
    // kernel partition nodes are already in the candidate set.
    let mut parents_with_kernel_parts: BTreeSet<(u32, u32)> = BTreeSet::new();
    for path in &input_paths {
        if let Ok(canon) = std::fs::canonicalize(path)
            && let Ok(md) = std::fs::metadata(&canon)
            && let Some((_, dev_num, true)) = device_key_for(&md)
            && let Some(parent) = resolve_parent_dev_num(dev_num.0, dev_num.1)
        {
            parents_with_kernel_parts.insert(parent);
        }
    }

    let mut sources: Vec<CandidateSource> = Vec::new();
    let mut anchored: Vec<AnchoredReplica> = Vec::new();

    let log_skip = |msg: std::fmt::Arguments<'_>| {
        if auto_scanned {
            log::debug!("auto-scan: {msg}");
        } else {
            log::warn!("degraded probe: {msg}");
        }
    };

    for path in &input_paths {
        let canon = match std::fs::canonicalize(path) {
            Ok(c) => c,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unreadable path {}: {e}",
                    path.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("resolve {}", path.display())),
        };
        let file = match std::fs::File::open(&canon) {
            Ok(f) => f,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unreadable device {}: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };
        let md = match file.metadata() {
            Ok(md) => md,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unstatable device {}: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("stat {}", canon.display())),
        };
        let Some((key, dev_num, is_block)) = device_key_for(&md) else {
            if skip_unreadable {
                log_skip(format_args!(
                    "skipping unsupported device type {}",
                    canon.display()
                ));
                continue;
            }
            bail!(
                "unsupported device type {} (expected block device or regular file)",
                canon.display()
            );
        };
        let geo = match backing_geometry(&file) {
            Ok(g) => g,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping {} geometry error: {e:#}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("geometry {}", canon.display())),
        };
        if geo.size_bytes == 0 && skip_unreadable {
            log_skip(format_args!(
                "skipping zero-size device {}",
                canon.display()
            ));
            continue;
        }
        let dev_len = geo.size_bytes;
        let logical_bs = 1u64 << geo.logical_bs_shift;
        let parent_dev_num = if is_block {
            resolve_parent_dev_num(dev_num.0, dev_num.1)
        } else {
            None
        };

        let udev = udev_map.get(&key);
        let hw_ids: Vec<String> = udev
            .map(|u| u.hw_ids.iter().cloned().collect())
            .unwrap_or_default();
        let mut part_uuid = udev.and_then(|u| u.part_uuid.clone());
        let mut gpt_type_guid = udev.and_then(|u| u.gpt_type_guid.clone());
        let mut gpt_disk_guid: Option<String> = None;

        if is_block
            && let Some(parent) = parent_dev_num
            && (part_uuid.is_none() || gpt_type_guid.is_none())
            && let Some((pu, tg, dg)) = lookup_kernel_partition_gpt(dev_num.0, dev_num.1, parent)
        {
            if part_uuid.is_none() {
                part_uuid = Some(pu);
            }
            if gpt_type_guid.is_none() {
                gpt_type_guid = Some(tg);
            }
            gpt_disk_guid = Some(dg);
        }

        let fdev = match FileDev::open(&canon, false) {
            Ok(d) => d,
            Err(e) if skip_unreadable => {
                log_skip(format_args!("skipping {}: {e}", canon.display()));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };

        // 1. Direct tail anchor check (v1 TailAll OR v2 kernel Partition 2).
        let direct_anchor = match smol::block_on(probe_anchor(&fdev)) {
            Ok(a) => a,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping {} after anchor IO error: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => bail!("probe {}: {e}", canon.display()),
        };

        let fs_sig = probe_fs_signature(&file, dev_len, logical_bs)
            .ok()
            .flatten();

        if let Some(anchor) = direct_anchor {
            let geom = geometry_from_anchor(fdev.len_bytes(), &anchor).map_err(|e| {
                anyhow::anyhow!(
                    "{}: anchor meta_len {} invalid: {e}",
                    canon.display(),
                    anchor.meta_len
                )
            })?;
            let cand = CandidateDevice {
                path: canon.clone(),
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num,
                part_uuid,
                gpt_disk_guid,
                gpt_type_guid,
                hw_ids,
                fs_sig,
                anchor: Some(anchor),
            };
            anchored.push(AnchoredReplica {
                key,
                path: canon.clone(),
                anchor,
                geom,
                meta_slice_off: 0,
                meta_slice_len: fdev.len_bytes(),
                meta_cand: cand.clone(),
                paired_gpt_p1: None,
            });
            sources.push(CandidateSource {
                key,
                cand,
                slice_offset: 0,
                gpt_p1: None,
            });
            continue;
        }

        // 2. No direct anchor: check if this is a whole-disk/regular `.img`
        // carrying a valid UEFI GPT table.
        let gpt_opt = if parent_dev_num.is_none() {
            try_read_gpt_any_lbs(&file, dev_len, logical_bs, is_block)
        } else {
            None
        };

        if let Some(gpt) = gpt_opt {
            let disk_guid_str = gpt.disk_guid_str();
            let lbs = gpt.logical_bs;

            // 2a. Check for a ParityMeta Partition 2 inside this GPT disk/image.
            let mut found_gpt_meta_anchor = false;
            for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
                let p2_start = p2.start_bytes(lbs);
                let p2_len = p2.len_bytes(lbs);
                let Some(p2_end) = p2_start.checked_add(p2_len) else {
                    continue;
                };
                if p2_end > fdev.len_bytes() {
                    continue;
                }
                let Ok(p2_win) = WindowedDev::new(&fdev, p2_start, p2_len) else {
                    continue;
                };
                if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&p2_win))
                    && anchor.is_dedicated_partition()
                {
                    let geom = geometry_from_anchor(p2_len, &anchor).map_err(|e| {
                        anyhow::anyhow!(
                            "{} GPT part {}: anchor meta_len {} invalid: {e}",
                            canon.display(),
                            p2.part_num,
                            anchor.meta_len
                        )
                    })?;
                    let p1_parts = gpt.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES);
                    let paired_gpt_p1 = if p1_parts.len() == 1 {
                        let p1 = p1_parts[0];
                        Some((p1.start_bytes(lbs), p1.len_bytes(lbs), p1.part_uuid_str()))
                    } else {
                        None
                    };
                    let meta_cand = CandidateDevice {
                        path: canon.clone(),
                        dev_len_bytes: p2_len,
                        dev_num: (dev_num.0, dev_num.1.wrapping_add(p2.part_num)),
                        parent_dev_num: Some(dev_num),
                        part_uuid: Some(p2.part_uuid_str()),
                        gpt_disk_guid: Some(disk_guid_str.clone()),
                        gpt_type_guid: Some(FERRAID_META_TYPE_GUID.to_ascii_lowercase()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        anchor: Some(anchor),
                    };
                    anchored.push(AnchoredReplica {
                        key,
                        path: canon.clone(),
                        anchor,
                        geom,
                        meta_slice_off: p2_start,
                        meta_slice_len: p2_len,
                        meta_cand,
                        paired_gpt_p1: paired_gpt_p1.clone(),
                    });
                    if let Some((p1_start, p1_len, p1_uuid)) = paired_gpt_p1 {
                        sources.push(CandidateSource {
                            key,
                            cand: CandidateDevice {
                                path: canon.clone(),
                                dev_len_bytes: p1_len,
                                dev_num: (dev_num.0, dev_num.1.wrapping_add(1)),
                                parent_dev_num: Some(dev_num),
                                part_uuid: Some(p1_uuid),
                                gpt_disk_guid: Some(disk_guid_str.clone()),
                                gpt_type_guid: Some(FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase()),
                                hw_ids: Vec::new(),
                                fs_sig: None,
                                anchor: None,
                            },
                            slice_offset: p1_start,
                            gpt_p1: Some((p1_start, p1_len)),
                        });
                    }
                    found_gpt_meta_anchor = true;
                }
            }
            if found_gpt_meta_anchor {
                continue;
            }

            // 2b. Non-anchored GPT disk/image (ParityMeta data disk or OffArray
            // data/parity disk): emit the whole-disk candidate AND (when no
            // real kernel partition nodes exist for this disk) virtual slices
            // for its GPT partitions.
            let gpt_p1 = gpt
                .partition(1)
                .map(|p1| (p1.start_bytes(lbs), p1.len_bytes(lbs)));
            sources.push(CandidateSource {
                key,
                cand: CandidateDevice {
                    path: canon.clone(),
                    dev_len_bytes: dev_len,
                    dev_num,
                    parent_dev_num: None,
                    part_uuid: None,
                    gpt_disk_guid: Some(disk_guid_str.clone()),
                    gpt_type_guid: None,
                    hw_ids,
                    fs_sig,
                    anchor: None,
                },
                slice_offset: 0,
                gpt_p1,
            });
            if !is_block || !parents_with_kernel_parts.contains(&dev_num) {
                for part in &gpt.partitions {
                    let p_start = part.start_bytes(lbs);
                    let p_len = part.len_bytes(lbs);
                    let Some(p_end) = p_start.checked_add(p_len) else {
                        continue;
                    };
                    if p_end > dev_len {
                        continue;
                    }
                    let p_fs = probe_fs_signature_at_offset(&file, p_start, p_len);
                    sources.push(CandidateSource {
                        key,
                        cand: CandidateDevice {
                            path: canon.clone(),
                            dev_len_bytes: p_len,
                            dev_num: (dev_num.0, dev_num.1.wrapping_add(part.part_num)),
                            parent_dev_num: Some(dev_num),
                            part_uuid: Some(part.part_uuid_str()),
                            gpt_disk_guid: Some(disk_guid_str.clone()),
                            gpt_type_guid: Some(part.type_guid_str()),
                            hw_ids: Vec::new(),
                            fs_sig: p_fs,
                            anchor: None,
                        },
                        slice_offset: p_start,
                        gpt_p1: Some((p_start, p_len)),
                    });
                }
            }
            continue;
        }

        // 3. Plain unpartitioned device or kernel partition node (no anchor, no GPT).
        sources.push(CandidateSource {
            key,
            cand: CandidateDevice {
                path: canon,
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num,
                part_uuid,
                gpt_disk_guid,
                gpt_type_guid,
                hw_ids,
                fs_sig,
                anchor: None,
            },
            slice_offset: 0,
            gpt_p1: None,
        });
    }

    Ok((sources, anchored))
}

fn find_source_for_binding<'a>(
    sources: &'a [CandidateSource],
    binding: &MemberBinding,
) -> Result<&'a CandidateSource> {
    sources
        .iter()
        .find(|s| {
            s.cand.dev_num == binding.candidate.dev_num && s.cand.path == binding.candidate.path
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "internal error: bound candidate {} not found in candidate source list",
                binding.candidate.path.display()
            )
        })
}

fn select_host_config<'a>(
    host_configs: &'a [(PathBuf, ferraid_core::config_store::ConfigEnvelope)],
    pool_hint: Option<&str>,
    candidates: &[CandidateDevice],
    bind_policy: BindPolicy,
) -> Result<&'a ferraid_core::config_store::ConfigEnvelope> {
    anyhow::ensure!(
        !host_configs.is_empty(),
        "no ferraid member anchors found and no local host pool configs exist"
    );
    if let Some(hint) = pool_hint {
        let exact: Vec<_> = host_configs
            .iter()
            .filter(|(_, env)| {
                env.meta.array_name == hint
                    || env.meta.array_guid.to_hex().eq_ignore_ascii_case(hint)
            })
            .collect();
        if exact.len() == 1 {
            return Ok(&exact[0].1);
        }
        if exact.len() > 1 {
            bail!(
                "pool hint '{hint}' matches {} local host configs; specify the full 64-hex pool GUID",
                exact.len()
            );
        }
        let lower = hint.to_ascii_lowercase();
        if lower.len() >= 8 && lower.bytes().all(|b| b.is_ascii_hexdigit()) {
            let prefix: Vec<_> = host_configs
                .iter()
                .filter(|(_, env)| env.meta.array_guid.to_hex().starts_with(&lower))
                .collect();
            if prefix.len() == 1 {
                return Ok(&prefix[0].1);
            }
            if prefix.len() > 1 {
                bail!(
                    "pool GUID prefix '{hint}' is ambiguous ({} local host configs match)",
                    prefix.len()
                );
            }
        }
        let available: Vec<String> = host_configs
            .iter()
            .map(|(_, e)| {
                format!(
                    "{} ({}…)",
                    e.meta.array_name,
                    &e.meta.array_guid.to_hex()[..12]
                )
            })
            .collect();
        bail!(
            "no local host pool config matching '{hint}'; available: {}",
            available.join(", ")
        );
    }

    if host_configs.len() == 1 {
        return Ok(&host_configs[0].1);
    }

    // Multiple local host configs and no hint: see if uniquely one binds the given devices.
    let mut matching: Vec<&ferraid_core::config_store::ConfigEnvelope> = Vec::new();
    for (_, env) in host_configs {
        let res = bind_array_members(&env.meta, candidates, bind_policy);
        if res.is_ok() && !res.bindings.is_empty() {
            matching.push(env);
        }
    }
    match matching.len() {
        1 => Ok(matching[0]),
        _ => {
            let available: Vec<String> = host_configs
                .iter()
                .map(|(_, e)| {
                    format!(
                        "{} ({}…)",
                        e.meta.array_name,
                        &e.meta.array_guid.to_hex()[..12]
                    )
                })
                .collect();
            bail!(
                "multiple local host pool configs exist ({}); specify pool name or GUID",
                available.join(", ")
            )
        }
    }
}

fn payload_window_for_source(
    src: &CandidateSource,
    m: &MemberMeta,
    dev_len: u64,
) -> Result<(u64, u64)> {
    let usable = m.effective_usable();
    let offset = if src.slice_offset > 0 {
        src.slice_offset
            .checked_add(m.io_offset)
            .ok_or_else(|| anyhow::anyhow!("member {} payload offset overflow", m.name))?
    } else if m.io_offset > 0 {
        m.io_offset
    } else if let Some((p1_start, p1_len)) = src.gpt_p1
        && p1_len >= usable
        && src.cand.fs_sig.is_none()
    {
        p1_start
    } else {
        0
    };
    let end = offset
        .checked_add(usable)
        .ok_or_else(|| anyhow::anyhow!("member {} payload range overflow", m.name))?;
    anyhow::ensure!(
        end <= dev_len,
        "member {} ({}) backing device {} too small: need [{}..{}), have {} bytes",
        m.name,
        m.guid,
        src.cand.path.display(),
        offset,
        end,
        dev_len
    );
    Ok((offset, usable))
}

fn format_bind_errors(errors: &[identity_bind::BindError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn zero_write_report(seqno: u64) -> AssembleReport {
    AssembleReport {
        adopted_seqno: seqno,
        repropagated: Vec::new(),
        torn_adopted: false,
        host_repropagated: false,
        tentative_discarded: false,
        tentative_rolled_forward: false,
    }
}

fn make_raw_standin(tag: &str, min_len: u64, reactor: &UringReactor) -> Result<UringDev> {
    static STANDIN_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STANDIN_SEQ.fetch_add(1, Ordering::Relaxed);
    let len = align_up(min_len.max(PAGE_SIZE as u64), PAGE_SIZE as u64);
    let path = std::env::temp_dir().join(format!(
        "ferraid-standin-{}-{}-{seq}.img",
        std::process::id(),
        tag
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
    let _ = std::fs::remove_file(&path);
    Ok(dev)
}

/// Mode-aware pool assembly across `TailAll`, `ParityMeta`, and `OffArray`
/// (Design 01 §2–§5), uniformly returning a monomorphized
/// `ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>` (zero `dyn Trait`).
pub fn assemble_with_options(
    devices: &[PathBuf],
    opts: &AssembleOptions,
    reactor: &Rc<UringReactor>,
) -> Result<PoolAssemblyV2> {
    let exe = Rc::new(smol::LocalExecutor::new());
    let driver = RingDriver {
        exe: &exe,
        reactor: reactor.as_ref(),
    };
    let (sources, anchored) = inspect_devices_readonly(devices, opts)?;
    let mut open_cache = OpenDevCache::new((**reactor).clone());

    if !anchored.is_empty() {
        // Every anchored replica must belong to ONE array.
        let array_guid = anchored[0].anchor.array_guid;
        if anchored.iter().any(|a| a.anchor.array_guid != array_guid) {
            let mut groups: BTreeMap<Guid, Vec<&Path>> = BTreeMap::new();
            for a in &anchored {
                groups.entry(a.anchor.array_guid).or_default().push(&a.path);
            }
            let mut msg = String::from("the given devices belong to different arrays:");
            for (g, paths) in &groups {
                msg.push_str(&format!(
                    "\n  array {g}: {}",
                    paths
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            bail!("{msg}");
        }

        let is_v2_dedicated = anchored.iter().any(|a| a.anchor.is_dedicated_partition());
        if !is_v2_dedicated {
            return assemble_tail_all_v2(
                anchored,
                opts,
                &driver,
                &mut open_cache,
                reactor.as_ref(),
            );
        }
        return assemble_parity_meta_with_anchors(
            array_guid,
            sources,
            anchored,
            opts,
            &driver,
            &mut open_cache,
            reactor.as_ref(),
        );
    }

    // Zero on-disk anchors: resolve pool from PosixHostConfigStore (OffArray, or
    // P=1 ParityMeta sole-parity-absent degraded boot).
    let host_base = host_pools_dir(opts.host_config_dir.as_deref());
    let host_configs = scan_host_configs(&host_base);
    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let chosen_env = select_host_config(
        &host_configs,
        opts.pool_hint.as_deref(),
        &all_cands,
        opts.bind_policy,
    )?;
    let array_guid = chosen_env.meta.array_guid;
    let host_store = store_for_pool(
        opts.host_config_dir.as_deref(),
        array_guid,
        &opts.extra_config_mirrors,
    )?;

    match chosen_env.meta.metadata_mode {
        MetadataMode::ParityMeta => assemble_parity_meta_host_only(
            array_guid,
            host_store,
            sources,
            opts,
            &driver,
            &mut open_cache,
            reactor.as_ref(),
        ),
        MetadataMode::OffArray => assemble_offarray(
            array_guid,
            host_store,
            sources,
            opts,
            &driver,
            &mut open_cache,
            reactor.as_ref(),
        ),
        MetadataMode::TailAll => bail!(
            "pool '{}' ({}) is legacy TailAll and requires at least one anchored member device",
            chosen_env.meta.array_name,
            array_guid
        ),
    }
}

fn assemble_tail_all_v2(
    anchored: Vec<AnchoredReplica>,
    opts: &AssembleOptions,
    driver: &RingDriver<'_>,
    open_cache: &mut OpenDevCache,
    reactor: &UringReactor,
) -> Result<PoolAssemblyV2> {
    let array_guid = anchored[0].anchor.array_guid;
    let mut opened: Vec<(AnchoredReplica, UringDev)> = Vec::with_capacity(anchored.len());
    for rep in anchored {
        match open_cache.open(rep.key, &rep.path) {
            Ok(dev) => opened.push((rep, dev)),
            Err(e) if opts.allow_degraded && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable TailAll member {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }
    anyhow::ensure!(!opened.is_empty(), "no readable member devices found");

    let mut mirror_input: Vec<(WindowedDev<UringDev>, MetaGeometry)> =
        Vec::with_capacity(opened.len());
    for (rep, dev) in &opened {
        mirror_input.push((UringSlice::whole(dev.clone()).to_window()?, rep.geom));
    }
    let trust_host = opts.trust_host_config;
    let mut mirror = driver
        .drive(async move {
            ConfigMirror::read_agree_with_host(
                mirror_input,
                PosixHostConfigStore::disabled(),
                Some(&array_guid),
                trust_host,
            )
            .await
        })?
        .map_err(|e| anyhow::anyhow!("assemble mirrored config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    let by_guid: BTreeMap<Guid, usize> = opened
        .iter()
        .enumerate()
        .map(|(i, (r, _))| (r.anchor.disk_guid, i))
        .collect();

    for (r, _) in &opened {
        if let Some(m) = meta.member(r.anchor.disk_guid)
            && m.role != r.anchor.role
        {
            log::warn!(
                "{}: anchor role hint {:?} disagrees with config role {:?} for member {}; trusting config",
                r.path.display(),
                r.anchor.role,
                m.role,
                m.name
            );
        }
        let g = r.anchor.disk_guid;
        let known = meta.member(g).is_some()
            || meta
                .replacements
                .iter()
                .any(|rep| rep.old == g || rep.new == g);
        if !known {
            log::warn!(
                "{}: carries this array's anchor but is not in config (stale/ejected?) — excluding",
                r.path.display()
            );
        }
    }

    let mut data: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        let present = by_guid.get(&m.guid).copied();
        match (m.state, present) {
            (MemberState::Ok, Some(i)) => {
                let (rep, dev) = &opened[i];
                let recorded_usable = m.effective_usable();
                anyhow::ensure!(
                    rep.geom.usable() >= recorded_usable,
                    "data member {} shrank below its recorded usable size ({} < {})",
                    m.name,
                    rep.geom.usable(),
                    recorded_usable
                );
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev: dev.clone(),
                    payload_offset: 0,
                    payload_len: recorded_usable,
                    meta: Some((UringSlice::whole(dev.clone()), rep.geom)),
                    path: rep.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, Some(i)) if opts.allow_degraded => {
                let (rep, dev) = &opened[i];
                let recorded_usable = m.effective_usable();
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev: dev.clone(),
                    payload_offset: 0,
                    payload_len: recorded_usable,
                    meta: Some((UringSlice::whole(dev.clone()), rep.geom)),
                    path: rep.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) if opts.allow_degraded => {
                let recorded_usable = m.effective_usable();
                let dev = make_raw_standin(&format!("data-{}", m.name), recorded_usable, reactor)?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: recorded_usable,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: m.state == MemberState::Ok,
                });
            }
            (MemberState::Failed, _) => bail!(
                "data member {} ({}) is marked failed; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
            (MemberState::Ok, None) => bail!(
                "data member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let io_align = data
        .iter()
        .map(|d| d.dev.io_align() as u64)
        .chain(opened.iter().map(|(_, d)| d.io_align() as u64))
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        let present = by_guid.get(&m.guid).copied();
        match (m.state, present) {
            (MemberState::Ok, Some(i)) | (MemberState::Failed, Some(i)) => {
                let (rep, dev) = &opened[i];
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev: dev.clone(),
                    payload_offset: 0,
                    payload_len: rep.geom.usable(),
                    meta: Some((UringSlice::whole(dev.clone()), rep.geom)),
                    path: rep.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, None) => {
                let dev = make_raw_standin(
                    &format!("parity-{}", m.name),
                    parity_cover.max(m.effective_usable()),
                    reactor,
                )?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: parity_cover.max(m.effective_usable()),
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: false,
                });
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                let len = parity_cover.max(m.effective_usable());
                let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: true,
                });
            }
            (MemberState::Ok, None) => bail!(
                "parity member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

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
    mirror.retain_disks(|i| active_guids.contains(&opened[i].0.anchor.disk_guid));

    let (mirror, assemble_report) = if opts.read_only {
        (mirror, zero_write_report(seqno))
    } else {
        driver
            .drive(async move {
                let rep = mirror.roll_forward().await?;
                Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, rep))
            })?
            .map_err(|e| anyhow::anyhow!("roll forward mirrored config: {e}"))?
    };

    Ok(PoolAssemblyV2 {
        meta,
        seqno,
        assemble_report,
        locality: PoolLocality::Local,
        data,
        parity,
        mirror,
        pending_identity_refreshes: Vec::new(),
        offarray_meta_dir: None,
        config_redundancy_warning: None,
    })
}

fn assemble_parity_meta_with_anchors(
    array_guid: Guid,
    sources: Vec<CandidateSource>,
    anchored: Vec<AnchoredReplica>,
    opts: &AssembleOptions,
    driver: &RingDriver<'_>,
    open_cache: &mut OpenDevCache,
    reactor: &UringReactor,
) -> Result<PoolAssemblyV2> {
    let host_base = host_pools_dir(opts.host_config_dir.as_deref());
    let locality = classify_pool_locality(array_guid, &host_base);

    let mut opened_meta: Vec<(AnchoredReplica, UringSlice)> = Vec::with_capacity(anchored.len());
    for rep in anchored {
        match open_cache.open(rep.key, &rep.path) {
            Ok(dev) => {
                let slice = UringSlice::new(dev, rep.meta_slice_off, rep.meta_slice_len);
                opened_meta.push((rep, slice));
            }
            Err(e) if opts.allow_degraded && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable ParityMeta Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }
    anyhow::ensure!(
        !opened_meta.is_empty(),
        "no readable ParityMeta metadata partitions found"
    );

    let host_store = store_for_pool(
        opts.host_config_dir.as_deref(),
        array_guid,
        &opts.extra_config_mirrors,
    )?;

    let mut mirror_input: Vec<(WindowedDev<UringDev>, MetaGeometry)> =
        Vec::with_capacity(opened_meta.len());
    for (rep, slice) in &opened_meta {
        mirror_input.push((slice.to_window()?, rep.geom));
    }
    let trust_host = opts.trust_host_config;
    let mut mirror = driver
        .drive(async move {
            ConfigMirror::read_agree_with_host(
                mirror_input,
                host_store,
                Some(&array_guid),
                trust_host,
            )
            .await
        })?
        .map_err(|e| anyhow::anyhow!("assemble ParityMeta config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    // Enforce Doc 1 §4.2 foreign pool refusal BEFORE any writes.
    if locality == PoolLocality::Foreign && !opts.allow_foreign {
        bail!(
            "pool '{}' ({}) is FOREIGN (no local host config in {}); \
             run `ferraidd import {}` to import it before starting",
            meta.array_name,
            array_guid,
            host_base.display(),
            meta.array_name
        );
    }

    anyhow::ensure!(
        meta.metadata_mode == MetadataMode::ParityMeta,
        "expected MetadataMode::ParityMeta for v2 dedicated anchors, found {:?}",
        meta.metadata_mode
    );

    // Exclude dedicated Partition 2 metadata containers and Ferraid parity
    // payload partitions from data-member identity binding candidates. Parity
    // members in `ParityMeta` mode are bound strictly by Partition 2 anchor +
    // `pair_parity_meta_partition`, never via `DataDiskIdentity::fs_sig`.
    let bind_sources: Vec<&CandidateSource> = sources
        .iter()
        .filter(|s| {
            !s.cand.anchor.is_some_and(|a| a.is_dedicated_partition())
                && !s.cand.gpt_type_guid.as_deref().is_some_and(|g| {
                    g.eq_ignore_ascii_case(FERRAID_PARITY_TYPE_GUID)
                        || g.eq_ignore_ascii_case(FERRAID_META_TYPE_GUID)
                })
        })
        .collect();
    let bind_cands: Vec<CandidateDevice> = bind_sources.iter().map(|s| s.cand.clone()).collect();
    let data_members: Vec<MemberMeta> = meta.members_of(MemberRole::Data).cloned().collect();
    let bind_res = bind_members(
        &meta.array_name,
        &data_members,
        &bind_cands,
        opts.bind_policy,
    );
    if !bind_res.is_ok() {
        bail!(
            "member identity binding failed for pool '{}': {}",
            meta.array_name,
            format_bind_errors(&bind_res.errors)
        );
    }

    let pending_identity_refreshes: Vec<MemberBinding> = bind_res
        .bindings
        .iter()
        .filter(|b| b.needs_identity_commit())
        .cloned()
        .collect();

    // Assemble data members (zero ferraid bytes on data disks).
    let mut data: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        let bound = bind_res.binding_for(m.guid);
        match (m.state, bound) {
            (MemberState::Ok, Some(b)) => {
                let src = find_source_for_binding(&sources, b)?;
                let dev = open_cache.open(src.key, &src.cand.path)?;
                let (payload_offset, payload_len) =
                    payload_window_for_source(src, m, dev.len_bytes())?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, Some(b)) if opts.allow_degraded => {
                let src = find_source_for_binding(&sources, b)?;
                let dev = open_cache.open(src.key, &src.cand.path)?;
                let (payload_offset, payload_len) =
                    payload_window_for_source(src, m, dev.len_bytes())?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) if opts.allow_degraded => {
                let len = m.effective_usable();
                let dev = make_raw_standin(&format!("data-{}", m.name), len, reactor)?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: m.state == MemberState::Ok,
                });
            }
            (MemberState::Failed, _) => bail!(
                "data member {} ({}) is marked failed; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
            (MemberState::Ok, None) => bail!(
                "data member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let by_meta_guid: BTreeMap<Guid, usize> = opened_meta
        .iter()
        .enumerate()
        .map(|(i, (r, _))| (r.anchor.disk_guid, i))
        .collect();

    struct ResolvedParityDisk {
        dev: UringDev,
        payload_offset: u64,
        payload_len: u64,
        meta_slice: UringSlice,
        geom: MetaGeometry,
        path: PathBuf,
        meta_path: Option<PathBuf>,
    }

    // Pre-open present parity Partition 1s so `io_align` includes all present parity devices.
    let mut parity_aligns: Vec<u64> = Vec::new();
    let mut resolved_parity: Vec<Option<ResolvedParityDisk>> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        if let Some(&idx) = by_meta_guid.get(&m.guid) {
            let (rep, meta_slice) = &opened_meta[idx];
            if let Some((p1_start, p1_len, ref p1_uuid)) = rep.paired_gpt_p1 {
                if let Some(expected_pu) =
                    m.identity.as_ref().and_then(|id| id.part_uuid.as_deref())
                    && !expected_pu.eq_ignore_ascii_case(p1_uuid)
                {
                    bail!(
                        "parity member '{}' ({}) GPT Partition 1 PARTUUID mismatch: expected {}, found {}",
                        m.name,
                        m.guid,
                        expected_pu,
                        p1_uuid
                    );
                }
                let required = m
                    .io_offset
                    .checked_add(m.effective_usable())
                    .ok_or_else(|| anyhow::anyhow!("parity member {} range overflow", m.name))?;
                anyhow::ensure!(
                    p1_len >= required,
                    "parity member '{}' ({}) GPT Partition 1 too small: need {required} bytes, found {p1_len}",
                    m.name,
                    m.guid
                );
                let payload_dev = meta_slice.dev.clone();
                let payload_off = p1_start
                    .checked_add(m.io_offset)
                    .ok_or_else(|| anyhow::anyhow!("parity member {} offset overflow", m.name))?;
                parity_aligns.push(payload_dev.io_align() as u64);
                resolved_parity.push(Some(ResolvedParityDisk {
                    dev: payload_dev,
                    payload_offset: payload_off,
                    payload_len: m.effective_usable(),
                    meta_slice: meta_slice.clone(),
                    geom: rep.geom,
                    path: rep.path.clone(),
                    meta_path: None,
                }));
            } else {
                // Kernel partition node: pair Partition 2 with sibling Partition 1 via identity_bind.
                let p1_cand = pair_parity_meta_partition(&all_cands, &rep.meta_cand, m)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let p1_src = sources
                    .iter()
                    .find(|s| s.cand.dev_num == p1_cand.dev_num && s.cand.path == p1_cand.path)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "paired parity Partition 1 {} missing from source list",
                            p1_cand.path.display()
                        )
                    })?;
                let payload_dev = open_cache.open(p1_src.key, &p1_src.cand.path)?;
                let (payload_off, payload_len) =
                    payload_window_for_source(p1_src, m, payload_dev.len_bytes())?;
                parity_aligns.push(payload_dev.io_align() as u64);
                resolved_parity.push(Some(ResolvedParityDisk {
                    dev: payload_dev,
                    payload_offset: payload_off,
                    payload_len,
                    meta_slice: meta_slice.clone(),
                    geom: rep.geom,
                    path: p1_src.cand.path.clone(),
                    meta_path: Some(rep.path.clone()),
                }));
            }
        } else {
            resolved_parity.push(None);
        }
    }

    let io_align = data
        .iter()
        .map(|d| d.dev.io_align() as u64)
        .chain(parity_aligns)
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDiskV2> = Vec::new();
    for (m, resolved) in meta.members_of(MemberRole::Parity).zip(resolved_parity) {
        match (m.state, resolved) {
            (MemberState::Ok, Some(rp)) | (MemberState::Failed, Some(rp)) => {
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev: rp.dev,
                    payload_offset: rp.payload_offset,
                    payload_len: rp.payload_len,
                    meta: Some((rp.meta_slice, rp.geom)),
                    path: rp.path,
                    meta_path: rp.meta_path,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, None) => {
                let len = parity_cover.max(m.effective_usable());
                let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: false,
                });
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                let len = parity_cover.max(m.effective_usable());
                let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: true,
                });
            }
            (MemberState::Ok, None) => bail!(
                "parity member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    // Narrow ConfigMirror to active (Ok, present, non-standin) parity Partition 2 replicas.
    let active_parity_guids: BTreeSet<Guid> = parity
        .iter()
        .filter(|p| p.member.state == MemberState::Ok && !p.standin)
        .map(|p| p.member.guid)
        .collect();
    mirror.retain_disks(|i| active_parity_guids.contains(&opened_meta[i].0.anchor.disk_guid));
    anyhow::ensure!(
        !active_parity_guids.is_empty() || mirror.host().is_enabled(),
        "no active config replicas remain for pool '{}'",
        meta.array_name
    );

    let (mirror, assemble_report) = if opts.read_only {
        (mirror, zero_write_report(seqno))
    } else {
        driver
            .drive(async move {
                let rep = mirror.roll_forward().await?;
                Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, rep))
            })?
            .map_err(|e| anyhow::anyhow!("roll forward ParityMeta config: {e}"))?
    };

    Ok(PoolAssemblyV2 {
        meta,
        seqno,
        assemble_report,
        locality,
        data,
        parity,
        mirror,
        pending_identity_refreshes,
        offarray_meta_dir: None,
        config_redundancy_warning: None,
    })
}

fn assemble_parity_meta_host_only(
    array_guid: Guid,
    host_store: PosixHostConfigStore,
    sources: Vec<CandidateSource>,
    opts: &AssembleOptions,
    driver: &RingDriver<'_>,
    open_cache: &mut OpenDevCache,
    reactor: &UringReactor,
) -> Result<PoolAssemblyV2> {
    let trust_host = opts.trust_host_config;
    let mirror = driver
        .drive(async move {
            ConfigMirror::read_agree_with_host(
                Vec::<(WindowedDev<UringDev>, MetaGeometry)>::new(),
                host_store,
                Some(&array_guid),
                trust_host,
            )
            .await
        })?
        .map_err(|e| anyhow::anyhow!("assemble host-only ParityMeta config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    anyhow::ensure!(
        opts.allow_degraded,
        "pool '{}' ({}) has zero parity disks present; re-run with --allow-degraded to start \
         degraded from host config",
        meta.array_name,
        array_guid
    );

    // Bind ONLY `MemberRole::Data` members (`ParityMeta` parity disks are bound
    // strictly by Partition 2 anchor + `pair_parity_meta_partition`, never
    // `DataDiskIdentity::fs_sig`).
    let bind_cands: Vec<CandidateDevice> = sources
        .iter()
        .filter(|s| {
            !s.cand.anchor.is_some_and(|a| a.is_dedicated_partition())
                && !s.cand.gpt_type_guid.as_deref().is_some_and(|g| {
                    g.eq_ignore_ascii_case(FERRAID_PARITY_TYPE_GUID)
                        || g.eq_ignore_ascii_case(FERRAID_META_TYPE_GUID)
                })
        })
        .map(|s| s.cand.clone())
        .collect();
    let data_members: Vec<MemberMeta> = meta.members_of(MemberRole::Data).cloned().collect();
    let bind_res = bind_members(
        &meta.array_name,
        &data_members,
        &bind_cands,
        opts.bind_policy,
    );
    if !bind_res.is_ok() {
        bail!(
            "member identity binding failed for pool '{}': {}",
            meta.array_name,
            format_bind_errors(&bind_res.errors)
        );
    }
    let pending_identity_refreshes: Vec<MemberBinding> = bind_res
        .bindings
        .iter()
        .filter(|b| b.needs_identity_commit())
        .cloned()
        .collect();

    let mut data: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        let bound = bind_res.binding_for(m.guid);
        match (m.state, bound) {
            (MemberState::Ok, Some(b)) | (MemberState::Failed, Some(b)) => {
                let src = find_source_for_binding(&sources, b)?;
                let dev = open_cache.open(src.key, &src.cand.path)?;
                let (payload_offset, payload_len) =
                    payload_window_for_source(src, m, dev.len_bytes())?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) => {
                let len = m.effective_usable();
                let dev = make_raw_standin(&format!("data-{}", m.name), len, reactor)?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: m.state == MemberState::Ok,
                });
            }
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let io_align = data
        .iter()
        .map(|d| d.dev.io_align() as u64)
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        let len = parity_cover.max(m.effective_usable());
        let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
        parity.push(MemberDiskV2 {
            member: m.clone(),
            dev,
            payload_offset: 0,
            payload_len: len,
            meta: None,
            path: PathBuf::new(),
            meta_path: None,
            standin: true,
            absent_ok: m.state == MemberState::Ok,
        });
    }

    let (mirror, assemble_report) = if opts.read_only {
        (mirror, zero_write_report(seqno))
    } else {
        driver
            .drive(async move {
                let rep = mirror.roll_forward().await?;
                Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, rep))
            })?
            .map_err(|e| anyhow::anyhow!("roll forward host-only ParityMeta config: {e}"))?
    };

    Ok(PoolAssemblyV2 {
        meta,
        seqno,
        assemble_report,
        locality: PoolLocality::Local,
        data,
        parity,
        mirror,
        pending_identity_refreshes,
        offarray_meta_dir: None,
        config_redundancy_warning: None,
    })
}

fn assemble_offarray(
    array_guid: Guid,
    host_store: PosixHostConfigStore,
    sources: Vec<CandidateSource>,
    opts: &AssembleOptions,
    driver: &RingDriver<'_>,
    open_cache: &mut OpenDevCache,
    reactor: &UringReactor,
) -> Result<PoolAssemblyV2> {
    let config_redundancy_warning = host_store.check_offarray_redundancy();
    let offarray_meta_dir =
        resolve_offarray_meta_dir(host_store.pool_dir(), opts.offarray_meta_dir.as_deref())?;

    let trust_host = opts.trust_host_config;
    let mirror = driver
        .drive(async move {
            ConfigMirror::read_agree_with_host(
                Vec::<(WindowedDev<UringDev>, MetaGeometry)>::new(),
                host_store,
                Some(&array_guid),
                trust_host,
            )
            .await
        })?
        .map_err(|e| anyhow::anyhow!("assemble OffArray config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    anyhow::ensure!(
        meta.metadata_mode == MetadataMode::OffArray,
        "expected MetadataMode::OffArray, found {:?}",
        meta.metadata_mode
    );

    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let bind_res = bind_array_members(&meta, &all_cands, opts.bind_policy);
    if !bind_res.is_ok() {
        bail!(
            "member identity binding failed for OffArray pool '{}': {}",
            meta.array_name,
            format_bind_errors(&bind_res.errors)
        );
    }
    let pending_identity_refreshes: Vec<MemberBinding> = bind_res
        .bindings
        .iter()
        .filter(|b| b.needs_identity_commit())
        .cloned()
        .collect();

    let mut data: Vec<MemberDiskV2> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        let bound = bind_res.binding_for(m.guid);
        match (m.state, bound) {
            (MemberState::Ok, Some(b)) => {
                let src = find_source_for_binding(&sources, b)?;
                let dev = open_cache.open(src.key, &src.cand.path)?;
                let (payload_offset, payload_len) =
                    payload_window_for_source(src, m, dev.len_bytes())?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, Some(b)) if opts.allow_degraded => {
                let src = find_source_for_binding(&sources, b)?;
                let dev = open_cache.open(src.key, &src.cand.path)?;
                let (payload_offset, payload_len) =
                    payload_window_for_source(src, m, dev.len_bytes())?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) if opts.allow_degraded => {
                let len = m.effective_usable();
                let dev = make_raw_standin(&format!("data-{}", m.name), len, reactor)?;
                data.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: m.state == MemberState::Ok,
                });
            }
            (MemberState::Failed, _) => bail!(
                "data member {} ({}) is marked failed; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
            (MemberState::Ok, None) => bail!(
                "data member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    // Open bound parity disks first so `io_align` includes all present parity members.
    let mut opened_parity: Vec<Option<(UringDev, u64, u64, PathBuf)>> = Vec::new();
    let mut parity_aligns: Vec<u64> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        if let Some(b) = bind_res.binding_for(m.guid) {
            let src = find_source_for_binding(&sources, b)?;
            let dev = open_cache.open(src.key, &src.cand.path)?;
            let (payload_offset, payload_len) = payload_window_for_source(src, m, dev.len_bytes())?;
            parity_aligns.push(dev.io_align() as u64);
            opened_parity.push(Some((
                dev,
                payload_offset,
                payload_len,
                src.cand.path.clone(),
            )));
        } else {
            opened_parity.push(None);
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let io_align = data
        .iter()
        .map(|d| d.dev.io_align() as u64)
        .chain(parity_aligns)
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDiskV2> = Vec::new();
    for (m, bound) in meta.members_of(MemberRole::Parity).zip(opened_parity) {
        match (m.state, bound) {
            (MemberState::Ok, Some((dev, payload_offset, payload_len, path)))
            | (MemberState::Failed, Some((dev, payload_offset, payload_len, path))) => {
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path,
                    meta_path: None,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, None) => {
                let len = parity_cover.max(m.effective_usable());
                let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: false,
                });
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                let len = parity_cover.max(m.effective_usable());
                let dev = make_raw_standin(&format!("parity-{}", m.name), len, reactor)?;
                parity.push(MemberDiskV2 {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: true,
                });
            }
            (MemberState::Ok, None) => bail!(
                "parity member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    let (mirror, assemble_report) = if opts.read_only {
        (mirror, zero_write_report(seqno))
    } else {
        driver
            .drive(async move {
                let rep = mirror.roll_forward().await?;
                Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, rep))
            })?
            .map_err(|e| anyhow::anyhow!("roll forward OffArray config: {e}"))?
    };

    Ok(PoolAssemblyV2 {
        meta,
        seqno,
        assemble_report,
        locality: PoolLocality::Local,
        data,
        parity,
        mirror,
        pending_identity_refreshes,
        offarray_meta_dir: Some(offarray_meta_dir),
        config_redundancy_warning,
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
            && let Ok(Some(doc)) = smol::block_on(ferraid_core::config_store::read_best(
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

/// The scan directory: `--scan-dir` or the by-id default.
pub fn scan_dir_or_default(scan_dir: Option<PathBuf>) -> PathBuf {
    scan_dir.unwrap_or_else(|| PathBuf::from(DEFAULT_SCAN_DIR))
}

/// Member device paths for name-addressed verbs: explicit `--device` paths,
/// or the scanned member set of the pool named `pool`.
pub fn locate_pool_devices(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let dir = scan_dir_or_default(scan_dir);
    let group = select_pool(&dir, pool)?;
    let paths: Vec<PathBuf> = group.members.into_iter().map(|(p, _)| p).collect();
    println!(
        "scanned {}: found {} member device(s) for pool '{pool}'",
        dir.display(),
        paths.len()
    );
    Ok(paths)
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
    use crate::storage::member_format::{
        config_slot_bytes, generate_guid, parity_meta_geometry, write_member_anchor_v2,
    };
    use crate::storage::pool_create::format_pool;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::meta_region::{META_RESERVE_BYTES, PARITY_META_TAIL_BYTES};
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
        use ferraid_core::meta::{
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

    #[test]
    fn inspect_devices_readonly_auto_scan_skips_bad_candidates() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::{PermissionsExt, symlink};

        let root = TmpDir::new("auto_scan_skip");
        let backing = root.join("backing");
        let by_id = root.join("by-id");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();

        // Valid non-empty candidate.
        let good = backing.join("good.img");
        let f = std::fs::File::create(&good).unwrap();
        f.set_len(1 << 20).unwrap();
        drop(f);
        symlink(&good, by_id.join("ata-GOOD")).unwrap();

        // Zero-size regular file (e.g. empty media / unattached device).
        let empty = backing.join("empty.img");
        std::fs::File::create(&empty).unwrap();
        symlink(&empty, by_id.join("ata-EMPTY")).unwrap();

        // Dangling symlink.
        symlink(backing.join("missing.img"), by_id.join("ata-DANGLING")).unwrap();

        // FIFO (non-regular, non-block file).
        let fifo = backing.join("pipe.fifo");
        let c_fifo = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
        symlink(&fifo, by_id.join("ata-FIFO")).unwrap();

        // Permission-denied regular file (hits File::open error on non-root,
        // mirroring ENOMEDIUM on /dev/sr0).
        let unreadable = backing.join("unreadable.img");
        let f = std::fs::File::create(&unreadable).unwrap();
        f.set_len(1 << 20).unwrap();
        drop(f);
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
        symlink(&unreadable, by_id.join("ata-UNREADABLE")).unwrap();

        let opts = AssembleOptions {
            scan_dirs: Some(ScanDirs {
                by_id: Some(by_id),
                by_partuuid: None,
                by_parttypeuuid: None,
            }),
            ..AssembleOptions::default()
        };
        let (sources, anchored) = inspect_devices_readonly(&[], &opts)
            .expect("auto-scan must skip unopenable, unsupported, and zero-size entries");

        // Restore permissions before cleanup regardless of assertions below.
        let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));

        let good_canon = std::fs::canonicalize(&good).unwrap();
        let empty_canon = std::fs::canonicalize(&empty).unwrap();
        assert!(anchored.is_empty());
        assert!(
            sources.iter().any(|s| s.cand.path == good_canon),
            "valid candidate must be returned"
        );
        assert!(
            !sources.iter().any(|s| s.cand.path == empty_canon),
            "zero-size candidate must be skipped during auto-scan"
        );
        let is_root = unsafe { libc::geteuid() } == 0;
        if !is_root {
            assert_eq!(
                sources.len(),
                1,
                "only the readable non-empty candidate should survive auto-scan"
            );
        }
    }

    #[test]
    fn inspect_devices_readonly_explicit_devices_fails_without_allow_degraded() {
        use std::os::unix::fs::PermissionsExt;

        let root = TmpDir::new("explicit_strict");
        let good = root.join("good.img");
        let f = std::fs::File::create(&good).unwrap();
        f.set_len(1 << 20).unwrap();
        drop(f);

        let missing = root.join("does_not_exist.img");
        let unsupported = root.join("dir_not_a_blockdev");
        std::fs::create_dir_all(&unsupported).unwrap();

        let empty = root.join("empty.img");
        std::fs::File::create(&empty).unwrap();

        let unreadable = root.join("unreadable.img");
        let f = std::fs::File::create(&unreadable).unwrap();
        f.set_len(1 << 20).unwrap();
        drop(f);
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();

        let strict = AssembleOptions::default();
        assert!(
            inspect_devices_readonly(std::slice::from_ref(&missing), &strict).is_err(),
            "explicit nonexistent device must error when allow_degraded is false"
        );
        assert!(
            inspect_devices_readonly(std::slice::from_ref(&unsupported), &strict).is_err(),
            "explicit unsupported device type must error when allow_degraded is false"
        );
        assert!(
            inspect_devices_readonly(&[good.clone(), missing.clone()], &strict).is_err(),
            "explicit device list with a missing entry must error when allow_degraded is false"
        );

        let is_root = unsafe { libc::geteuid() } == 0;
        if !is_root {
            assert!(
                inspect_devices_readonly(std::slice::from_ref(&unreadable), &strict).is_err(),
                "explicit unreadable device must error when allow_degraded is false"
            );
        }

        // Contrast: allow_degraded skips unreadable/missing/unsupported/zero-size explicit entries.
        let degraded = AssembleOptions {
            allow_degraded: true,
            ..AssembleOptions::default()
        };
        let (sources, anchored) = inspect_devices_readonly(
            &[
                good.clone(),
                missing,
                unsupported,
                empty,
                unreadable.clone(),
            ],
            &degraded,
        )
        .expect("allow_degraded must skip bad explicit devices");

        let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));

        let good_canon = std::fs::canonicalize(&good).unwrap();
        assert!(anchored.is_empty());
        assert!(sources.iter().any(|s| s.cand.path == good_canon));
        if !is_root {
            assert_eq!(sources.len(), 1);
        }
    }
}
