//! `ferraidd create`: offline pool formatting — stamp every member disk
//! (data AND parity) with its identity anchor and the mirrored config
//! document, and format a write-intent log in each parity disk's tail
//! metadata region. The DATA AREA `[0, usable)` of a data disk is still
//! never written: ferraid owns only the tail reserve.
//!
//! The flow is deliberately synchronous (it runs before any ublk device or
//! coordinator exists): open every member with [`FileDev`] and drive the
//! async formatters with `smol::block_on`. Runtime IO later goes through
//! `UringDev` handles on the same devices — safe because create is exclusive
//! and completes (flushes) before the daemon ever starts.
//!
//! Formatting marks EVERY region dirty: a fresh array's parity is garbage,
//! and nothing else in the format records that. The first `start` runs
//! `recover()`, which performs the initial parity sync using the ordinary
//! dirty-region machinery (create itself stays fast).

use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::file_dev::FileDev;
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta::{
    ARRAY_META_FORMAT_V1, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_common::meta_region::{META_RESERVE_BYTES, MetaGeometry, probe_anchor};

use crate::member_format::{
    data_geometry, format_parity_intent, generate_guid, intent_params, parity_geometry,
    write_member_anchor,
};

/// One formatted member disk, for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatDiskReport {
    pub name: String,
    pub guid: Guid,
    pub path: PathBuf,
    pub role: MemberRole,
    /// Bytes exposed to the array (data area / parity cover capacity).
    pub usable_bytes: u64,
    /// Bytes reserved at the tail for ferraid metadata.
    pub meta_bytes: u64,
}

/// What [`format_pool`] built, for the CLI to print (this function prints
/// nothing itself).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatReport {
    pub array_guid: Guid,
    /// Per-disk identity, data members then parity members, in CLI order.
    pub disks: Vec<FormatDiskReport>,
    /// Parity coverage: the granule-aligned max USABLE data length each
    /// parity disk's usable prefix spans.
    pub parity_cover: u64,
    /// Regions marked dirty for the initial parity sync (all of them).
    pub regions_to_sync: u64,
}

/// Format a new pool: generate the array + per-disk GUIDs, write every
/// disk's anchor page (write-once), format each parity disk's ALL-DIRTY
/// intent log, and mirror the initial config document (seqno 1) to every
/// member's config slots.
pub fn format_pool(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
) -> Result<FormatReport> {
    anyhow::ensure!(!data.is_empty(), "at least one data disk is required");
    anyhow::ensure!(!parity.is_empty(), "at least one parity disk is required");

    // Reject duplicate devices across `--data` and `--parity` (resolved to
    // canonical paths so symlinks to the same backing device are caught too).
    let mut seen_devs: BTreeSet<PathBuf> = BTreeSet::new();
    for path in data.iter().chain(parity.iter()) {
        let canon = std::fs::canonicalize(path)
            .with_context(|| format!("resolve device path {}", path.display()))?;
        if !seen_devs.insert(canon.clone()) {
            bail!(
                "duplicate device {} (resolves to {}): each member must be a distinct device",
                path.display(),
                canon.display()
            );
        }
    }

    let layout = ArrayLayout::new(
        granule_size,
        region_size,
        data.len() as u32,
        parity.len() as u32,
    )
    .map_err(|e| anyhow::anyhow!("invalid geometry: {e}"))?;

    let array_guid = generate_guid()?;

    struct Prep {
        name: String,
        guid: Guid,
        path: PathBuf,
        role: MemberRole,
        dev: FileDev,
        geom: MetaGeometry,
    }

    // Data disks: opened read-write — ferraid now owns their tail
    // reserve (anchor + config slots). The data area [0, usable) is never
    // written here.
    let mut preps: Vec<Prep> = Vec::with_capacity(data.len() + parity.len());
    for (i, path) in data.iter().enumerate() {
        let dev = open_locked_file(path)
            .with_context(|| format!("open data disk d{i} ({})", path.display()))?;
        if let Some(anchor) = smol::block_on(probe_anchor(&dev))
            .map_err(|e| anyhow::anyhow!("probe data disk d{i} ({}): {e}", path.display()))?
        {
            bail!(
                "data disk d{i} ({}) already carries a ferraid member anchor \
                 (array {}, disk {}); refusing to overwrite it",
                path.display(),
                anchor.array_guid,
                anchor.disk_guid
            );
        }
        let geom = data_geometry(dev.len_bytes()).map_err(|e| {
            anyhow::anyhow!(
                "data disk d{i} ({}): {e} (needs > {} bytes for its tail metadata reserve)",
                path.display(),
                META_RESERVE_BYTES
            )
        })?;
        preps.push(Prep {
            name: format!("d{i}"),
            guid: generate_guid()?,
            path: path.clone(),
            role: MemberRole::Data,
            dev,
            geom,
        });
    }

    // Every parity disk's USABLE prefix (below its tail metadata region)
    // must cover the largest data disk's USABLE length, granule-aligned.
    let parity_cover = layout.required_parity_len(preps.iter().map(|p| p.geom.usable()));
    let iparams = intent_params(array_guid.uuid16(), region_size, parity_cover);
    let region_count = iparams.region_count();

    for (j, path) in parity.iter().enumerate() {
        let dev = open_locked_file(path)
            .with_context(|| format!("open parity disk p{j} ({})", path.display()))?;
        if let Some(anchor) = smol::block_on(probe_anchor(&dev))
            .map_err(|e| anyhow::anyhow!("probe parity disk p{j} ({}): {e}", path.display()))?
        {
            bail!(
                "parity disk p{j} ({}) already carries a ferraid member anchor \
                 (array {}, disk {}); refusing to overwrite it",
                path.display(),
                anchor.array_guid,
                anchor.disk_guid
            );
        }
        let geom = parity_geometry(dev.len_bytes(), region_size)
            .map_err(|e| anyhow::anyhow!("parity disk p{j} ({}): {e}", path.display()))?;
        if geom.usable() < parity_cover {
            bail!(
                "parity disk p{j} ({}) is too small: {} usable bytes (after its \
                 {}-byte tail metadata region) < required {parity_cover}",
                path.display(),
                geom.usable(),
                geom.meta_len()
            );
        }
        preps.push(Prep {
            name: format!("p{j}"),
            guid: generate_guid()?,
            path: path.clone(),
            role: MemberRole::Parity,
            dev,
            geom,
        });
    }

    // Format each parity disk's intent log ALL-DIRTY (initial sync) —
    // create + mark-all-dirty are welded together in `format_parity_intent`
    // (see the `member_format` module doc for the invariant).
    for p in preps.iter().filter(|p| p.role == MemberRole::Parity) {
        let window = p
            .geom
            .intent_window(p.dev.clone())
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", p.path.display()))?;
        smol::block_on(format_parity_intent(window, &iparams))
            .with_context(|| format!("format intent log on {}", p.name))?;
    }

    // The initial mirrored config document.
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_V1,
        metadata_mode: MetadataMode::TailAll,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size,
        region_size,
        members: preps
            .iter()
            .map(|p| {
                MemberMeta::legacy_tail(p.guid, p.name.clone(), p.role, MemberState::Ok, p.geom)
            })
            .collect(),
        replacements: vec![],
        lineage: vec![],
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("generated config invalid (bug): {e}"))?;

    // Anchors first (write-once identity), then the config mirror at
    // seqno 1 on every member. A torn create leaves the pool simply
    // unrecognized/unassemblable — re-run create.
    smol::block_on(async {
        for p in &preps {
            write_member_anchor(&p.dev, &p.geom, array_guid, p.guid, p.role)
                .await
                .map_err(|e| {
                    anyhow::anyhow!("write anchor on {} ({}): {e}", p.name, p.path.display())
                })?;
        }
        Ok::<(), anyhow::Error>(())
    })?;

    let report_disks: Vec<FormatDiskReport> = preps
        .iter()
        .map(|p| FormatDiskReport {
            name: p.name.clone(),
            guid: p.guid,
            path: p.path.clone(),
            role: p.role,
            usable_bytes: p.geom.usable(),
            meta_bytes: p.geom.meta_len(),
        })
        .collect();

    let mirror_disks: Vec<(FileDev, MetaGeometry)> =
        preps.into_iter().map(|p| (p.dev, p.geom)).collect();
    smol::block_on(ferraid_common::config_store::ConfigMirror::format(
        mirror_disks,
        meta,
    ))
    .map_err(|e| anyhow::anyhow!("write mirrored config: {e}"))?;

    Ok(FormatReport {
        array_guid,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
    })
}

fn open_locked_file(path: &std::path::Path) -> Result<FileDev> {
    FileDev::open_locked(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::WouldBlock {
            anyhow::anyhow!(
                "device {} is locked by another running ferraid process",
                path.display()
            )
        } else {
            anyhow::Error::from(e)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::member_format::{config_slot_bytes, open_parity_intent};
    use ferraid_common::config_store::ConfigMirror;
    use ferraid_common::meta_region::probe_anchor;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Minimal self-cleaning temp directory (ferraidd has no `tempfile` dep).
    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ferraid_create_{}_{}_{tag}",
                std::process::id(),
                id
            ));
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

    /// Create a zeroed (sparse) regular file of `len` bytes.
    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    /// Data disk length: the fixed tail reserve + 1 MiB of data area. Files
    /// are sparse (`set_len`), so the 512 MiB reserve costs no real bytes.
    const DATA_LEN: u64 = META_RESERVE_BYTES + (1 << 20);
    /// Parity disk length: the fixed tail reserve + 16 MiB, leaving plenty of
    /// usable cover for the 1 MiB data area.
    const PARITY_LEN: u64 = META_RESERVE_BYTES + (16 << 20);

    /// Two data disks + one parity disk under `dir`. Returns (data, parity)
    /// path lists.
    fn setup(dir: &TmpDir) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let d0 = dir.join("data0.img");
        let d1 = dir.join("data1.img");
        let p0 = dir.join("parity0.img");
        make_disk(&d0, DATA_LEN);
        make_disk(&d1, DATA_LEN);
        make_disk(&p0, PARITY_LEN);
        (vec![d0, d1], vec![p0])
    }

    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;

    #[test]
    fn format_then_reopen_via_anchor() {
        let dir = TmpDir::new("ok");
        let (data, parity) = setup(&dir);

        let report = format_pool("tank", &data, &parity, GRANULE, REGION).unwrap();
        assert_eq!(report.disks.len(), 3);
        assert_eq!(report.disks[0].name, "d0");
        assert_eq!(report.disks[1].name, "d1");
        assert_eq!(report.disks[2].name, "p0");
        // Data usable = len − tail reserve = 1 MiB.
        assert_eq!(report.disks[0].usable_bytes, 1 << 20);
        assert_eq!(report.disks[0].meta_bytes, META_RESERVE_BYTES);
        assert_eq!(report.parity_cover, 1 << 20);
        // parity_cover 1 MiB / 16 KiB region = 64 regions, all dirty.
        assert_eq!(report.regions_to_sync, 64);

        // Reopen every disk via its anchor: geometry comes from the anchor's
        // meta_len, and the mirrored config assembles at seqno 1.
        let mut mirror_disks = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let dev = FileDev::open(path, true).unwrap();
            let anchor = smol::block_on(probe_anchor(&dev))
                .unwrap()
                .expect("anchor present");
            assert_eq!(anchor.array_guid, report.array_guid);
            assert_eq!(anchor.disk_guid, report.disks[i].guid);
            assert_eq!(anchor.role, report.disks[i].role);
            assert_eq!(anchor.meta_len, report.disks[i].meta_bytes);
            let geom =
                MetaGeometry::from_meta_len(dev.len_bytes(), anchor.meta_len, config_slot_bytes())
                    .unwrap();
            assert_eq!(geom.usable(), report.disks[i].usable_bytes);
            mirror_disks.push((dev, geom));
        }
        let (mirror, rep) = smol::block_on(ConfigMirror::assemble(mirror_disks, None)).unwrap();
        assert_eq!(rep.adopted_seqno, 1);
        assert!(!rep.torn_adopted);
        let meta = mirror.current();
        assert_eq!(meta.array_name, "tank");
        assert_eq!(meta.array_guid, report.array_guid);
        assert_eq!(meta.members.len(), 3);
        assert!(meta.members.iter().all(|m| m.state == MemberState::Ok));

        // The parity intent log opens against the array uuid16 and reads
        // back all-dirty (initial-sync marker survives reopen).
        let dev = FileDev::open(&parity[0], true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let intent = smol::block_on(open_parity_intent(window, report.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid log");
        assert_eq!(intent.params().region_count(), 64);
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len(), 64);
    }

    #[test]
    fn missing_data_disk_fails() {
        let dir = TmpDir::new("missingdata");
        let (mut data, parity) = setup(&dir);
        data[0] = dir.join("does_not_exist.img");
        assert!(format_pool("t", &data, &parity, GRANULE, REGION).is_err());
    }

    #[test]
    fn data_disk_too_small_for_reserve_fails() {
        let dir = TmpDir::new("tinydata");
        let (mut data, parity) = setup(&dir);
        // Smaller than the tail reserve.
        make_disk(&data[0], 32 << 20);
        data.truncate(1);
        let err = format_pool("t", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("tail metadata reserve"),
            "got: {err:#}"
        );
    }

    #[test]
    fn undersized_parity_fails() {
        let dir = TmpDir::new("smallparity");
        let (data, parity) = setup(&dir);
        // Shrink the parity disk: tail reserve leaves < 1 MiB usable.
        make_disk(&parity[0], 5 << 20);
        let err = format_pool("t", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");
    }

    #[test]
    fn mismatched_uuid_on_reopen_fails() {
        let dir = TmpDir::new("uuidmismatch");
        let (data, parity) = setup(&dir);
        format_pool("t", &data, &parity, GRANULE, REGION).unwrap();
        let dev = FileDev::open(&parity[0], true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        // IntentLog is not Debug, so match instead of unwrap_err.
        let err = match smol::block_on(open_parity_intent(window, [0xffu8; 16], None)) {
            Ok(_) => panic!("expected a uuid-mismatch error"),
            Err(e) => e,
        };
        assert!(
            format!("{err:#}").contains("belongs to array"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_existing_anchor() {
        let dir = TmpDir::new("existinganchor");
        let (data, parity) = setup(&dir);
        format_pool("first", &data, &parity, GRANULE, REGION).unwrap();

        // Re-running create on the same disks must refuse instead of clobbering.
        let err = format_pool("second", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );

        // Even a single anchored disk mixed with fresh disks must be rejected.
        let fresh_d0 = dir.join("fresh_d0.img");
        let fresh_p0 = dir.join("fresh_p0.img");
        make_disk(&fresh_d0, DATA_LEN);
        make_disk(&fresh_p0, PARITY_LEN);
        let err = format_pool(
            "mixed",
            &[fresh_d0.clone(), data[1].clone()],
            std::slice::from_ref(&fresh_p0),
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );
        // Same check when the parity disk already carries an anchor.
        let err = format_pool(
            "mixed-p",
            &[fresh_d0],
            &[parity[0].clone()],
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_duplicate_devices() {
        let dir = TmpDir::new("dupdev");
        let (data, parity) = setup(&dir);
        // Duplicate within --data (via symlink resolving to the same file).
        let link = dir.join("data0_link.img");
        std::os::unix::fs::symlink(&data[0], &link).unwrap();
        let err =
            format_pool("dup-d", &[data[0].clone(), link], &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
        // Same device passed as both --data and --parity.
        let err = format_pool(
            "dup-dp",
            &[data[0].clone()],
            &[data[0].clone()],
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_flock_locked_device() {
        let dir = TmpDir::new("flocked");
        let (data, parity) = setup(&dir);
        let _held = FileDev::open_locked(&data[0]).unwrap();
        let err = format_pool("locked", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("locked by another running ferraid process"),
            "got: {err:#}"
        );
    }
}
