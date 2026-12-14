//! Member-disk formatting primitives: the ONE place the crash-safety-critical
//! formatting sequence exists, shared by every path that stamps or reopens a
//! member disk — offline `create` ([`crate::storage::pool_create`]), offline
//! `add`/`remove` ([`crate::storage::pool_admin`]), daemon boot
//! ([`crate::datapath::coordinator::boot`]), and live replace
//! ([`crate::datapath::coordinator::replace`]). Offline callers run these async fns to
//! completion with `smol::block_on` over [`FileDev`](ferraid_core::file_dev::FileDev);
//! the daemon drives them on its ring over `UringDev` — the primitives are
//! generic over [`BlockDev`] and byte-identical either way.
//!
//! # The ordering invariant (stated once, here)
//!
//! **A parity disk's intent log must read ALL-DIRTY, durably, BEFORE any
//! config commit that could make its parity content stale is durable.**
//! Two pairings fall out of it, and each has exactly one home in this module:
//!
//! - **Create implies mark-all-dirty.** A freshly created intent log reads
//!   all-CLEAN, but the parity bytes it describes are garbage (fresh format)
//!   or stale (geometry change, dead spare). [`format_parity_intent`] is the
//!   only place `IntentLog::create` is called: the create and the durable
//!   `mark_dirty(0..region_count)` are welded together so no caller can
//!   format a log and forget the marks.
//! - **All-dirty durable BEFORE the config commit.** Any operation that
//!   invalidates existing parity (a change of N — the data-disk count —
//!   changes the RS coefficients, making EVERY parity byte stale) marks every
//!   writable parity log all-dirty first, and only then commits the config.
//!   A crash between the two leaves the OLD config with all-dirty parity: the
//!   next start runs a full (wasted but correct) resync and the operator
//!   re-runs the verb. The REVERSE order would let a new-N config trust
//!   old-N parity — silent corruption. `IntentLog::create` and `mark_dirty`
//!   are each durable (they flush before returning), so
//!   "[`format_parity_intent`] returned `Ok`" is exactly the durability the
//!   invariant needs. Callers: `pool_admin::mark_all_parity_dirty` (add /
//!   remove), `ReplaceJob::prep_and_swap` (spare prepped before its
//!   `ReplacementMeta` commit), boot's open-or-recreate arm (recreate happens
//!   before any further commit can trust that disk).
//!
//! The same reasoning makes the boot-time geometry check mandatory: an
//! on-disk log whose region size/count disagrees with the config (an offline
//! `add`/`remove` torn before its config commit) describes the wrong region
//! grid and is as unusable as a missing log. [`open_parity_intent`] performs
//! that staleness check itself (pass `expected`) so no open path can forget
//! it.
//!
//! # Anchors
//!
//! [`write_member_anchor`] writes the write-once identity anchor, always with
//! the geometry's own `meta_len` — the anchor is the open-time authority for
//! the tail layout ([`MetaGeometry::from_meta_len`]), so recording any other
//! value would mis-place every window on reopen. Anchor-vs-intent ordering is
//! the CALLER's sequence: `create` writes intent logs then anchors (a torn
//! create leaves the pool unrecognized — re-run), `add` writes the new data
//! disks' anchors before the parity marks (data disks have no intent window;
//! a torn add leaves disks discovery warns about — re-run), and replace preps
//! the spare's log then its anchor before the recording commit. All three are
//! safe because nothing trusts a disk until the config commit that follows.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::meta::{Guid, MemberRole};
use ferraid_core::meta_region::{
    ANCHOR_FLAG_DEDICATED_PARTITION, Anchor, AnchorError, META_RESERVE_BYTES, MetaGeometry,
    MetaParams, MetaRegionError,
};

/// Config-slot size of the v1 on-disk format. Anchors record only
/// `meta_len`; the slot size is part of the format itself, so open-time
/// geometry reconstruction ([`MetaGeometry::from_meta_len`]) uses this
/// constant everywhere in the daemon.
pub fn config_slot_bytes() -> u64 {
    MetaParams::default().config_slot_bytes
}

/// Tail geometry of a DATA member at the v1 production constants: the fixed
/// [`META_RESERVE_BYTES`] reserve holding the anchor page and the two config
/// slots (no intent window).
pub fn data_geometry(dev_len: u64) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::data(dev_len, META_RESERVE_BYTES, config_slot_bytes())
}

/// Tail geometry of a PARITY member at the v1 production constants: the same
/// fixed reserve, verified to hold an intent window covering the whole disk
/// at `region_size`.
pub fn parity_geometry(dev_len: u64, region_size: u64) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::parity(dev_len, region_size, MetaParams::default())
}

/// Dedicated Partition 2 metadata geometry for a `ParityMeta` parity member
/// at the default config-slot size (`256 KiB`).
pub fn parity_meta_geometry(
    part_len: u64,
    parity_usable_len: u64,
    region_size: u64,
) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::dedicated_partition(
        part_len,
        parity_usable_len,
        region_size,
        MetaParams::default(),
    )
}

/// Reconstruct the [`MetaGeometry`] of a probed device from its [`Anchor`],
/// handling both legacy v1 `TailAll` anchors and v2 dedicated Partition 2
/// (`ParityMeta`) anchors with explicit `config_slot_bytes`.
pub fn geometry_from_anchor(
    dev_len: u64,
    anchor: &Anchor,
) -> Result<MetaGeometry, MetaRegionError> {
    let slot_bytes = anchor.effective_config_slot_bytes();
    if anchor.is_dedicated_partition() {
        MetaGeometry::from_dedicated_partition(dev_len, anchor.meta_len, slot_bytes)
    } else {
        MetaGeometry::from_meta_len(dev_len, anchor.meta_len, slot_bytes)
    }
}

/// The array-wide intent geometry: one dirty-region bit per region of parity
/// coverage. Shared by every format and open path so they can never
/// disagree. The uuid is the array GUID's 16-byte prefix
/// ([`Guid::uuid16`]).
pub fn intent_params(uuid: [u8; 16], region_size: u64, parity_cover: u64) -> IntentParams {
    IntentParams::new(uuid, region_size, parity_cover.div_ceil(region_size).max(1))
}

/// Like [`intent_params`], additionally binding `parity_epoch` into the v2
/// intent header (`MemberMeta.parity_epoch`) for stale-parity fencing (Doc 1
/// §4.1 Layer 2).
pub fn intent_params_with_epoch(
    uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
    parity_epoch: u64,
) -> IntentParams {
    intent_params(uuid, region_size, parity_cover).with_epoch(parity_epoch)
}

/// Create a fresh intent log in `window` and durably mark EVERY region
/// dirty. This is the only place the create-then-mark-all-dirty pairing
/// exists (see the module doc): a freshly created log reads all-clean, but
/// the parity it describes is garbage/stale, so the two must never be
/// separated. Both steps flush before returning; `Ok` means the all-dirty
/// state is durable.
pub async fn format_parity_intent<D: BlockDev>(
    window: D,
    iparams: &IntentParams,
) -> Result<IntentLog<D>, IntentError> {
    let log = IntentLog::create(window, iparams.clone()).await?;
    log.mark_dirty(0..iparams.region_count()).await?;
    Ok(log)
}

/// Durably write `dev`'s write-once identity anchor, recording the
/// geometry's own `meta_len` (the open-time layout authority — see the
/// module doc). Legacy v1 (`MetadataMode::TailAll`).
pub async fn write_member_anchor<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    array_guid: Guid,
    disk_guid: Guid,
    role: MemberRole,
) -> Result<(), AnchorError> {
    geom.write_anchor(
        dev,
        &Anchor::v1(array_guid, disk_guid, geom.meta_len(), role),
    )
    .await
}

/// Durably write `dev`'s v2 write-once identity anchor for a dedicated
/// `MetadataMode::ParityMeta` Partition 2 container (`aligned_end == meta_len`,
/// [`ANCHOR_FLAG_DEDICATED_PARTITION`], explicit `config_slot_bytes`).
pub async fn write_member_anchor_v2<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    array_guid: Guid,
    disk_guid: Guid,
    role: MemberRole,
) -> Result<(), AnchorError> {
    if geom.aligned_end() != geom.meta_len() {
        return Err(AnchorError::Corrupt);
    }
    geom.write_anchor(
        dev,
        &Anchor::v2(
            array_guid,
            disk_guid,
            geom.meta_len(),
            role,
            ANCHOR_FLAG_DEDICATED_PARTITION,
            geom.config_slot_bytes(),
        ),
    )
    .await
}

/// Conventional file path for an `OffArray` parity member's off-array
/// binary SVP intent log (`<meta_dir>/intent_p{parity_idx}.img`, Doc 1 §2.3).
pub fn offarray_intent_path(meta_dir: &Path, parity_idx: usize) -> PathBuf {
    meta_dir.join(format!("intent_p{parity_idx}.img"))
}

/// Ensure an `OffArray` intent-log file exists with mode `0600` and is at
/// least `min_len` bytes long (without truncating an already-large-enough
/// existing file).
pub fn ensure_offarray_intent_file(path: &Path, min_len: u64) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create off-array meta dir {}", parent.display()))?;
    }
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("open/create off-array intent file {}", path.display()))?;
    let cur_len = f
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if cur_len < min_len {
        f.set_len(min_len)
            .with_context(|| format!("size off-array intent file {}", path.display()))?;
        f.sync_data()
            .with_context(|| format!("sync off-array intent file {}", path.display()))?;
    }
    Ok(())
}

/// Open one parity disk's intent log, validating the stored array UUID (the
/// array GUID's 16-byte prefix). `Ok(None)` means the tail window holds no
/// USABLE log — never formatted, damaged beyond both header slots, or (when
/// `expected` is given) failing [`IntentParams::matches_expected`] (geometry
/// or `parity_epoch` mismatch). The caller recreates it all-dirty
/// ([`format_parity_intent`]) and recovers this disk in full.
pub async fn open_parity_intent<D: BlockDev>(
    window: D,
    uuid: [u8; 16],
    expected: Option<&IntentParams>,
) -> Result<Option<IntentLog<D>>> {
    match IntentLog::open(window).await {
        Ok(intent) => {
            if intent.params().array_uuid() != &uuid {
                bail!(
                    "intent log belongs to array {}, this array is {}",
                    hex16(*intent.params().array_uuid()),
                    hex16(uuid)
                );
            }
            if let Some(exp) = expected {
                let p = intent.params();
                if p.parity_epoch() != exp.parity_epoch() {
                    log::warn!(
                        "intent log parity_epoch ({}) disagrees with config parity_epoch ({}); \
                         fencing stale parity log",
                        p.parity_epoch(),
                        exp.parity_epoch()
                    );
                }
                if !p.matches_expected(exp) {
                    if p.region_size() != exp.region_size()
                        || p.region_count() != exp.region_count()
                    {
                        log::warn!(
                            "intent log geometry ({} regions of {}) disagrees with the \
                             config ({} regions of {}); treating it as no valid log",
                            p.region_count(),
                            p.region_size(),
                            exp.region_count(),
                            exp.region_size()
                        );
                    }
                    return Ok(None);
                }
            }
            Ok(Some(intent))
        }
        Err(IntentError::NoValidHeader) => Ok(None),
        Err(e) => Err(anyhow::anyhow!("open intent log: {e}")),
    }
}

/// Boot's arm: open the intent log in `geom`'s window of parity disk `dev`
/// (named `name` for logs), or — when it is missing / damaged /
/// geometry-stale — recreate it ALL-DIRTY so the next `recover()` rebuilds
/// that disk's parity in full.
pub async fn open_or_recreate_parity_intent<D: BlockDev + Clone>(
    dev: D,
    geom: &MetaGeometry,
    iparams: &IntentParams,
    name: &str,
) -> Result<IntentLog<WindowedDev<D>>> {
    let window = geom
        .intent_window(dev.clone())
        .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))?;
    match open_parity_intent(window, *iparams.array_uuid(), Some(iparams)).await? {
        Some(log) => Ok(log),
        None => {
            log::warn!(
                "parity disk {name}: no valid intent log; recreating all-dirty \
                 (full parity recovery for this disk)"
            );
            let window = geom
                .intent_window(dev)
                .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))?;
            format_parity_intent(window, iparams)
                .await
                .with_context(|| format!("recreate intent log {name}"))
        }
    }
}

/// Format 16 raw bytes as 32 lowercase hex characters (log/error output).
pub fn hex16(bytes: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        s.push(char::from_digit((b >> 4) as u32, 16).expect("nibble"));
        s.push(char::from_digit((b & 0x0f) as u32, 16).expect("nibble"));
    }
    s
}

/// Generate a fresh 256-bit GUID from `/dev/urandom` (identity generation
/// lives in the daemon only; ferraid-common stays sim-pure).
pub fn generate_guid() -> Result<Guid> {
    let mut bytes = [0u8; 32];
    read_urandom(&mut bytes)?;
    Ok(Guid(bytes))
}

/// Read `buf.len()` random bytes from `/dev/urandom` (no external crate).
fn read_urandom(buf: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").context("open /dev/urandom")?;
    f.read_exact(buf).context("read /dev/urandom")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta_region::probe_anchor;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Minimal self-cleaning temp file (ferraidd has no `tempfile` dep):
    /// a zeroed sparse regular file of `len` bytes.
    struct TmpDisk {
        path: PathBuf,
    }

    impl TmpDisk {
        fn new(tag: &str, len: u64) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ferraid_mfmt_{}_{}_{tag}.img",
                std::process::id(),
                id
            ));
            let f = std::fs::File::create(&path).unwrap();
            f.set_len(len).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDisk {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Parity disk length: the fixed tail reserve + 16 MiB usable (sparse).
    const PARITY_LEN: u64 = META_RESERVE_BYTES + (16 << 20);
    const REGION: u64 = 16384;

    #[test]
    fn format_marks_all_dirty_and_reopens() {
        let disk = TmpDisk::new("roundtrip", PARITY_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);

        let log = smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();
        assert_eq!(log.dirty_regions().len(), 64);
        drop(log);

        // Reopen with the matching expected geometry: the all-dirty state is
        // durable (create + mark each flushed).
        let window = geom.intent_window(dev).unwrap();
        let reopened = smol::block_on(open_parity_intent(window, uuid, Some(&iparams)))
            .unwrap()
            .expect("valid log");
        assert_eq!(reopened.dirty_regions().len(), 64);
    }

    #[test]
    fn stale_geometry_reads_as_no_valid_log() {
        let disk = TmpDisk::new("stale", PARITY_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);
        smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();

        // A config expecting a different region grid (as after a torn offline
        // add/remove) must see "no valid log", never the stale grid.
        let expected = intent_params(uuid, REGION / 2, 64 * REGION);
        let window = geom.intent_window(dev.clone()).unwrap();
        let got = smol::block_on(open_parity_intent(window, uuid, Some(&expected))).unwrap();
        assert!(got.is_none(), "stale geometry must filter to None");

        // And open_or_recreate turns that straight into a fresh all-dirty log
        // on the NEW grid.
        let log =
            smol::block_on(open_or_recreate_parity_intent(dev, &geom, &expected, "p0")).unwrap();
        assert_eq!(log.params().region_count(), expected.region_count());
        assert_eq!(log.dirty_regions().len(), expected.region_count() as usize);
    }

    #[test]
    fn unformatted_window_opens_as_none() {
        let disk = TmpDisk::new("blank", PARITY_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let got = smol::block_on(open_parity_intent(window, [0u8; 16], None)).unwrap();
        assert!(got.is_none(), "blank window must read as no-valid-log");

        // And a blank disk probes as "not a member".
        let dev = FileDev::open(&disk.path, false).unwrap();
        assert!(smol::block_on(probe_anchor(&dev)).unwrap().is_none());
    }

    #[test]
    fn anchor_roundtrips_via_probe() {
        let disk = TmpDisk::new("anchor", PARITY_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let array_guid = generate_guid().unwrap();
        let disk_guid = generate_guid().unwrap();
        smol::block_on(write_member_anchor(
            &dev,
            &geom,
            array_guid,
            disk_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        let anchor = smol::block_on(probe_anchor(&dev))
            .unwrap()
            .expect("anchor present");
        assert_eq!(anchor.array_guid, array_guid);
        assert_eq!(anchor.disk_guid, disk_guid);
        assert_eq!(anchor.role, MemberRole::Parity);
        assert_eq!(anchor.meta_len, geom.meta_len());
    }

    #[test]
    fn stale_parity_epoch_reads_as_no_valid_log_and_recreates_all_dirty() {
        let disk = TmpDisk::new("stale_epoch", PARITY_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let uuid = [9u8; 16];
        let epoch0 = intent_params_with_epoch(uuid, REGION, 64 * REGION, 0);

        // Format at epoch 0 and mark everything clean (simulating a clean
        // shutdown before the parity disk was removed and degraded writes
        // bumped parity_epoch in config).
        let log = smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &epoch0,
        ))
        .unwrap();
        let all_regions: Vec<u64> = (0..epoch0.region_count()).collect();
        smol::block_on(log.clear_dirty(&all_regions)).unwrap();
        smol::block_on(log.set_clean_shutdown()).unwrap();
        assert_eq!(log.dirty_regions().len(), 0);
        drop(log);

        // Reopening at the same epoch succeeds with 0 dirty regions.
        let reopened = smol::block_on(open_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            uuid,
            Some(&epoch0),
        ))
        .unwrap()
        .expect("matching epoch must open");
        assert_eq!(reopened.params().parity_epoch(), 0);
        assert_eq!(reopened.dirty_regions().len(), 0);
        drop(reopened);

        // Reopening with a bumped config parity_epoch MUST fence the stale log
        // (returning Ok(None)) so open_or_recreate recreates it ALL-DIRTY at
        // the new epoch.
        let epoch1 = intent_params_with_epoch(uuid, REGION, 64 * REGION, 1);
        let fenced = smol::block_on(open_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            uuid,
            Some(&epoch1),
        ))
        .unwrap();
        assert!(
            fenced.is_none(),
            "mismatched parity_epoch must filter to None"
        );

        let recreated = smol::block_on(open_or_recreate_parity_intent(
            dev.clone(),
            &geom,
            &epoch1,
            "p0",
        ))
        .unwrap();
        assert_eq!(recreated.params().parity_epoch(), 1);
        assert_eq!(
            recreated.dirty_regions().len(),
            epoch1.region_count() as usize,
            "recreated intent log must be ALL-DIRTY"
        );
        drop(recreated);

        // Subsequent reopen at epoch 1 reads the recreated all-dirty log cleanly.
        let reopened1 = smol::block_on(open_parity_intent(
            geom.intent_window(dev).unwrap(),
            uuid,
            Some(&epoch1),
        ))
        .unwrap()
        .expect("recreated log at epoch 1 must reopen");
        assert_eq!(reopened1.params().parity_epoch(), 1);
        assert_eq!(
            reopened1.dirty_regions().len(),
            epoch1.region_count() as usize
        );
    }

    #[test]
    fn anchor_v2_dedicated_roundtrips_via_probe() {
        use ferraid_core::meta_region::{META_FORMAT_VERSION_V2, PARITY_META_TAIL_BYTES};

        let disk = TmpDisk::new("anchor_v2", PARITY_META_TAIL_BYTES);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        assert_eq!(geom.usable(), 0);
        assert_eq!(geom.aligned_end(), geom.meta_len());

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

        let anchor = smol::block_on(probe_anchor(&dev))
            .unwrap()
            .expect("v2 anchor present");
        assert_eq!(anchor.format_version, META_FORMAT_VERSION_V2);
        assert!(anchor.is_dedicated_partition());
        assert_eq!(anchor.array_guid, array_guid);
        assert_eq!(anchor.disk_guid, disk_guid);
        assert_eq!(anchor.role, MemberRole::Parity);
        assert_eq!(anchor.meta_len, geom.meta_len());
        assert_eq!(anchor.config_slot_bytes, geom.config_slot_bytes());
        assert_eq!(
            geometry_from_anchor(dev.len_bytes(), &anchor).unwrap(),
            geom
        );

        // Non-dedicated TailAll geometry must be rejected by write_member_anchor_v2.
        let tail_disk = TmpDisk::new("anchor_v2_reject", PARITY_LEN);
        let tail_dev = FileDev::open(&tail_disk.path, true).unwrap();
        let tail_geom = parity_geometry(tail_dev.len_bytes(), REGION).unwrap();
        let err = smol::block_on(write_member_anchor_v2(
            &tail_dev,
            &tail_geom,
            array_guid,
            disk_guid,
            MemberRole::Parity,
        ))
        .unwrap_err();
        assert_eq!(err, AnchorError::Corrupt);
    }

    #[test]
    fn generated_guids_are_distinct() {
        let a = generate_guid().unwrap();
        let b = generate_guid().unwrap();
        assert_ne!(a, b, "two draws should differ");
        assert_eq!(a.to_hex().len(), 64);
    }
}
