//! Member-disk formatting primitives: the ONE place the crash-safety-critical
//! formatting sequence exists, shared by every path that stamps or reopens a
//! member disk — offline `create` ([`crate::storage::pool_create`]), offline
//! `add`/`remove` ([`crate::storage::pool_admin`]), daemon boot
//! ([`crate::datapath::coordinator::boot`]), and live replace
//! ([`crate::datapath::coordinator::replace`]).
//!
//! # The ordering invariant
//!
//! **A parity disk's intent log must read ALL-DIRTY, durably, BEFORE any
//! config commit that could make its parity content stale is durable.**
//! Two pairings fall out of it, and each has exactly one home in this module:
//!
//! - **Create implies mark-all-dirty.** [`format_parity_intent`] welds
//!   `IntentLog::create` and durable `mark_dirty(0..region_count)` together so
//!   no caller can format a log and forget the marks.
//! - **Stale-log check on open.** [`open_parity_intent`] validates array UUID,
//!   region geometry, and `parity_epoch` against `expected` so no open path can
//!   silently trust a stale intent bitmap.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::meta::{Guid, MemberRole};
use ferraid_core::meta_region::{Anchor, AnchorError, MetaGeometry, MetaParams, MetaRegionError};

/// Production config-slot size (`256 KiB`) for dedicated Partition 2 containers.
pub fn config_slot_bytes() -> u64 {
    MetaParams::default().config_slot_bytes
}

/// Dedicated Partition 2 metadata geometry for a `MetadataMode::Gpt` DATA
/// member at the default config-slot size (`256 KiB`).
pub fn data_meta_geometry(part_len: u64) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::dedicated_data_partition(part_len, MetaParams::default())
}

/// Dedicated Partition 2 metadata geometry for a `MetadataMode::Gpt` PARITY
/// member at the default config-slot size (`256 KiB`).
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

/// Reconstruct the dedicated Partition 2 [`MetaGeometry`] of a probed device
/// from its [`Anchor`].
pub fn geometry_from_anchor(
    part_len: u64,
    anchor: &Anchor,
) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::from_dedicated_partition(
        part_len,
        anchor.meta_len,
        anchor.effective_config_slot_bytes(),
    )
}

/// The array-wide intent geometry: one dirty-region bit per region of parity
/// coverage. The uuid is the array GUID's 16-byte prefix ([`Guid::uuid16`]).
pub fn intent_params(uuid: [u8; 16], region_size: u64, parity_cover: u64) -> IntentParams {
    IntentParams::new(uuid, region_size, parity_cover.div_ceil(region_size).max(1))
}

/// Like [`intent_params`], additionally binding `parity_epoch` into the intent
/// header (`MemberMeta.parity_epoch`) for stale-parity fencing.
pub fn intent_params_with_epoch(
    uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
    parity_epoch: u64,
) -> IntentParams {
    intent_params(uuid, region_size, parity_cover).with_epoch(parity_epoch)
}

/// Create a fresh intent log in `window` and durably mark EVERY region dirty.
/// Both steps flush before returning; `Ok` means the all-dirty state is durable.
pub async fn format_parity_intent<D: BlockDev>(
    window: D,
    iparams: &IntentParams,
) -> Result<IntentLog<D>, IntentError> {
    let log = IntentLog::create(window, iparams.clone()).await?;
    log.mark_dirty(0..iparams.region_count()).await?;
    Ok(log)
}

/// Durably write `dev`'s write-once identity anchor for a dedicated
/// `MetadataMode::Gpt` Partition 2 container (`aligned_end == meta_len`,
/// explicit `config_slot_bytes`) for either a data or parity member.
pub async fn write_member_anchor_v2<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    array_guid: Guid,
    disk_guid: Guid,
    role: MemberRole,
) -> Result<(), AnchorError> {
    geom.write_anchor_v2(dev, array_guid, disk_guid, role).await
}

/// Conventional file path for an external parity intent log
/// (`<meta_dir>/intent_p{parity_idx}.img`).
pub fn external_intent_path(meta_dir: &Path, parity_idx: usize) -> PathBuf {
    meta_dir.join(format!("intent_p{parity_idx}.img"))
}

/// Ensure an external intent-log file exists with mode `0600` and is at least
/// `min_len` bytes long (without truncating an already-large-enough existing
/// file).
pub fn ensure_external_intent_file(path: &Path, min_len: u64) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create intent dir {}", parent.display()))?;
    }
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("open/create external intent file {}", path.display()))?;
    let cur_len = f
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if cur_len < min_len {
        f.set_len(min_len)
            .with_context(|| format!("size external intent file {}", path.display()))?;
        f.sync_data()
            .with_context(|| format!("sync external intent file {}", path.display()))?;
    }
    Ok(())
}

/// Open one parity disk's intent log, validating the stored array UUID.
/// `Ok(None)` means the window holds no usable log — blank, damaged beyond
/// both header slots, or failing [`IntentParams::matches_expected`] (geometry
/// or `parity_epoch` mismatch).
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

/// Open the intent log in `geom`'s window of Partition 2 `dev`, or — when it is
/// missing, damaged, or geometry/epoch-stale — recreate it ALL-DIRTY.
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
/// lives in the daemon/engine only; ferraid-core stays sim-pure).
pub fn generate_guid() -> Result<Guid> {
    let mut bytes = [0u8; 32];
    read_urandom(&mut bytes)?;
    Ok(Guid(bytes))
}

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
    use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, META_FORMAT_VERSION, probe_anchor};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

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

    const PART2_LEN: u64 = MEMBER_META_TAIL_BYTES;
    const REGION: u64 = 16384;

    #[test]
    fn format_marks_all_dirty_and_reopens() {
        let disk = TmpDisk::new("roundtrip", PART2_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);

        let log = smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();
        assert_eq!(log.dirty_regions().len(), 64);
        drop(log);

        let window = geom.intent_window(dev).unwrap();
        let reopened = smol::block_on(open_parity_intent(window, uuid, Some(&iparams)))
            .unwrap()
            .expect("valid log");
        assert_eq!(reopened.dirty_regions().len(), 64);
    }

    #[test]
    fn stale_geometry_reads_as_no_valid_log() {
        let disk = TmpDisk::new("stale", PART2_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);
        smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();

        let expected = intent_params(uuid, REGION / 2, 64 * REGION);
        let window = geom.intent_window(dev.clone()).unwrap();
        let got = smol::block_on(open_parity_intent(window, uuid, Some(&expected))).unwrap();
        assert!(got.is_none(), "stale geometry must filter to None");

        let log =
            smol::block_on(open_or_recreate_parity_intent(dev, &geom, &expected, "p0")).unwrap();
        assert_eq!(log.params().region_count(), expected.region_count());
        assert_eq!(log.dirty_regions().len(), expected.region_count() as usize);
    }

    #[test]
    fn unformatted_window_opens_as_none() {
        let disk = TmpDisk::new("blank", PART2_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let got = smol::block_on(open_parity_intent(window, [0u8; 16], None)).unwrap();
        assert!(got.is_none(), "blank window must read as no-valid-log");

        let dev = FileDev::open(&disk.path, false).unwrap();
        assert!(smol::block_on(probe_anchor(&dev)).unwrap().is_none());
    }

    #[test]
    fn stale_parity_epoch_reads_as_no_valid_log_and_recreates_all_dirty() {
        let disk = TmpDisk::new("stale_epoch", PART2_LEN);
        let dev = FileDev::open(&disk.path, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [9u8; 16];
        let epoch0 = intent_params_with_epoch(uuid, REGION, 64 * REGION, 0);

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
    fn anchor_v2_dedicated_data_and_parity_roundtrip_via_probe() {
        for role in [MemberRole::Data, MemberRole::Parity] {
            let disk = TmpDisk::new(&format!("anchor_{role:?}"), PART2_LEN);
            let dev = FileDev::open(&disk.path, true).unwrap();
            let geom = match role {
                MemberRole::Data => data_meta_geometry(dev.len_bytes()).unwrap(),
                MemberRole::Parity => {
                    parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap()
                }
            };
            assert_eq!(geom.usable(), 0);
            assert_eq!(geom.aligned_end(), geom.meta_len());

            let array_guid = generate_guid().unwrap();
            let disk_guid = generate_guid().unwrap();
            smol::block_on(write_member_anchor_v2(
                &dev, &geom, array_guid, disk_guid, role,
            ))
            .unwrap();

            let anchor = smol::block_on(probe_anchor(&dev))
                .unwrap()
                .expect("v2 anchor present");
            assert_eq!(anchor.format_version, META_FORMAT_VERSION);
            assert!(anchor.is_dedicated_partition());
            assert_eq!(anchor.array_guid, array_guid);
            assert_eq!(anchor.disk_guid, disk_guid);
            assert_eq!(anchor.role, role);
            assert_eq!(anchor.meta_len, geom.meta_len());
            assert_eq!(anchor.config_slot_bytes, geom.config_slot_bytes());
            assert_eq!(
                geometry_from_anchor(dev.len_bytes(), &anchor).unwrap(),
                geom
            );
        }
    }

    #[test]
    fn generated_guids_are_distinct() {
        let a = generate_guid().unwrap();
        let b = generate_guid().unwrap();
        assert_ne!(a, b, "two draws should differ");
        assert_eq!(a.to_hex().len(), 64);
    }
}
