//! `ferraidd create`: offline array initialization — validate the config and
//! member devices, format the blocksum store and intent log on the SSD
//! paths. Writes nothing to data disks.
//!
//! The flow is deliberately synchronous (it runs before any ublk device or
//! coordinator exists): open every member with [`FileDev`], size the metadata,
//! and drive the async store/log formatters with `smol::block_on`.

use std::os::unix::fs::FileTypeExt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::blocksum::{BlocksumParams, BlocksumStore, DiskRef};
use ferraid_common::config::{ArrayConfig, format_uuid};
use ferraid_common::file_dev::FileDev;
use ferraid_common::intent::{IntentLog, IntentParams};

/// What [`create_array`] built, for the CLI to print (this function prints
/// nothing itself).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateReport {
    /// `(name, size_bytes)` for each data disk, in config order.
    pub data_disks: Vec<(String, u64)>,
    /// Parity coverage: the granule-aligned max data length that each parity
    /// disk (and the parity blocksum tables) span.
    pub parity_cover: u64,
    /// Bytes the blocksum store occupies on the SSD.
    pub blocksum_bytes: u64,
    /// Bytes the intent log occupies on the SSD.
    pub intent_bytes: u64,
}

/// Create (format) an array from the config at `config_path`.
///
/// Opens data disks read-only (they must already exist and are never written),
/// parity disks read-write (each must be at least `parity_cover` bytes), then
/// formats a fresh blocksum store and intent log on the SSD metadata paths.
pub fn create_array(config_path: &Path) -> Result<CreateReport> {
    let cfg = ArrayConfig::load(config_path)
        .with_context(|| format!("load config {}", config_path.display()))?;
    cfg.validate()
        .map_err(|e| anyhow::anyhow!("invalid config: {e}"))?;
    let layout = cfg.to_layout()?;
    let uuid = cfg.uuid_bytes();

    // Data disks: must exist, opened read-only; we only record their sizes.
    let mut data_report: Vec<(String, u64)> = Vec::with_capacity(cfg.data_disks.len());
    let mut data_lens: Vec<u64> = Vec::with_capacity(cfg.data_disks.len());
    for spec in &cfg.data_disks {
        let dev = FileDev::open(&spec.path, false)
            .with_context(|| format!("open data disk {} ({})", spec.name, spec.path.display()))?;
        let len = dev.len_bytes();
        data_report.push((spec.name.clone(), len));
        data_lens.push(len);
    }

    // Every parity disk (and the parity blocksum tables) must cover the largest
    // data disk, rounded up to a granule.
    let parity_cover = layout.required_parity_len(data_lens.iter().copied());
    for spec in &cfg.parity_disks {
        let dev = FileDev::open(&spec.path, true)
            .with_context(|| format!("open parity disk {} ({})", spec.name, spec.path.display()))?;
        let len = dev.len_bytes();
        if len < parity_cover {
            bail!(
                "parity disk {} ({}) is too small: {len} bytes < required {parity_cover}",
                spec.name,
                spec.path.display()
            );
        }
    }

    // Blocksum geometry: one table per data disk (its own granule count) plus
    // one per parity disk (all sized to the parity cover). A fresh random seed
    // salts every granule hash.
    let seed = random_u64().context("read array seed from /dev/urandom")?;
    let mut disks: Vec<(DiskRef, u64)> = Vec::new();
    for (i, &len) in data_lens.iter().enumerate() {
        disks.push((DiskRef::Data(i as u32), layout.granule_count(len)));
    }
    let parity_granules = layout.granule_count(parity_cover);
    for i in 0..cfg.parity_disks.len() {
        disks.push((DiskRef::Parity(i as u32), parity_granules));
    }
    let params = BlocksumParams::new(uuid, seed, layout.granule_size(), disks);
    let blocksum_bytes = params.device_len_required();

    // Intent geometry: one dirty-region bit per region of parity coverage.
    let region_size = layout.region_size();
    let region_count = parity_cover.div_ceil(region_size).max(1);
    let iparams = IntentParams::new(uuid, region_size, region_count);
    let intent_bytes = iparams.device_len_required();

    // Size (or size-check) the SSD metadata devices, then format them.
    let bs_dev = open_or_create_metadata(&cfg.blocksum_path, blocksum_bytes, "blocksum store")?;
    let intent_dev = open_or_create_metadata(&cfg.intent_path, intent_bytes, "intent log")?;

    smol::block_on(async {
        BlocksumStore::create(bs_dev, params)
            .await
            .context("format blocksum store")?;
        IntentLog::create(intent_dev, iparams)
            .await
            .context("format intent log")?;
        Ok::<(), anyhow::Error>(())
    })?;

    Ok(CreateReport {
        data_disks: data_report,
        parity_cover,
        blocksum_bytes,
        intent_bytes,
    })
}

/// Reopen the SSD metadata for the daemon start path, validating the stored
/// array UUID against the config.
pub fn open_stores(cfg: &ArrayConfig) -> Result<(BlocksumStore<FileDev>, IntentLog<FileDev>)> {
    cfg.validate()
        .map_err(|e| anyhow::anyhow!("invalid config: {e}"))?;
    let uuid = cfg.uuid_bytes();

    let bs_dev = FileDev::open(&cfg.blocksum_path, true)
        .with_context(|| format!("open blocksum store {}", cfg.blocksum_path.display()))?;
    let intent_dev = FileDev::open(&cfg.intent_path, true)
        .with_context(|| format!("open intent log {}", cfg.intent_path.display()))?;

    smol::block_on(async {
        let blocksum = BlocksumStore::open(bs_dev)
            .await
            .context("open blocksum store")?;
        if blocksum.params().array_uuid() != &uuid {
            bail!(
                "blocksum store belongs to array {}, config is {}",
                format_uuid(*blocksum.params().array_uuid()),
                format_uuid(uuid)
            );
        }
        let intent = IntentLog::open(intent_dev)
            .await
            .context("open intent log")?;
        if intent.params().array_uuid() != &uuid {
            bail!(
                "intent log belongs to array {}, config is {}",
                format_uuid(*intent.params().array_uuid()),
                format_uuid(uuid)
            );
        }
        Ok((blocksum, intent))
    })
}

/// Generate a fresh array UUID from `/dev/urandom` (for a future
/// `ferraidd config-init` flow).
pub fn generate_uuid() -> String {
    let mut bytes = [0u8; 16];
    read_urandom(&mut bytes).expect("read /dev/urandom");
    format_uuid(bytes)
}

/// Open a metadata SSD device and ensure it is at least `required` bytes:
/// a block device is opened and size-checked; anything else is treated as a
/// regular file and (re)created at exactly `required` bytes.
fn open_or_create_metadata(path: &Path, required: u64, what: &str) -> Result<FileDev> {
    let is_block = std::fs::metadata(path)
        .map(|m| m.file_type().is_block_device())
        .unwrap_or(false);
    if is_block {
        let dev = FileDev::open(path, true)
            .with_context(|| format!("open {what} device {}", path.display()))?;
        if dev.len_bytes() < required {
            bail!(
                "{what} device {} is too small: {} bytes < required {required}",
                path.display(),
                dev.len_bytes()
            );
        }
        Ok(dev)
    } else {
        FileDev::create_sized(path, required)
            .with_context(|| format!("create {what} file {}", path.display()))
    }
}

/// Read `buf.len()` random bytes from `/dev/urandom` (no external crate).
fn read_urandom(buf: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").context("open /dev/urandom")?;
    f.read_exact(buf).context("read /dev/urandom")?;
    Ok(())
}

fn random_u64() -> Result<u64> {
    let mut b = [0u8; 8];
    read_urandom(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::config::{DiskSpec, VerifyModeCfg, parse_uuid};
    use std::path::PathBuf;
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

    /// Create a zeroed regular file of `len` bytes.
    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    const UUID: &str = "0123456789abcdeffedcba9876543210";

    /// Build a config with two 32 KiB data disks + one 64 KiB parity disk, and
    /// write it to `dir/config.json`. Returns the config and its path.
    fn setup(dir: &TmpDir) -> (ArrayConfig, PathBuf) {
        let d0 = dir.join("data0.img");
        let d1 = dir.join("data1.img");
        let p0 = dir.join("parity0.img");
        make_disk(&d0, 32 * 1024);
        make_disk(&d1, 32 * 1024);
        make_disk(&p0, 64 * 1024);

        let cfg = ArrayConfig {
            array_uuid: UUID.to_string(),
            array_name: "test".to_string(),
            granule_size: 4096,
            region_size: 16384,
            verify: VerifyModeCfg::Aligned,
            data_disks: vec![DiskSpec::new("0", &d0), DiskSpec::new("1", &d1)],
            parity_disks: vec![DiskSpec::new("p0", &p0)],
            blocksum_path: dir.join("blocksum.bin"),
            intent_path: dir.join("intent.bin"),
            control_socket: dir.join("ctl.sock"),
        };
        let cfg_path = dir.join("config.json");
        cfg.save(&cfg_path).unwrap();
        (cfg, cfg_path)
    }

    #[test]
    fn create_then_open_stores() {
        let dir = TmpDir::new("ok");
        let (cfg, cfg_path) = setup(&dir);

        let report = create_array(&cfg_path).unwrap();
        // 32 KiB data disks, granule-aligned parity cover = 32 KiB.
        assert_eq!(
            report.data_disks,
            vec![("0".to_string(), 32 * 1024), ("1".to_string(), 32 * 1024)]
        );
        assert_eq!(report.parity_cover, 32 * 1024);
        assert!(report.blocksum_bytes > 0);
        assert!(report.intent_bytes > 0);

        // Metadata files exist and are the reported size.
        assert_eq!(
            std::fs::metadata(&cfg.blocksum_path).unwrap().len(),
            report.blocksum_bytes
        );
        assert_eq!(
            std::fs::metadata(&cfg.intent_path).unwrap().len(),
            report.intent_bytes
        );

        // Reopen: uuid matches and the disk table is what we formatted.
        let (blocksum, intent) = open_stores(&cfg).unwrap();
        assert_eq!(blocksum.params().array_uuid(), &parse_uuid(UUID).unwrap());
        assert_eq!(intent.params().array_uuid(), &parse_uuid(UUID).unwrap());
        assert_eq!(blocksum.params().granule_size(), 4096);
        // 32 KiB / 4 KiB granule = 8 granules per disk (data and parity).
        assert_eq!(
            blocksum.params().disks(),
            &[
                (DiskRef::Data(0), 8),
                (DiskRef::Data(1), 8),
                (DiskRef::Parity(0), 8),
            ]
        );
        // parity_cover 32 KiB / 16 KiB region = 2 regions.
        assert_eq!(intent.params().region_count(), 2);
    }

    #[test]
    fn missing_data_disk_fails() {
        let dir = TmpDir::new("missingdata");
        let (mut cfg, _) = setup(&dir);
        cfg.data_disks[0].path = dir.join("does_not_exist.img");
        let cfg_path = dir.join("config2.json");
        cfg.save(&cfg_path).unwrap();
        assert!(create_array(&cfg_path).is_err());
    }

    #[test]
    fn undersized_parity_fails() {
        let dir = TmpDir::new("smallparity");
        let (cfg, _) = setup(&dir);
        // Shrink the parity disk below the 32 KiB cover.
        make_disk(&cfg.parity_disks[0].path, 16 * 1024);
        let cfg_path = dir.join("config3.json");
        cfg.save(&cfg_path).unwrap();
        let err = create_array(&cfg_path).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");
    }

    #[test]
    fn mismatched_uuid_on_reopen_fails() {
        let dir = TmpDir::new("uuidmismatch");
        let (mut cfg, cfg_path) = setup(&dir);
        create_array(&cfg_path).unwrap();
        // Point a fresh config at the same metadata but with a different UUID.
        cfg.array_uuid = "ffffffffffffffffffffffffffffffff".to_string();
        // (BlocksumStore, IntentLog) are not Debug, so match instead of unwrap_err.
        let err = match open_stores(&cfg) {
            Ok(_) => panic!("expected a uuid-mismatch error"),
            Err(e) => e,
        };
        assert!(
            format!("{err:#}").contains("belongs to array"),
            "got: {err:#}"
        );
    }

    #[test]
    fn generate_uuid_is_parseable_and_random() {
        let a = generate_uuid();
        let b = generate_uuid();
        assert!(parse_uuid(&a).is_ok());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b, "two draws should differ");
    }
}
