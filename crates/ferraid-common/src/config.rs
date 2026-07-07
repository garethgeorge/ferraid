//! Array configuration file: JSON describing disks (by stable paths), SSD
//! metadata file locations, geometry, and runtime options.
//!
//! The config is the single source of array identity on the host filesystem:
//! data disks carry no ferraid metadata (an ejected disk mounts anywhere), so
//! their membership is recorded here by stable path (`/dev/disk/by-id/...` in
//! production). Size and geometry rules are delegated to [`ArrayLayout`] so the
//! config and the running array agree on exactly one set of invariants.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::layout::{ArrayLayout, DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE, LayoutError};

/// Verify mode as stored in the config (a subset of the running array's modes;
/// `always` is deliberately not exposed as a persisted default in v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifyModeCfg {
    /// No read-time verification.
    Off,
    /// Verify only granules a read fully covers (zero read amplification).
    #[default]
    Aligned,
}

/// One member disk: a logical name plus the stable path to its block device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskSpec {
    /// Logical name for reporting (e.g. "0", "sda", "left").
    pub name: String,
    /// Stable path to the backing block device (`/dev/disk/by-id/...`).
    pub path: PathBuf,
}

impl DiskSpec {
    pub fn new(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
        }
    }
}

/// The persisted array configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayConfig {
    /// Array UUID as 32 lowercase hex characters (see [`format_uuid`]).
    pub array_uuid: String,
    /// Human-readable array name.
    pub array_name: String,
    /// XXH3-128 blocksum granule size in bytes (power of two ≥ block align).
    #[serde(default = "default_granule")]
    pub granule_size: u64,
    /// Write-intent dirty-region size in bytes (power of two, ≥ granule).
    #[serde(default = "default_region")]
    pub region_size: u64,
    /// Read-time verification mode.
    #[serde(default)]
    pub verify: VerifyModeCfg,
    /// Data disks, exposed 1:1 as ublk devices. Never carry ferraid metadata.
    pub data_disks: Vec<DiskSpec>,
    /// Parity disks, wholly owned by ferraid (carry superblocks).
    pub parity_disks: Vec<DiskSpec>,
    /// Blocksum store file or block device (SSD).
    pub blocksum_path: PathBuf,
    /// Write-intent log file or block device (SSD).
    pub intent_path: PathBuf,
    /// Unix socket the daemon serves control RPC on.
    pub control_socket: PathBuf,
}

fn default_granule() -> u64 {
    DEFAULT_GRANULE_SIZE
}

fn default_region() -> u64 {
    DEFAULT_REGION_SIZE
}

/// Why an [`ArrayConfig`] failed [`validate`](ArrayConfig::validate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// No data disks were declared.
    NoDataDisks,
    /// No parity disks were declared.
    NoParityDisks,
    /// The array UUID is not 32 hex characters.
    BadUuid,
    /// Two member/metadata entries name the same path.
    DuplicatePath(PathBuf),
    /// A size or geometry rule failed (delegated to [`ArrayLayout::new`]).
    Layout(LayoutError),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::NoDataDisks => f.write_str("config declares no data disks"),
            ConfigError::NoParityDisks => f.write_str("config declares no parity disks"),
            ConfigError::BadUuid => f.write_str("array_uuid must be 32 hex characters"),
            ConfigError::DuplicatePath(p) => write!(f, "duplicate path: {}", p.display()),
            ConfigError::Layout(e) => write!(f, "geometry error: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<LayoutError> for ConfigError {
    fn from(e: LayoutError) -> Self {
        ConfigError::Layout(e)
    }
}

impl ArrayConfig {
    /// Read and parse a config from `path`. A JSON parse error surfaces as
    /// [`std::io::ErrorKind::InvalidData`] so the caller needs no serde_json
    /// error type.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Write the config to `path` as pretty-printed JSON.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, text)
    }

    /// Validate the config: non-empty disk lists, a parseable UUID, distinct
    /// paths across all members and metadata, and valid geometry (the size
    /// rules are delegated to [`ArrayLayout::new`]).
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.data_disks.is_empty() {
            return Err(ConfigError::NoDataDisks);
        }
        if self.parity_disks.is_empty() {
            return Err(ConfigError::NoParityDisks);
        }
        parse_uuid(&self.array_uuid)?;

        let mut seen: BTreeSet<&Path> = BTreeSet::new();
        for spec in self.data_disks.iter().chain(&self.parity_disks) {
            if !seen.insert(&spec.path) {
                return Err(ConfigError::DuplicatePath(spec.path.clone()));
            }
        }
        for p in [&self.blocksum_path, &self.intent_path] {
            if !seen.insert(p) {
                return Err(ConfigError::DuplicatePath(p.clone()));
            }
        }

        ArrayLayout::new(
            self.granule_size,
            self.region_size,
            self.data_disks.len() as u32,
            self.parity_disks.len() as u32,
        )?;
        Ok(())
    }

    /// Build the [`ArrayLayout`] this config describes, applying the same size
    /// rules as [`validate`](Self::validate).
    pub fn to_layout(&self) -> Result<ArrayLayout, LayoutError> {
        ArrayLayout::new(
            self.granule_size,
            self.region_size,
            self.data_disks.len() as u32,
            self.parity_disks.len() as u32,
        )
    }

    /// The array UUID as raw bytes.
    ///
    /// Precondition: the config passed [`validate`](Self::validate). Calling on
    /// an unvalidated config panics if the UUID is malformed.
    pub fn uuid_bytes(&self) -> [u8; 16] {
        parse_uuid(&self.array_uuid).expect("uuid_bytes called on a validated config")
    }
}

/// Parse a 32-hex-character array UUID into raw bytes. Accepts upper or lower
/// case; rejects any other length or non-hex characters.
pub fn parse_uuid(s: &str) -> Result<[u8; 16], ConfigError> {
    let bytes = s.as_bytes();
    if bytes.len() != 32 {
        return Err(ConfigError::BadUuid);
    }
    let mut out = [0u8; 16];
    for (o, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        let hi = hex_val(pair[0]).ok_or(ConfigError::BadUuid)?;
        let lo = hex_val(pair[1]).ok_or(ConfigError::BadUuid)?;
        *o = (hi << 4) | lo;
    }
    Ok(out)
}

/// Format raw UUID bytes as 32 lowercase hex characters.
pub fn format_uuid(bytes: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        s.push(hex_digit(b >> 4));
        s.push(hex_digit(b & 0x0f));
    }
    s
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_digit(v: u8) -> char {
    char::from_digit(v as u32, 16).expect("nibble is < 16")
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: &str = "00112233445566778899aabbccddeeff";

    fn base_config() -> ArrayConfig {
        ArrayConfig {
            array_uuid: UUID.to_string(),
            array_name: "test-array".to_string(),
            granule_size: 4096,
            region_size: 16384,
            verify: VerifyModeCfg::Aligned,
            data_disks: vec![
                DiskSpec::new("0", "/dev/disk/by-id/data0"),
                DiskSpec::new("1", "/dev/disk/by-id/data1"),
            ],
            parity_disks: vec![DiskSpec::new("p0", "/dev/disk/by-id/parity0")],
            blocksum_path: PathBuf::from("/ssd/blocksum.bin"),
            intent_path: PathBuf::from("/ssd/intent.bin"),
            control_socket: PathBuf::from("/run/ferraid.sock"),
        }
    }

    #[test]
    fn json_roundtrip_via_strings() {
        let cfg = base_config();
        let json = serde_json::to_string_pretty(&cfg).unwrap();
        let back: ArrayConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    fn defaults_fill_in_when_omitted() {
        // granule_size, region_size and verify are optional.
        let json = r#"{
            "array_uuid": "00112233445566778899aabbccddeeff",
            "array_name": "a",
            "data_disks": [{"name": "0", "path": "/d0"}],
            "parity_disks": [{"name": "p", "path": "/p0"}],
            "blocksum_path": "/b",
            "intent_path": "/i",
            "control_socket": "/s"
        }"#;
        let cfg: ArrayConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.granule_size, DEFAULT_GRANULE_SIZE);
        assert_eq!(cfg.region_size, DEFAULT_REGION_SIZE);
        assert_eq!(cfg.verify, VerifyModeCfg::Aligned);
    }

    #[test]
    fn verify_mode_serializes_lowercase() {
        assert_eq!(
            serde_json::to_string(&VerifyModeCfg::Off).unwrap(),
            "\"off\""
        );
        assert_eq!(
            serde_json::to_string(&VerifyModeCfg::Aligned).unwrap(),
            "\"aligned\""
        );
    }

    #[test]
    fn valid_config_passes() {
        assert_eq!(base_config().validate(), Ok(()));
    }

    #[test]
    fn no_data_disks_rejected() {
        let mut cfg = base_config();
        cfg.data_disks.clear();
        assert_eq!(cfg.validate(), Err(ConfigError::NoDataDisks));
    }

    #[test]
    fn no_parity_disks_rejected() {
        let mut cfg = base_config();
        cfg.parity_disks.clear();
        assert_eq!(cfg.validate(), Err(ConfigError::NoParityDisks));
    }

    #[test]
    fn bad_uuid_rejected() {
        let mut cfg = base_config();
        cfg.array_uuid = "not-a-uuid".to_string();
        assert_eq!(cfg.validate(), Err(ConfigError::BadUuid));
    }

    #[test]
    fn duplicate_disk_path_rejected() {
        let mut cfg = base_config();
        cfg.data_disks[1].path = cfg.data_disks[0].path.clone();
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::DuplicatePath(cfg.data_disks[0].path.clone()))
        );
    }

    #[test]
    fn duplicate_metadata_path_rejected() {
        let mut cfg = base_config();
        cfg.intent_path = cfg.blocksum_path.clone();
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::DuplicatePath(cfg.blocksum_path.clone()))
        );
    }

    #[test]
    fn metadata_path_colliding_with_disk_rejected() {
        let mut cfg = base_config();
        cfg.blocksum_path = cfg.parity_disks[0].path.clone();
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::DuplicatePath(cfg.parity_disks[0].path.clone()))
        );
    }

    #[test]
    fn bad_geometry_delegates_to_layout() {
        let mut cfg = base_config();
        cfg.granule_size = 4096 * 3; // not a power of two
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::Layout(LayoutError::GranuleNotPowerOfTwo))
        );

        let mut cfg = base_config();
        cfg.region_size = 2048; // smaller than granule
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::Layout(LayoutError::RegionNotMultipleOfGranule))
        );
    }

    #[test]
    fn to_layout_and_uuid_bytes_match() {
        let cfg = base_config();
        let layout = cfg.to_layout().unwrap();
        assert_eq!(layout.granule_size(), 4096);
        assert_eq!(layout.region_size(), 16384);
        assert_eq!(layout.num_data(), 2);
        assert_eq!(layout.num_parity(), 1);
        assert_eq!(
            cfg.uuid_bytes(),
            [
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff
            ]
        );
    }

    #[test]
    fn uuid_parse_roundtrip() {
        let bytes = parse_uuid(UUID).unwrap();
        assert_eq!(format_uuid(bytes), UUID);
        // format is always lowercase; parse accepts uppercase.
        let upper = UUID.to_uppercase();
        assert_eq!(parse_uuid(&upper).unwrap(), bytes);
        assert_eq!(format_uuid(bytes), UUID);
    }

    #[test]
    fn uuid_parse_edge_cases() {
        // Too short / too long.
        assert_eq!(parse_uuid(&UUID[..31]), Err(ConfigError::BadUuid));
        assert_eq!(parse_uuid(&format!("{UUID}0")), Err(ConfigError::BadUuid));
        // Correct length, non-hex character.
        let mut bad = UUID.to_string();
        bad.replace_range(0..1, "g");
        assert_eq!(parse_uuid(&bad), Err(ConfigError::BadUuid));
        // Empty.
        assert_eq!(parse_uuid(""), Err(ConfigError::BadUuid));
        // All-zero and all-f roundtrip.
        assert_eq!(format_uuid([0u8; 16]), "0".repeat(32));
        assert_eq!(format_uuid([0xffu8; 16]), "f".repeat(32));
    }

    #[test]
    fn load_save_roundtrip_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let cfg = base_config();
        cfg.save(&path).unwrap();
        let back = ArrayConfig::load(&path).unwrap();
        assert_eq!(cfg, back);
    }

    #[test]
    fn load_rejects_garbage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.json");
        std::fs::write(&path, "this is not json").unwrap();
        let err = ArrayConfig::load(&path).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }
}
