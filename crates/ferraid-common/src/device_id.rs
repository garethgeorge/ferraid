//! Stable identity for a member device of an array.

use std::path::{Path, PathBuf};

/// Unique identifier for a device in the array.
///
/// Combines a logical name (e.g. "0", "sda") with the filesystem path
/// to the backing block device, so callers can always resolve back to
/// the underlying device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceId {
    name: String,
    block_device_path: PathBuf,
}

impl DeviceId {
    pub fn new(name: impl Into<String>, block_device_path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            block_device_path: block_device_path.into(),
        }
    }

    /// Returns the logical name of this device.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the path to the block device backing this disk.
    pub fn get_block_device_path(&self) -> &Path {
        &self.block_device_path
    }
}

impl std::fmt::Display for DeviceId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}
