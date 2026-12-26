pub mod array_rig;
pub mod conformance;
pub mod device;
pub mod fs;
pub mod harness;
pub mod log_writes;
pub mod workload;

use std::path::PathBuf;

/// Base directory for throwaway disk-image scratch used by the ublk-backed
/// rigs and conformance tests.
///
/// Defaults to `/var/tmp` (overridable via `FERRAID_TEST_TMPDIR`). The default
/// is deliberately NOT the canonical temp dir: in the Lima VM `/tmp` is tmpfs,
/// and these backing files are multi-hundred-MB disk images fronting real ublk
/// devices with O_DIRECT — they need a real on-disk filesystem. `/var/tmp` is
/// such a filesystem; override only if you have another real-disk scratch area.
pub fn scratch_base() -> PathBuf {
    match std::env::var_os("FERRAID_TEST_TMPDIR") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from("/var/tmp"),
    }
}
