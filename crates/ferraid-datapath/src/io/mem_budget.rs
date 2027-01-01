//! Linux RAM and cgroup v2 memory-limit sizing for retained `ScratchPool`s.
//!
//! Reads `/proc/meminfo` and ancestor cgroup v2 `memory.max` limits once at
//! coordinator / vdev startup so retained scratch budgets adapt cleanly to
//! constrained containers and SBCs without putting OS file I/O inside
//! `ferraid-core`.

use std::fs;
use std::path::{Component, Path, PathBuf};

const MIB: usize = 1024 * 1024;
const MIN_COORD_SCRATCH_BYTES: usize = 16 * MIB;
const MAX_COORD_SCRATCH_BYTES: usize = 512 * MIB;
const DEFAULT_COORD_RAM_CAP_BYTES: usize = 256 * MIB;
const PER_MEMBER_COORD_TARGET_BYTES: usize = 32 * MIB;
const MIN_VDEV_RAM_CAP_BYTES: usize = 4 * MIB;

/// Parse `MemTotal:` from `/proc/meminfo` contents into bytes.
pub(crate) fn parse_proc_memtotal_bytes(contents: &str) -> Option<u64> {
    for line in contents.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let val = parts.next()?.parse::<u64>().ok()?;
        let mult = match parts.next() {
            Some("B") | Some("b") => 1u64,
            Some("kB") | Some("KB") | Some("KiB") | None => 1024u64,
            Some("MB") | Some("mB") | Some("MiB") => 1024u64 * 1024,
            Some("GB") | Some("gB") | Some("GiB") => 1024u64 * 1024 * 1024,
            Some(_) => return None,
        };
        return val.checked_mul(mult);
    }
    None
}

/// Extract the cgroup v2 relative path from `/proc/self/cgroup` (`0::<path>`).
pub(crate) fn parse_cgroup_v2_rel_path(contents: &str) -> Option<&str> {
    for line in contents.lines() {
        if let Some(path) = line.strip_prefix("0::") {
            return Some(path.trim().trim_start_matches('/'));
        }
    }
    None
}

/// Parse a cgroup v2 `memory.max` file (`"max"` returns `None`).
pub(crate) fn parse_cgroup_memory_max(contents: &str) -> Option<u64> {
    let trimmed = contents.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Walk from `cgroup_root.join(rel_path)` up to `cgroup_root` inclusive and
/// return the minimum finite `memory.max` limit found across ancestors.
pub(crate) fn read_cgroup_v2_memory_max(cgroup_root: &Path, rel_path: &str) -> Option<u64> {
    let mut dirs = Vec::new();
    let mut cur = PathBuf::from(cgroup_root);
    dirs.push(cur.clone());
    for comp in Path::new(rel_path).components() {
        if let Component::Normal(seg) = comp {
            cur.push(seg);
            dirs.push(cur.clone());
        }
    }

    let mut min_limit: Option<u64> = None;
    for dir in dirs.into_iter().rev() {
        let Ok(contents) = fs::read_to_string(dir.join("memory.max")) else {
            continue;
        };
        if let Some(limit) = parse_cgroup_memory_max(&contents) {
            min_limit = Some(min_limit.map_or(limit, |prev| prev.min(limit)));
        }
    }
    min_limit
}

/// Return `min(MemTotal, cgroup v2 memory.max)`, falling back to whichever is
/// readable.
pub(crate) fn effective_ram_bytes() -> Option<u64> {
    let mem_total = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| parse_proc_memtotal_bytes(&s));
    let cgroup_max = fs::read_to_string("/proc/self/cgroup").ok().and_then(|s| {
        parse_cgroup_v2_rel_path(&s)
            .and_then(|rel| read_cgroup_v2_memory_max(Path::new("/sys/fs/cgroup"), rel))
    });

    match (mem_total, cgroup_max) {
        (Some(m), Some(c)) => Some(m.min(c)),
        (Some(m), None) => Some(m),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

/// Coordinator `ArrayCore::scratch` retained byte budget.
pub(crate) fn coord_scratch_budget_bytes(
    effective_ram: Option<u64>,
    total_members: usize,
) -> usize {
    let topo_target = total_members
        .max(1)
        .saturating_mul(PER_MEMBER_COORD_TARGET_BYTES)
        .clamp(MIN_COORD_SCRATCH_BYTES, MAX_COORD_SCRATCH_BYTES);
    let ram_cap = effective_ram
        .map(|r| {
            usize::try_from(r / 10)
                .unwrap_or(usize::MAX)
                .clamp(MIN_COORD_SCRATCH_BYTES, MAX_COORD_SCRATCH_BYTES)
        })
        .unwrap_or(DEFAULT_COORD_RAM_CAP_BYTES);
    topo_target.min(ram_cap)
}

/// Per-vdev `VdQueueHandler` `ScratchPool` retained byte budget.
pub(crate) fn vdev_scratch_budget_bytes(
    effective_ram: Option<u64>,
    queue_depth: usize,
    max_io_buf_bytes: usize,
) -> usize {
    let queue_cap = queue_depth
        .max(1)
        .saturating_mul(max_io_buf_bytes.max(4096));
    let ram_cap = effective_ram
        .map(|r| {
            usize::try_from(r / 16)
                .unwrap_or(usize::MAX)
                .max(MIN_VDEV_RAM_CAP_BYTES)
        })
        .unwrap_or(queue_cap);
    queue_cap.min(ram_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_memtotal_units() {
        let sample = "MemTotal:       16384000 kB\nMemFree: 1234 kB\n";
        assert_eq!(parse_proc_memtotal_bytes(sample), Some(16_384_000 * 1024));
        assert_eq!(
            parse_proc_memtotal_bytes("MemTotal: 512 MB\n"),
            Some(512 * 1024 * 1024)
        );
        assert_eq!(parse_proc_memtotal_bytes("MemTotal: 4096 B\n"), Some(4096));
        assert_eq!(
            parse_proc_memtotal_bytes("MemTotal: 1024\n"),
            Some(1024 * 1024)
        );
        assert_eq!(parse_proc_memtotal_bytes("MemFree: 1024 kB\n"), None);
        assert_eq!(parse_proc_memtotal_bytes("MemTotal: 1024 XB\n"), None);
    }

    #[test]
    fn parses_cgroup_v2_path_and_memory_max() {
        let cgroup = "2:cpu:/foo\n0::/system.slice/ferraid@pool.service\n";
        assert_eq!(
            parse_cgroup_v2_rel_path(cgroup),
            Some("system.slice/ferraid@pool.service")
        );
        assert_eq!(parse_cgroup_v2_rel_path("0::/\n"), Some(""));
        assert_eq!(parse_cgroup_v2_rel_path("1:name=systemd:/\n"), None);

        assert_eq!(parse_cgroup_memory_max("max\n"), None);
        assert_eq!(parse_cgroup_memory_max(""), None);
        assert_eq!(parse_cgroup_memory_max("notanumber\n"), None);
        assert_eq!(
            parse_cgroup_memory_max("536870912\n"),
            Some(512 * 1024 * 1024)
        );
    }

    #[test]
    fn reads_minimum_ancestor_cgroup_memory_max_and_ignores_dotdot() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let parent = root.join("system.slice");
        let leaf = parent.join("ferraid.service");
        fs::create_dir_all(&leaf).unwrap();

        fs::write(root.join("memory.max"), "max\n").unwrap();
        fs::write(parent.join("memory.max"), format!("{}\n", 256 * MIB)).unwrap();
        fs::write(leaf.join("memory.max"), format!("{}\n", 512 * MIB)).unwrap();

        assert_eq!(
            read_cgroup_v2_memory_max(root, "system.slice/ferraid.service"),
            Some(256 * MIB as u64)
        );
        // `..` segments are ignored so relative paths cannot escape `cgroup_root`.
        assert_eq!(
            read_cgroup_v2_memory_max(root, "../../system.slice/ferraid.service"),
            Some(256 * MIB as u64)
        );

        fs::write(leaf.join("memory.max"), format!("{}\n", 128 * MIB)).unwrap();
        assert_eq!(
            read_cgroup_v2_memory_max(root, "system.slice/ferraid.service"),
            Some(128 * MIB as u64)
        );
    }

    #[test]
    fn budget_scales_across_container_sbc_vm_and_nas() {
        // 128 MiB container: floor kicks in at 16 MiB coord / 8 MiB vdev.
        assert_eq!(
            coord_scratch_budget_bytes(Some(128 * MIB as u64), 6),
            16 * MIB
        );
        assert_eq!(
            vdev_scratch_budget_bytes(Some(128 * MIB as u64), 64, 512 * 1024),
            8 * MIB
        );

        // 512 MiB SBC: 10% = 51 MiB coord (<= 192 MiB target), 1/16 = 32 MiB vdev.
        assert_eq!(
            coord_scratch_budget_bytes(Some(512 * MIB as u64), 6),
            (512 * MIB as u64 / 10) as usize
        );
        assert_eq!(
            vdev_scratch_budget_bytes(Some(512 * MIB as u64), 64, 512 * 1024),
            32 * MIB
        );

        // 4 GiB VM: 4d2p target 192 MiB < 10% RAM (409 MiB); 8d2p target 320 MiB.
        assert_eq!(
            coord_scratch_budget_bytes(Some(4096 * MIB as u64), 6),
            192 * MIB
        );
        assert_eq!(
            coord_scratch_budget_bytes(Some(4096 * MIB as u64), 10),
            320 * MIB
        );
        assert_eq!(
            vdev_scratch_budget_bytes(Some(4096 * MIB as u64), 64, 512 * 1024),
            32 * MIB
        );

        // 64 GiB NAS with 24 disks: capped at 512 MiB coord, 32 MiB vdev.
        assert_eq!(
            coord_scratch_budget_bytes(Some(65536 * MIB as u64), 24),
            512 * MIB
        );
        assert_eq!(
            vdev_scratch_budget_bytes(Some(65536 * MIB as u64), 64, 512 * 1024),
            32 * MIB
        );

        // Unreadable host memory falls back safely.
        assert_eq!(coord_scratch_budget_bytes(None, 10), 256 * MIB);
        assert_eq!(vdev_scratch_budget_bytes(None, 64, 512 * 1024), 32 * MIB);
    }
}
