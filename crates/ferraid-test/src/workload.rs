use anyhow::{Context, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Configuration for the randomized IO workload.
#[derive(Clone)]
pub struct WorkloadConfig {
    pub seed: u64,
    pub num_files: usize,
    pub min_file_size: usize,
    pub max_file_size: usize,
}

impl Default for WorkloadConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            num_files: 50,
            min_file_size: 1,
            max_file_size: 512 * 1024, // 512 KB
        }
    }
}

/// Results from running a workload.
pub struct WorkloadResult {
    pub files_written: usize,
    pub bytes_written: u64,
    pub files_verified: usize,
}

/// Deterministically produce file `i`'s path and content, advancing `rng`
/// exactly as one `run_workload` iteration does. Sharing this generator is what
/// lets [`verify_workload`] reproduce the identical byte stream after a
/// restart/eject.
fn next_file(
    rng: &mut SmallRng,
    config: &WorkloadConfig,
    mount_point: &Path,
    i: usize,
) -> (PathBuf, Vec<u8>) {
    let file_path = mount_point.join(format!("testfile_{i:04}"));
    let size = rng.random_range(config.min_file_size..=config.max_file_size);
    let mut data = vec![0u8; size];
    rng.fill(&mut data[..]);
    (file_path, data)
}

/// Run a randomized IO workload on a mounted filesystem.
///
/// Writes random files, syncs, then reads them back and verifies SHA-256 checksums.
pub fn run_workload(mount_point: &Path, config: &WorkloadConfig) -> Result<WorkloadResult> {
    let mut rng = SmallRng::seed_from_u64(config.seed);
    let mut checksums: HashMap<PathBuf, [u8; 32]> = HashMap::new();
    let mut total_bytes: u64 = 0;

    // Phase 1: Write random files
    log::info!(
        "Writing {} random files to {}",
        config.num_files,
        mount_point.display()
    );

    for i in 0..config.num_files {
        let (file_path, data) = next_file(&mut rng, config, mount_point, i);
        let hash = Sha256::digest(&data);

        let mut file = fs::File::create(&file_path)
            .with_context(|| format!("failed to create {}", file_path.display()))?;
        file.write_all(&data)
            .with_context(|| format!("failed to write {}", file_path.display()))?;

        total_bytes += data.len() as u64;
        checksums.insert(file_path, hash.into());
    }

    // Phase 2: Sync to flush all writes to the device
    log::info!("Syncing filesystem...");
    Command::new("sync").status().context("failed to sync")?;

    // Phase 3: Read back and verify
    log::info!("Verifying {} files...", checksums.len());
    let mut verified = 0;

    for (path, expected_hash) in &checksums {
        let data = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;

        let actual_hash: [u8; 32] = Sha256::digest(&data).into();

        if actual_hash != *expected_hash {
            anyhow::bail!(
                "checksum mismatch for {}: expected {:x?}, got {:x?}",
                path.display(),
                expected_hash,
                actual_hash
            );
        }
        verified += 1;
    }

    log::info!(
        "Workload complete: {} files written ({} bytes), {} verified",
        config.num_files,
        total_bytes,
        verified
    );

    Ok(WorkloadResult {
        files_written: config.num_files,
        bytes_written: total_bytes,
        files_verified: verified,
    })
}

/// Deterministic non-zero byte pattern parameterized by `len`, `salt`, and `xor`.
pub fn marker_xor(len: usize, salt: u8, xor: u8) -> Vec<u8> {
    (0..len).map(|i| (i as u8) ^ salt ^ xor).collect()
}

/// Deterministic non-zero marker byte pattern (XOR `0xA5`).
pub fn marker(len: usize, salt: u8) -> Vec<u8> {
    marker_xor(len, salt, 0xA5)
}

/// Modest XFS workload (`max_file_size = 128 KiB`).
pub fn small_workload(seed: u64, num_files: usize, min_file_size: usize) -> WorkloadConfig {
    WorkloadConfig {
        seed,
        num_files,
        min_file_size,
        max_file_size: 128 * 1024,
    }
}

/// Format XFS on `dev`, mount it, run `wl`, and cleanly unmount (unmounts on panic too).
pub fn exercise_vdev(dev: &Path, wl: &WorkloadConfig) -> Result<()> {
    crate::fs::mkfs(dev, crate::fs::FsType::Xfs)?;
    let mount_dir = tempfile::tempdir().context("mount point")?;
    let guard = crate::fs::mount(dev, mount_dir.path())?;
    let res = run_workload(guard.path(), wl)?;
    log::info!(
        "vdev {}: {} files, {} bytes written, {} verified",
        dev.display(),
        res.files_written,
        res.bytes_written,
        res.files_verified
    );
    guard.unmount()?;
    Ok(())
}

/// Re-verify files previously written by [`run_workload`] with the same
/// `config`, WITHOUT rewriting them: regenerate each file's expected content
/// from the seed and compare byte-for-byte against what is on disk.
///
/// Used after a clean restart (data served again through the array) and after an
/// eject (data backing file mounted directly), to prove the exact bytes
/// survived. Returns the number of files verified.
pub fn verify_workload(mount_point: &Path, config: &WorkloadConfig) -> Result<usize> {
    let mut rng = SmallRng::seed_from_u64(config.seed);
    let mut verified = 0;

    for i in 0..config.num_files {
        let (file_path, expected) = next_file(&mut rng, config, mount_point, i);
        let actual = fs::read(&file_path)
            .with_context(|| format!("failed to read {}", file_path.display()))?;
        if actual != expected {
            let exp_hash: [u8; 32] = Sha256::digest(&expected).into();
            let act_hash: [u8; 32] = Sha256::digest(&actual).into();
            anyhow::bail!(
                "content mismatch for {} ({} expected vs {} on-disk bytes): \
                 expected sha {:x?}, got {:x?}",
                file_path.display(),
                expected.len(),
                actual.len(),
                exp_hash,
                act_hash
            );
        }
        verified += 1;
    }

    log::info!(
        "Re-verified {verified} files under {}",
        mount_point.display()
    );
    Ok(verified)
}
