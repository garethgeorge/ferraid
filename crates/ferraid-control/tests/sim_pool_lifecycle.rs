//! Deterministic host-tier **Pool Lifecycle State-Machine Fuzzer** (`ChaCha8Rng`).
//!
//! Walks real pools (4 MiB sparse files, 4 KiB alignment, 16 KiB regions, single
//! `host_config_dir`, real `run_dir` with `pool.lock`/`meta.json`/`ublk.json`,
//! real `by-ferraid` symlinks, real `ferraid-coord`, real
//! `attach_or_recover_vdevs_with_backend` + `MockUblkKernel`, real
//! `udev_link_lookup`, real `cleanup_orphan_runtime_with_backend`, and real
//! offline `pool_admin` CAS verbs) across all 3 states:
//!
//! - `Live` (R/W or R/O)
//! - `CrashedQuiesced` (after simulated `SIGKILL`, with optional fault injection)
//! - `Stopped` (after clean `down` or `down --force`)
//!
//! Asserts ALL 6 universal invariants after every transition:
//! 1. **Seamless `SIGKILL` -> restart recovery:** untampered crash + same
//!    `read_only` mode reattaches 100% of vdevs with identical `dev_id`s, zero
//!    stale-table fallback events, and zero deleted vdevs.
//! 2. **Mode exclusivity:** while `Live` OR `CrashedQuiesced`, every offline
//!    mutating command fails closed with `ExitClass::Conflict` (exit 3;
//!    specifically `CliExitError` when `CrashedQuiesced`) without altering
//!    config or runtime files.
//! 3. **Zero leaks on clean `down` / `down --force`:** 0 live/quiesced mock
//!    vdevs, 0 `ublk.json`/`meta.json`/symlinks, `pool.lock` acquirable.
//! 4. **Runtime-to-config agreement:** while `Live`, `udev_link_lookup(dev_id)`
//!    and `by-ferraid/<pool>/<label>` match `MockUblkKernel` and current
//!    `ArrayMeta`.
//! 5. **Faulted recovery cleanup:** when a fault is injected (dropped quiesced
//!    vdev, semantic/syntax corrupt `ublk.json`, `fail_recover` on vdev 0 or
//!    mid-recovery vdev 1, or `read_only` mode flip on restart), restart deletes
//!    ALL remaining orphaned mock vdevs (zero leaks) and comes up cleanly on
//!    fresh vdevs.
//! 6. **Byte shadow & parity oracle:** surviving data matches shadow across
//!    replaces, crashes, offline grows, rebinds, and renames, and `verify`
//!    reports 0 mismatches when healthy.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ferraid_control::admin::pool_admin::{
    AddOptions, RemoveOptions, add_data_disks_with_options, open_pool_in, rebind_disks,
    recover_pool_offline, remove_disk_with_wipe, rename_pool_offline, wipe_devices_for_pool,
};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::errors::{
    CliExitError, ExitClass, classify_error, classify_error_exit,
};
use ferraid_control::control::pool_service::{
    cleanup_orphan_runtime_with_backend, udev_link_lookup,
};
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled, UnfilledBuf};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState};
use ferraid_datapath::coordinator::{
    CoordHandle, CoordMsg, QueueBridge, StartOptions, VdevOp, spawn_with_options,
};
use ferraid_datapath::disk::gpt::{generate_gpt_uuid, read_gpt_at, write_gpt_layout};
use ferraid_datapath::disk::host_config::host_config_path;
use ferraid_datapath::disk::pool_lock::{
    PoolLockGuard, PoolLockedError, RuntimeMeta, UBLK_TABLE_SCHEMA_VERSION, UblkRecoveryTable,
    meta_json_path, pool_lock_path, read_ublk_table, remove_runtime_meta, ublk_json_path,
    write_runtime_meta, write_ublk_table,
};
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_datapath::ublk::array_target::{
    ArrayHandle, MockUblkDevState, MockUblkKernel, UblkRecoveryContext,
    attach_or_recover_vdevs_with_backend,
};
use ferraid_proto::rpc::PROTOCOL_VERSION;
use ferraid_proto::status::{ArrayState, CompletedJob, EventKind, JobOutcome, JobTerminalState};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use tempfile::TempDir;

const DISK_LEN: u64 = 12 << 20;
const REGION: u64 = 16 << 10;
const BLOCK: usize = 4096;
const SHADOW_LEN: usize = 64 * 1024;
const DEFAULT_BASE_SEED: u64 = 0x11FE_C1C1_2026;
const DEFAULT_SEEDS: usize = 12;
const DEFAULT_OPS_PER_SEED: usize = 30;
const MAX_DATA_DISKS: usize = 4;

fn seed_count() -> usize {
    let (n, _is_default) =
        ferraid_core::test_seed::env_u64("FERRAID_LIFECYCLE_SEEDS", DEFAULT_SEEDS as u64);
    usize::try_from(n)
        .unwrap_or_else(|_| panic!("invalid FERRAID_LIFECYCLE_SEEDS={n}: exceeds usize::MAX"))
        .max(1)
}

fn make_sparse(path: &Path, len: u64) {
    let f = File::create(path).unwrap();
    f.set_len(len).unwrap();
}

fn io_roundtrip(handle: &CoordHandle, vdev: usize, op: VdevOp) -> (i32, Option<MaybeFilled>) {
    let bridge = QueueBridge::new().unwrap();
    handle.send(CoordMsg::Io {
        vdev,
        tag: 0,
        op,
        reply: Arc::clone(&bridge),
    });
    let mut counter = 0u64;
    let fd = bridge.eventfd_raw();
    loop {
        let rc = unsafe { libc::read(fd, &mut counter as *mut u64 as *mut libc::c_void, 8) };
        if rc == 8 {
            break;
        }
        assert_eq!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::Interrupted
        );
    }
    let mut replies = bridge.drain();
    assert_eq!(replies.len(), 1);
    let r = replies.pop().unwrap();
    (r.result, r.data)
}

fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
    let mut buf = AlignedBuf::new(len);
    buf.as_mut_slice().fill(fill);
    let (rc, _) = io_roundtrip(handle, vdev, VdevOp::Write { off, data: buf });
    rc
}

fn read_vdev(handle: &CoordHandle, vdev: usize, off: u64, len: usize) -> (i32, Option<Vec<u8>>) {
    let buf = UnfilledBuf::new(len);
    let (rc, data) = io_roundtrip(handle, vdev, VdevOp::Read { off, buf });
    (
        rc,
        data.and_then(|b| b.as_filled().map(|a| a.as_slice().to_vec())),
    )
}

fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
    let (rc, _) = io_roundtrip(handle, vdev, VdevOp::Flush);
    rc
}

fn wait_job_done(handle: &CoordHandle, op: OpKind) -> CompletedJob {
    for _ in 0..4000 {
        let st = handle.status().unwrap();
        if st.op(op).is_none()
            && let Some(job) = st.last_job(op)
        {
            return job.clone();
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("job {op:?} did not complete in time");
}

#[derive(Debug, Default, Clone)]
struct LifecycleStats {
    boots_fresh: usize,
    boots_seamless_recovery: usize,
    boots_faulted_recovery: usize,
    clean_downs: usize,
    sigkills: usize,
    force_downs: usize,
    force_down_del_retry: usize,
    guest_writes: usize,
    guest_reads: usize,
    guest_ro_write_refusals: usize,
    guest_flushes: usize,
    online_fails: usize,
    online_replaces_data: usize,
    online_replaces_parity: usize,
    online_reattaches: usize,
    online_verifies: usize,
    offline_adds: usize,
    offline_removes: usize,
    offline_renames: usize,
    offline_recovers: usize,
    offline_rebinds: usize,
    offline_wipes: usize,
    exclusivity_checks_live: usize,
    exclusivity_checks_quiesced: usize,
    fault_drop_quiesced: usize,
    fault_corrupt_ublk_semantic: usize,
    fault_stale_config_hash: usize,
    fault_corrupt_ublk_syntax: usize,
    fault_fail_recover_first: usize,
    fault_fail_recover_mid: usize,
    fault_ro_flip: usize,
}

impl LifecycleStats {
    fn merge(&mut self, o: &Self) {
        self.boots_fresh += o.boots_fresh;
        self.boots_seamless_recovery += o.boots_seamless_recovery;
        self.boots_faulted_recovery += o.boots_faulted_recovery;
        self.clean_downs += o.clean_downs;
        self.sigkills += o.sigkills;
        self.force_downs += o.force_downs;
        self.force_down_del_retry += o.force_down_del_retry;
        self.guest_writes += o.guest_writes;
        self.guest_reads += o.guest_reads;
        self.guest_ro_write_refusals += o.guest_ro_write_refusals;
        self.guest_flushes += o.guest_flushes;
        self.online_fails += o.online_fails;
        self.online_replaces_data += o.online_replaces_data;
        self.online_replaces_parity += o.online_replaces_parity;
        self.online_reattaches += o.online_reattaches;
        self.online_verifies += o.online_verifies;
        self.offline_adds += o.offline_adds;
        self.offline_removes += o.offline_removes;
        self.offline_renames += o.offline_renames;
        self.offline_recovers += o.offline_recovers;
        self.offline_rebinds += o.offline_rebinds;
        self.offline_wipes += o.offline_wipes;
        self.exclusivity_checks_live += o.exclusivity_checks_live;
        self.exclusivity_checks_quiesced += o.exclusivity_checks_quiesced;
        self.fault_drop_quiesced += o.fault_drop_quiesced;
        self.fault_corrupt_ublk_semantic += o.fault_corrupt_ublk_semantic;
        self.fault_stale_config_hash += o.fault_stale_config_hash;
        self.fault_corrupt_ublk_syntax += o.fault_corrupt_ublk_syntax;
        self.fault_fail_recover_first += o.fault_fail_recover_first;
        self.fault_fail_recover_mid += o.fault_fail_recover_mid;
        self.fault_ro_flip += o.fault_ro_flip;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrashFault {
    DroppedQuiescedVdev(i32),
    CorruptUblkJsonSemantic,
    FailRecoverVdev(i32),
}

struct LivePool {
    handle: ArrayHandle,
    _pool_lock: PoolLockGuard,
    read_only: bool,
    dev_ids: Vec<(String, i32)>,
}

struct CrashedPool {
    prev_read_only: bool,
    prev_dev_ids: Vec<(String, i32)>,
    fault: Option<CrashFault>,
    pool_name_at_crash: String,
}

enum PoolState {
    Live(Box<LivePool>),
    CrashedQuiesced(CrashedPool),
    Stopped,
}

struct FuzzEnv {
    seed: u64,
    _dir: TempDir,
    run_dir: PathBuf,
    host_dir: PathBuf,
    by_ferraid_dir: PathBuf,
    placement: ConfigPlacement,
    pool_guid: Guid,
    pool_name: String,
    rename_seq: usize,
    disk_seq: usize,
    /// Active pool members keyed by logical label (`data-0`, `parity-0`, ...).
    members: BTreeMap<String, PathBuf>,
    /// Members currently marked `Failed` in pool metadata.
    failed_members: BTreeSet<String>,
    /// Retired disks from this pool that still carry authenticated P2 metadata
    /// (from online replace or offline remove with `wipe=false`), usable to
    /// exercise `wipe_devices_for_pool` cleanly.
    retired_meta_disks: Vec<PathBuf>,
    /// Byte shadow oracle for the first `SHADOW_LEN` bytes of every data member.
    shadows: BTreeMap<String, Vec<u8>>,
    mock_kernel: Arc<MockUblkKernel>,
    state: PoolState,
    /// Syntax-corrupt `ublk.json` injected while `Stopped` (cleared on next boot).
    stopped_corrupt_ublk: bool,
    trace: Vec<String>,
    stats: LifecycleStats,
}

impl FuzzEnv {
    fn new(seed: u64, rng: &mut ChaCha8Rng) -> Self {
        let dir = tempfile::Builder::new()
            .prefix("ferraid-lcfuzz-")
            .tempdir()
            .unwrap();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        let by_ferraid_dir = dir.path().join("by-ferraid");
        for d in [&run_dir, &host_dir, &by_ferraid_dir] {
            fs::create_dir_all(d).unwrap();
        }

        // Vary ConfigPlacement and initial parity count across seeds so every
        // offline verb (including `rebind`, `remove` parity, and `wipe`) is
        // exercised thoroughly.
        let placement = if seed % 3 == 2 {
            ConfigPlacement::Host
        } else {
            ConfigPlacement::OnDisk
        };
        let n_parity = if rng.random_bool(0.55) { 2 } else { 1 };

        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let mut data_paths = vec![d0.clone(), d1.clone()];
        for p in &data_paths {
            make_sparse(p, DISK_LEN);
        }
        let mut parity_paths = Vec::with_capacity(n_parity);
        for i in 0..n_parity {
            let p = dir.path().join(format!("p{i}.img"));
            make_sparse(&p, DISK_LEN);
            parity_paths.push(p);
        }

        let pool_name = format!("lcfuzz{}", seed & 0xffff);
        let created = format_pool_with_options(
            &pool_name,
            &data_paths,
            &parity_paths,
            REGION,
            &CreateOptions {
                config_placement: placement,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let mut members = BTreeMap::new();
        let mut shadows = BTreeMap::new();
        for (i, p) in data_paths.drain(..).enumerate() {
            let lbl = format!("data-{i}");
            members.insert(lbl.clone(), p);
            shadows.insert(lbl, vec![0u8; SHADOW_LEN]);
        }
        for (i, p) in parity_paths.drain(..).enumerate() {
            members.insert(format!("parity-{i}"), p);
        }

        Self {
            seed,
            _dir: dir,
            run_dir,
            host_dir,
            by_ferraid_dir,
            placement,
            pool_guid: created.array_guid,
            pool_name,
            rename_seq: 0,
            disk_seq: 0,
            members,
            failed_members: BTreeSet::new(),
            retired_meta_disks: Vec::new(),
            shadows,
            mock_kernel: MockUblkKernel::new(),
            state: PoolState::Stopped,
            stopped_corrupt_ublk: false,
            trace: Vec::new(),
            stats: LifecycleStats::default(),
        }
    }

    fn record(&mut self, msg: impl Into<String>) {
        self.trace.push(msg.into());
    }

    fn ctx(&self) -> String {
        format!(
            "seed={:#x} placement={:?} pool={} trace={:?}",
            self.seed, self.placement, self.pool_name, self.trace
        )
    }

    fn scan(&self) -> ScanConfig {
        ScanConfig::only_dir(self._dir.path())
    }

    fn data_labels(&self) -> Vec<String> {
        self.members
            .keys()
            .filter(|k| k.starts_with("data-"))
            .cloned()
            .collect()
    }

    fn parity_labels(&self) -> Vec<String> {
        self.members
            .keys()
            .filter(|k| k.starts_with("parity-"))
            .cloned()
            .collect()
    }

    fn next_disk_path(&mut self, tag: &str) -> PathBuf {
        self.disk_seq += 1;
        let p = self._dir.path().join(format!(
            "{tag}_{}_{}.img",
            self.seed & 0xffff,
            self.disk_seq
        ));
        make_sparse(&p, DISK_LEN);
        p
    }

    fn snapshot_host_config(&self) -> Option<Vec<u8>> {
        let hex = self.pool_guid.to_hex();
        fs::read(host_config_path(&self.host_dir.join(&hex))).ok()
    }

    /// Boot the pool from `Stopped` or `CrashedQuiesced` into `Live`, checking
    /// Invariant 1 (seamless recovery) or Invariant 5 (faulted recovery cleanup).
    fn boot(&mut self, read_only: bool, allow_missing_disks: bool) {
        let prev = std::mem::replace(&mut self.state, PoolState::Stopped);
        let expect_seamless = matches!(
            &prev,
            PoolState::CrashedQuiesced(c) if c.fault.is_none() && c.prev_read_only == read_only
        );
        let expect_faulted_cleanup = match &prev {
            PoolState::CrashedQuiesced(c) => c.fault.is_some() || c.prev_read_only != read_only,
            PoolState::Stopped => self.stopped_corrupt_ublk,
            PoolState::Live(_) => panic!("boot called while Live: {}", self.ctx()),
        };
        let crashed_prev_ids = match &prev {
            PoolState::CrashedQuiesced(c) => Some(c.prev_dev_ids.clone()),
            _ => None,
        };
        let crashed_had_live_orphans =
            matches!(&prev, PoolState::CrashedQuiesced(_)) && self.mock_kernel.quiesced_count() > 0;

        if matches!(&prev, PoolState::CrashedQuiesced(c) if c.prev_read_only != read_only) {
            self.stats.fault_ro_flip += 1;
        }
        self.stopped_corrupt_ublk = false;

        let lock_path = pool_lock_path(&self.run_dir, self.pool_guid);
        let pool_lock = PoolLockGuard::acquire(&lock_path)
            .unwrap_or_else(|e| panic!("acquire pool.lock on boot failed ({e:#}): {}", self.ctx()));

        let mut opts = StartOptions::for_pool(self.pool_guid.to_hex());
        opts.host_config_dir = Some(self.host_dir.clone());
        opts.scan = self.scan();
        opts.read_only = read_only;
        opts.allow_missing_disks = allow_missing_disks;
        let boot = spawn_with_options(opts)
            .unwrap_or_else(|e| panic!("spawn_with_options failed ({e:#}): {}", self.ctx()));
        let boot_id = boot.boot_id;
        let booted_name = boot.meta.array_name.to_string();
        assert_eq!(
            booted_name,
            self.pool_name,
            "booted pool name mismatch: {}",
            self.ctx()
        );

        write_runtime_meta(
            &meta_json_path(&self.run_dir, self.pool_guid),
            &RuntimeMeta {
                pool_guid: self.pool_guid.to_hex(),
                pool_name: booted_name,
                pid: std::process::id(),
                boot_id,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let outcome = boot
            .waiter
            .wait()
            .unwrap_or_else(|e| panic!("recovery waiter failed ({e:#}): {}", self.ctx()));

        let deleted_before = self.mock_kernel.deleted_count();
        let recovery_ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_json_path(&self.run_dir, self.pool_guid)),
            symlink_base_dir: Some(self.by_ferraid_dir.clone()),
        };
        let backend: Arc<dyn ferraid_datapath::ublk::array_target::UblkCtrlBackend> =
            self.mock_kernel.clone();
        let mut handle =
            attach_or_recover_vdevs_with_backend(boot, outcome, Some(recovery_ctx), backend)
                .unwrap_or_else(|e| {
                    panic!("attach_or_recover_vdevs failed ({e:#}): {}", self.ctx())
                });

        let mut new_dev_ids: Vec<(String, i32)> = handle
            .vdevs()
            .iter()
            .map(|v| (v.label.clone(), v.dev_id))
            .collect();
        let (events, _, _) = handle.coord().peek().events(None, None);
        let has_stale_fallback_event = events.iter().any(|ev| {
            matches!(
                &ev.kind,
                EventKind::ConfigMirrorDegraded { detail }
                    if detail.contains("ublk.json")
                        || detail.contains("stale/partial")
                        || detail.contains("user-recovery")
            )
        });

        // Invariant 1: Seamless SIGKILL -> restart recovery.
        if expect_seamless {
            let expected_ids = crashed_prev_ids.expect("prev_dev_ids");
            assert_eq!(
                handle.reattached_vdevs,
                expected_ids.len(),
                "Invariant 1 violated: expected 100% vdevs reattached: {}",
                self.ctx()
            );
            assert_eq!(
                new_dev_ids,
                expected_ids,
                "Invariant 1 violated: dev_ids changed across seamless recovery: {}",
                self.ctx()
            );
            assert!(
                !has_stale_fallback_event,
                "Invariant 1 violated: unexpected stale-table fallback event: {events:?} ({})",
                self.ctx()
            );
            assert_eq!(
                self.mock_kernel.deleted_count(),
                deleted_before,
                "Invariant 1 violated: seamless recovery deleted vdevs: {}",
                self.ctx()
            );
            self.stats.boots_seamless_recovery += 1;
        } else if expect_faulted_cleanup {
            // Invariant 5: Faulted recovery cleanup (zero leaks, fresh vdevs).
            assert_eq!(
                handle.reattached_vdevs,
                0,
                "Invariant 5 violated: faulted recovery must fall back to fresh vdevs: {}",
                self.ctx()
            );
            assert!(
                has_stale_fallback_event,
                "Invariant 5 violated: expected ConfigMirrorDegraded warning on faulted recovery: {events:?} ({})",
                self.ctx()
            );
            if crashed_had_live_orphans {
                assert!(
                    self.mock_kernel.deleted_count() > deleted_before,
                    "Invariant 5 violated: expected remaining orphaned mock vdevs to be deleted: {}",
                    self.ctx()
                );
            }
            assert_eq!(
                self.mock_kernel.quiesced_count(),
                0,
                "Invariant 5 violated: leaked quiesced mock vdevs after faulted recovery: {:?} ({})",
                self.mock_kernel.devices(),
                self.ctx()
            );
            assert_eq!(
                self.mock_kernel.total_device_count(),
                handle.vdevs().len(),
                "Invariant 5 violated: leaked mock vdevs after faulted recovery: {:?} ({})",
                self.mock_kernel.devices(),
                self.ctx()
            );
            self.stats.boots_faulted_recovery += 1;
        } else {
            assert_eq!(
                handle.reattached_vdevs,
                0,
                "fresh boot from Stopped must not report reattached vdevs: {}",
                self.ctx()
            );
            self.stats.boots_fresh += 1;
        }

        // Drain online `OpKind::Clear` (if any newly added data disk is clearing)
        // and late-attach promoted vdevs via `try_poll_late_attach()` before
        // returning `Live` so subsequent guest IO / shadow checks / SIGKILL
        // recovery see the complete live vdev set cleanly.
        if !read_only {
            let clear_deadline = std::time::Instant::now() + Duration::from_secs(30);
            loop {
                let _ = handle.try_poll_late_attach().unwrap_or_else(|e| {
                    panic!("try_poll_late_attach failed ({e:#}): {}", self.ctx())
                });
                let st = handle.status().unwrap();
                let any_clearing = st
                    .members
                    .iter()
                    .any(|m| m.role == MemberRole::Data && m.state == MemberState::Clearing);
                let expected_vdevs = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Data && m.state != MemberState::Clearing)
                    .count();
                if !any_clearing
                    && st.op(OpKind::Clear).is_none()
                    && handle.vdevs().len() == expected_vdevs
                {
                    break;
                }
                assert!(
                    std::time::Instant::now() < clear_deadline,
                    "timed out waiting for online clear + late-attach: status={st:?} vdevs={} ({})",
                    handle.vdevs().len(),
                    self.ctx()
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            new_dev_ids = handle
                .vdevs()
                .iter()
                .map(|v| (v.label.clone(), v.dev_id))
                .collect();
        }

        self.state = PoolState::Live(Box::new(LivePool {
            handle,
            _pool_lock: pool_lock,
            read_only,
            dev_ids: new_dev_ids,
        }));
    }

    /// Clean `down`: drains ublk, settles parity, shuts down coord, removes
    /// `ublk.json`, `meta.json`, symlinks, and releases `pool.lock`.
    fn stop_clean(&mut self) {
        let live = match std::mem::replace(&mut self.state, PoolState::Stopped) {
            PoolState::Live(l) => l,
            _ => panic!("stop_clean called when not Live: {}", self.ctx()),
        };
        live.handle
            .stop()
            .unwrap_or_else(|e| panic!("ArrayHandle::stop failed ({e:#}): {}", self.ctx()));
        remove_runtime_meta(&meta_json_path(&self.run_dir, self.pool_guid)).unwrap();
        drop(live._pool_lock);
        self.stats.clean_downs += 1;
    }

    /// Simulate `SIGKILL` of live worker: coordinator exits without settle,
    /// `MockUblkKernel` quiesces all live vdevs, `pool.lock` is released, and
    /// `ublk.json` / `meta.json` / symlinks remain on disk.
    fn sigkill(&mut self) {
        let live = match std::mem::replace(&mut self.state, PoolState::Stopped) {
            PoolState::Live(l) => l,
            _ => panic!("sigkill called when not Live: {}", self.ctx()),
        };
        let prev_dev_ids = live.dev_ids.clone();
        let prev_read_only = live.read_only;
        live.handle.simulate_sigkill_for_test();
        self.mock_kernel.sigkill_pool();
        drop(live._pool_lock);

        assert_eq!(
            self.mock_kernel.live_count(),
            0,
            "after SIGKILL no mock vdevs should remain Live: {}",
            self.ctx()
        );
        assert_eq!(
            self.mock_kernel.quiesced_count(),
            prev_dev_ids.len(),
            "after SIGKILL all vdevs must be Quiesced: {}",
            self.ctx()
        );
        assert!(
            ublk_json_path(&self.run_dir, self.pool_guid).exists(),
            "ublk.json must remain after SIGKILL: {}",
            self.ctx()
        );
        assert!(
            meta_json_path(&self.run_dir, self.pool_guid).exists(),
            "meta.json must remain after SIGKILL: {}",
            self.ctx()
        );

        self.state = PoolState::CrashedQuiesced(CrashedPool {
            prev_read_only,
            prev_dev_ids,
            fault: None,
            pool_name_at_crash: self.pool_name.clone(),
        });
        self.stats.sigkills += 1;
    }

    /// Run `down --force` (`cleanup_orphan_runtime_with_backend`) from
    /// `CrashedQuiesced`, optionally exercising a transient `EBUSY` deletion
    /// failure + retry first.
    fn force_down(&mut self, inject_del_busy_retry: bool) {
        let crashed = match std::mem::replace(&mut self.state, PoolState::Stopped) {
            PoolState::CrashedQuiesced(c) => c,
            _ => panic!("force_down called when not CrashedQuiesced: {}", self.ctx()),
        };
        let lock_path = pool_lock_path(&self.run_dir, self.pool_guid);
        let ublk_path = ublk_json_path(&self.run_dir, self.pool_guid);

        if inject_del_busy_retry
            && let Some((_, dev_id)) = crashed.prev_dev_ids.first()
            && self.mock_kernel.get(*dev_id).is_some()
        {
            self.mock_kernel.inject_fail_del_once(*dev_id, -libc::EBUSY);
            let lock = PoolLockGuard::acquire(&lock_path).unwrap();
            let err = cleanup_orphan_runtime_with_backend(
                &self.run_dir,
                self.pool_guid,
                &crashed.pool_name_at_crash,
                Some(&self.by_ferraid_dir),
                &lock,
                self.mock_kernel.as_ref(),
            )
            .expect_err("injected EBUSY del_dev must fail cleanup_orphan_runtime");
            assert!(
                ublk_path.exists(),
                "ublk.json must remain intact for retry on EBUSY ({err:#}): {}",
                self.ctx()
            );
            drop(lock);
            self.stats.force_down_del_retry += 1;
        }

        let lock = PoolLockGuard::acquire(&lock_path).unwrap();
        let cleaned = cleanup_orphan_runtime_with_backend(
            &self.run_dir,
            self.pool_guid,
            &crashed.pool_name_at_crash,
            Some(&self.by_ferraid_dir),
            &lock,
            self.mock_kernel.as_ref(),
        )
        .unwrap_or_else(|e| panic!("cleanup_orphan_runtime failed ({e:#}): {}", self.ctx()));
        assert!(
            cleaned.is_some(),
            "force_down expected ublk.json to exist: {}",
            self.ctx()
        );
        drop(lock);
        self.stats.force_downs += 1;
    }

    /// Assert universal invariants for the current state.
    fn assert_invariants(&mut self, check_exclusivity: bool) {
        match &self.state {
            PoolState::Live(live) => {
                // Invariant 4: Runtime-to-config agreement.
                let vdevs = live.handle.vdevs();
                assert_eq!(
                    self.mock_kernel.live_count(),
                    vdevs.len(),
                    "Invariant 4: mock live_count != handle.vdevs().len(): {}",
                    self.ctx()
                );
                assert_eq!(
                    self.mock_kernel.quiesced_count(),
                    0,
                    "Invariant 4: quiesced vdevs leaked while Live: {}",
                    self.ctx()
                );
                assert_eq!(
                    self.mock_kernel.total_device_count(),
                    vdevs.len(),
                    "Invariant 4: total mock vdev count mismatch while Live: {}",
                    self.ctx()
                );

                let st = live.handle.status().unwrap();
                assert_eq!(st.array_name, self.pool_name);
                assert_eq!(st.read_only, live.read_only);
                let data_members: BTreeMap<String, u64> = st
                    .members
                    .iter()
                    .filter(|m| m.role == MemberRole::Data && m.state != MemberState::Clearing)
                    .map(|m| (m.label(), m.size_bytes))
                    .collect();
                assert_eq!(
                    data_members.len(),
                    vdevs.len(),
                    "Invariant 4: data member count != live vdev count: {}",
                    self.ctx()
                );

                for v in vdevs {
                    let mdev = self.mock_kernel.get(v.dev_id).unwrap_or_else(|| {
                        panic!(
                            "Invariant 4: mock vdev {} missing: {}",
                            v.dev_id,
                            self.ctx()
                        )
                    });
                    assert_eq!(mdev.state, MockUblkDevState::Live);
                    assert_eq!(mdev.size_bytes, v.size_bytes);
                    assert_eq!(mdev.read_only, live.read_only);
                    assert_eq!(
                        data_members.get(&v.label).copied(),
                        Some(v.size_bytes),
                        "Invariant 4: vdev {} size/label disagrees with ArrayMeta: {}",
                        v.label,
                        self.ctx()
                    );

                    // udev_link_lookup agrees for both `ublkbN` and `/dev/ublkbN`.
                    let short = format!("ublkb{}", v.dev_id);
                    let full = format!("/dev/ublkb{}", v.dev_id);
                    assert_eq!(
                        udev_link_lookup(&short, &self.run_dir).unwrap(),
                        Some((self.pool_name.clone(), v.label.clone())),
                        "Invariant 4: udev_link_lookup({short}) mismatch: {}",
                        self.ctx()
                    );
                    assert_eq!(
                        udev_link_lookup(&full, &self.run_dir).unwrap(),
                        Some((self.pool_name.clone(), v.label.clone())),
                        "Invariant 4: udev_link_lookup({full}) mismatch: {}",
                        self.ctx()
                    );

                    // `by-ferraid/<pool>/<label>` symlink exists and points to `/dev/ublkb<dev_id>`.
                    let sym = self.by_ferraid_dir.join(&self.pool_name).join(&v.label);
                    let target = fs::read_link(&sym).unwrap_or_else(|e| {
                        panic!(
                            "Invariant 4: missing symlink {} ({e}): {}",
                            sym.display(),
                            self.ctx()
                        )
                    });
                    assert_eq!(
                        target,
                        PathBuf::from(&full),
                        "Invariant 4: symlink {} target mismatch: {}",
                        sym.display(),
                        self.ctx()
                    );
                }

                if check_exclusivity {
                    self.assert_offline_exclusivity(false);
                }
            }
            PoolState::CrashedQuiesced(_) => {
                assert_eq!(
                    self.mock_kernel.live_count(),
                    0,
                    "CrashedQuiesced must have 0 Live vdevs: {}",
                    self.ctx()
                );
                assert!(
                    ublk_json_path(&self.run_dir, self.pool_guid).exists(),
                    "CrashedQuiesced must keep ublk.json: {}",
                    self.ctx()
                );
                if check_exclusivity {
                    self.assert_offline_exclusivity(true);
                }
            }
            PoolState::Stopped => {
                // Invariant 3: Zero leaks on clean `down` / `down --force`.
                assert_eq!(
                    self.mock_kernel.live_count(),
                    0,
                    "Invariant 3: leaked live mock vdevs while Stopped: {:?} ({})",
                    self.mock_kernel.devices(),
                    self.ctx()
                );
                assert_eq!(
                    self.mock_kernel.quiesced_count(),
                    0,
                    "Invariant 3: leaked quiesced mock vdevs while Stopped: {:?} ({})",
                    self.mock_kernel.devices(),
                    self.ctx()
                );
                assert_eq!(
                    self.mock_kernel.total_device_count(),
                    0,
                    "Invariant 3: leaked mock vdevs while Stopped: {:?} ({})",
                    self.mock_kernel.devices(),
                    self.ctx()
                );
                if !self.stopped_corrupt_ublk {
                    assert!(
                        !ublk_json_path(&self.run_dir, self.pool_guid).exists(),
                        "Invariant 3: ublk.json leaked while Stopped: {}",
                        self.ctx()
                    );
                }
                assert!(
                    !meta_json_path(&self.run_dir, self.pool_guid).exists(),
                    "Invariant 3: meta.json leaked while Stopped: {}",
                    self.ctx()
                );
                let sym_entries: Vec<_> = fs::read_dir(&self.by_ferraid_dir)
                    .unwrap()
                    .flatten()
                    .collect();
                assert!(
                    sym_entries.is_empty(),
                    "Invariant 3: symlinks leaked while Stopped: {sym_entries:?} ({})",
                    self.ctx()
                );
                // `pool.lock` must be immediately acquirable.
                let lock = PoolLockGuard::acquire(&pool_lock_path(&self.run_dir, self.pool_guid))
                    .unwrap_or_else(|e| {
                        panic!(
                            "Invariant 3: pool.lock still held while Stopped ({e:#}): {}",
                            self.ctx()
                        )
                    });
                drop(lock);
            }
        }
    }

    /// Invariant 2: while `Live` OR `CrashedQuiesced`, every offline mutating
    /// command MUST fail closed with `ExitClass::Conflict` (exit 3) without
    /// altering config or runtime files.
    fn assert_offline_exclusivity(&mut self, require_cli_exit_error: bool) {
        let ublk_path = ublk_json_path(&self.run_dir, self.pool_guid);
        let meta_path = meta_json_path(&self.run_dir, self.pool_guid);
        let ublk_before = fs::read(&ublk_path).ok();
        let meta_before = fs::read(&meta_path).ok();
        let host_before = self.snapshot_host_config();

        let scan = self.scan();
        let spare = self._dir.path().join("excl_probe_spare.img");
        if !spare.exists() {
            make_sparse(&spare, DISK_LEN);
        }

        let check_conflict = |op: &str, err: anyhow::Error, ctx: &str| {
            let classified = classify_error(&err);
            assert_eq!(
                classified.exit_class,
                ExitClass::Conflict,
                "Invariant 2 ({op}): expected ExitClass::Conflict, got {classified:?} ({err:#}): {ctx}"
            );
            assert_eq!(
                classify_error_exit(&err),
                ExitClass::Conflict.code(),
                "Invariant 2 ({op}): expected exit code 3 ({err:#}): {ctx}"
            );
            if require_cli_exit_error {
                let cli = err.downcast_ref::<CliExitError>().unwrap_or_else(|| {
                    panic!(
                        "Invariant 2 ({op}): expected CliExitError in CrashedQuiesced, got {err:#}: {ctx}"
                    )
                });
                assert_eq!(cli.code, ExitClass::Conflict);
            } else {
                assert!(
                    err.downcast_ref::<PoolLockedError>().is_some()
                        || err.downcast_ref::<CliExitError>().is_some(),
                    "Invariant 2 ({op}): expected PoolLockedError or CliExitError while Live, got {err:#}: {ctx}"
                );
            }
        };

        let ctx = self.ctx();

        // 1. rename_pool_offline
        let err = rename_pool_offline(
            &self.pool_name,
            "blockedname",
            &scan,
            Some(self.host_dir.as_path()),
            Some(&self.run_dir),
        )
        .unwrap_err();
        check_conflict("rename_pool_offline", err, &ctx);

        // 2. recover_pool_offline
        let err = recover_pool_offline(
            &self.pool_name,
            &scan,
            false,
            Some(self.host_dir.as_path()),
            Some(&self.run_dir),
        )
        .unwrap_err();
        check_conflict("recover_pool_offline", err, &ctx);

        // 3. add_data_disks_with_options
        let err = add_data_disks_with_options(
            &self.pool_name,
            &scan,
            std::slice::from_ref(&spare),
            &AddOptions {
                host_config_dir: Some(self.host_dir.clone()),
                run_dir: Some(self.run_dir.clone()),
                ..Default::default()
            },
        )
        .err()
        .expect("add_data_disks_with_options must fail while Live/CrashedQuiesced");
        check_conflict("add_data_disks_with_options", err, &ctx);

        let some_parity = self.parity_labels()[0].clone();
        let some_data = self.data_labels()[0].clone();

        // 4. remove_disk_with_wipe
        let err = remove_disk_with_wipe(
            &self.pool_name,
            &scan,
            &some_parity,
            false,
            &RemoveOptions {
                host_config_dir: Some(self.host_dir.clone()),
                intent_log_dir: None,
                run_dir: Some(self.run_dir.clone()),
            },
        )
        .err()
        .expect("remove_disk_with_wipe must fail while Live/CrashedQuiesced");
        check_conflict("remove_disk_with_wipe", err, &ctx);

        // 5. rebind_disks
        let err = rebind_disks(
            &self.pool_name,
            &scan,
            &[(some_data, spare.clone())],
            Some(self.host_dir.as_path()),
            true,
            Some(&self.run_dir),
        )
        .unwrap_err();
        check_conflict("rebind_disks", err, &ctx);

        // 6. wipe_devices_for_pool (when any member carries on-disk P2 metadata)
        if self.placement != ConfigPlacement::Host {
            let p_dev = self.members.get(&some_parity).cloned().unwrap();
            let err = wipe_devices_for_pool(
                std::slice::from_ref(&p_dev),
                &self.pool_name,
                Some(self.host_dir.as_path()),
                Some(&self.run_dir),
            )
            .unwrap_err();
            check_conflict("wipe_devices_for_pool", err, &ctx);
        }

        // Verify zero alterations to config or runtime files.
        assert_eq!(
            fs::read(&ublk_path).ok(),
            ublk_before,
            "Invariant 2: ublk.json altered during refused offline ops: {ctx}"
        );
        assert_eq!(
            fs::read(&meta_path).ok(),
            meta_before,
            "Invariant 2: meta.json altered during refused offline ops: {ctx}"
        );
        assert_eq!(
            self.snapshot_host_config(),
            host_before,
            "Invariant 2: host config.img altered during refused offline ops: {ctx}"
        );

        if require_cli_exit_error {
            self.stats.exclusivity_checks_quiesced += 1;
        } else {
            self.stats.exclusivity_checks_live += 1;
        }
    }

    /// Invariant 6: verify every surviving data vdev matches its byte shadow.
    fn verify_all_shadows(&self) {
        let PoolState::Live(live) = &self.state else {
            panic!("verify_all_shadows requires Live state: {}", self.ctx());
        };
        let st = live.handle.status().unwrap();
        let failed = st
            .members
            .iter()
            .filter(|m| m.health == DiskHealth::Failed)
            .count();
        let n_parity = self.parity_labels().len();
        if failed > n_parity {
            return;
        }
        for v in live.handle.vdevs() {
            let DiskRef::Data(core_idx) = v.dref else {
                unreachable!("non-data vdev in ArrayHandle::vdevs");
            };
            let expected = self
                .shadows
                .get(&v.label)
                .unwrap_or_else(|| panic!("missing shadow for {}: {}", v.label, self.ctx()));
            let (rc, got) = read_vdev(live.handle.coord(), core_idx as usize, 0, expected.len());
            assert!(
                rc >= 0,
                "Invariant 6: read vdev {} ({}) failed with {rc}: {}",
                core_idx,
                v.label,
                self.ctx()
            );
            assert_eq!(
                got.as_deref(),
                Some(expected.as_slice()),
                "Invariant 6: shadow mismatch on {}: {}",
                v.label,
                self.ctx()
            );
        }
    }

    fn verify_parity_zero_mismatches(&mut self) {
        let PoolState::Live(live) = &self.state else {
            return;
        };
        let st = live.handle.status().unwrap();
        if st.state != ArrayState::Healthy || !st.ops.is_empty() {
            return;
        }
        live.handle.coord().settle().unwrap();
        if live.handle.coord().scrub_or_verify(true).is_ok() {
            let rep = wait_job_done(live.handle.coord(), OpKind::Verify);
            assert_eq!(
                rep.terminal,
                JobTerminalState::Succeeded,
                "Invariant 6: verify did not succeed: {rep:?} ({})",
                self.ctx()
            );
            if let JobOutcome::Verify { report } = &rep.outcome {
                assert_eq!(
                    report.mismatched_bytes,
                    0,
                    "Invariant 6: parity verify found {} mismatched bytes: {}",
                    report.mismatched_bytes,
                    self.ctx()
                );
            }
            self.stats.online_verifies += 1;
        }
    }

    fn step_live(&mut self, rng: &mut ChaCha8Rng) {
        let (read_only, n_vdevs, vdev_slots, failed_labels, rebuilding, n_parity) = {
            let PoolState::Live(live) = &self.state else {
                unreachable!()
            };
            let st = live.handle.status().unwrap();
            let vdev_slots: Vec<(usize, String)> = live
                .handle
                .vdevs()
                .iter()
                .map(|v| {
                    let DiskRef::Data(core_idx) = v.dref else {
                        unreachable!("non-data vdev in ArrayHandle::vdevs");
                    };
                    (core_idx as usize, v.label.clone())
                })
                .collect();
            let failed_labels: Vec<String> = st
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Failed)
                .map(|m| m.label())
                .collect();
            let rebuilding =
                st.op(OpKind::Rebuild).is_some() || st.op(OpKind::SyncParity).is_some();
            (
                live.read_only,
                vdev_slots.len(),
                vdev_slots,
                failed_labels,
                rebuilding,
                self.parity_labels().len(),
            )
        };

        let roll = rng.random_range(0..100u8);
        match roll {
            // Guest write (22%).
            0..=21 => {
                let (core_idx, lbl) = &vdev_slots[rng.random_range(0..n_vdevs)];
                let blk = rng.random_range(0..(SHADOW_LEN / BLOCK));
                let fill: u8 = rng.random();
                let off = (blk * BLOCK) as u64;
                let rc = {
                    let PoolState::Live(live) = &self.state else {
                        unreachable!()
                    };
                    write_vdev(live.handle.coord(), *core_idx, off, fill, BLOCK)
                };
                if read_only {
                    assert!(
                        rc < 0,
                        "write in read_only mode must fail, got {rc}: {}",
                        self.ctx()
                    );
                    self.stats.guest_ro_write_refusals += 1;
                } else if rc >= 0 {
                    self.shadows.get_mut(lbl).unwrap()[blk * BLOCK..(blk + 1) * BLOCK].fill(fill);
                    self.stats.guest_writes += 1;
                }
            }
            // Guest read + shadow verify (10%).
            22..=31 => {
                if !rebuilding && failed_labels.len() <= n_parity {
                    self.verify_all_shadows();
                    self.stats.guest_reads += 1;
                }
            }
            // Guest flush (4%).
            32..=35 => {
                let (core_idx, _) = vdev_slots[rng.random_range(0..n_vdevs)];
                let PoolState::Live(live) = &self.state else {
                    unreachable!()
                };
                let _ = flush_vdev(live.handle.coord(), core_idx);
                self.stats.guest_flushes += 1;
            }
            // Online fail one healthy disk (12%).
            36..=47 => {
                if !read_only && failed_labels.is_empty() && !rebuilding {
                    let parity_lbls = self.parity_labels();
                    let target = if rng.random_bool(0.5) {
                        parity_lbls[rng.random_range(0..parity_lbls.len())].clone()
                    } else {
                        vdev_slots[rng.random_range(0..n_vdevs)].1.clone()
                    };
                    let PoolState::Live(live) = &self.state else {
                        unreachable!()
                    };
                    live.handle
                        .fail(&target)
                        .unwrap_or_else(|e| panic!("fail {target} failed ({e:#}): {}", self.ctx()));
                    self.failed_members.insert(target.clone());
                    self.record(format!("fail({target})"));
                    self.stats.online_fails += 1;
                }
            }
            // Online replace or self-reattach a failed disk (18%).
            48..=65 => {
                if !read_only
                    && !rebuilding
                    && let Some(target) = failed_labels.first().cloned()
                {
                    let ublk_path = ublk_json_path(&self.run_dir, self.pool_guid);
                    let ublk_before: UblkRecoveryTable =
                        read_ublk_table(&ublk_path).unwrap().unwrap_or_else(|| {
                            panic!(
                                "missing v3 ublk.json before online replace/reattach: {}",
                                self.ctx()
                            )
                        });
                    if rng.random_bool(0.25) {
                        let PoolState::Live(live) = &self.state else {
                            unreachable!()
                        };
                        live.handle.reattach(&target).unwrap();
                        let rep = live.handle.wait_rebuild().unwrap();
                        assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                        self.failed_members.remove(&target);
                        self.record(format!("reattach({target})"));
                        self.stats.online_reattaches += 1;
                    } else {
                        let spare = self.next_disk_path("rep");
                        let old_path = self.members.get(&target).cloned().unwrap();
                        {
                            let PoolState::Live(live) = &self.state else {
                                unreachable!()
                            };
                            live.handle.replace(&target, &spare).unwrap();
                            let rep = live.handle.wait_rebuild().unwrap();
                            assert_eq!(rep.terminal, JobTerminalState::Succeeded);
                        }
                        self.members.insert(target.clone(), spare);
                        self.failed_members.remove(&target);
                        // Retired disk carries authenticated P2 when placement puts config on it.
                        let old_had_p2 = self.placement == ConfigPlacement::OnDisk;
                        if old_had_p2 {
                            self.retired_meta_disks.push(old_path);
                        }
                        self.record(format!("replace({target})"));
                        if target.starts_with("data-") {
                            self.stats.online_replaces_data += 1;
                        } else {
                            self.stats.online_replaces_parity += 1;
                        }
                    }
                    // Online replace/reattach keeps v3 ublk.json logical device
                    // bindings identical while centrally advancing `config_hash`
                    // as the member transitions Failed -> Active.
                    let ublk_after: UblkRecoveryTable =
                        read_ublk_table(&ublk_path).unwrap().unwrap_or_else(|| {
                            panic!(
                                "missing v3 ublk.json after online replace/reattach: {}",
                                self.ctx()
                            )
                        });
                    assert_eq!(
                        ublk_before.schema_version,
                        UBLK_TABLE_SCHEMA_VERSION,
                        "expected v3 ublk.json before online replace/reattach: {}",
                        self.ctx()
                    );
                    assert_eq!(
                        ublk_after.schema_version,
                        UBLK_TABLE_SCHEMA_VERSION,
                        "expected v3 ublk.json after online replace/reattach: {}",
                        self.ctx()
                    );
                    assert_eq!(
                        ublk_after.pool_guid,
                        ublk_before.pool_guid,
                        "online replace/reattach must not alter v3 ublk.json pool_guid: {}",
                        self.ctx()
                    );
                    assert_eq!(
                        ublk_after.recovery_reissue,
                        ublk_before.recovery_reissue,
                        "online replace/reattach must not alter v3 ublk.json recovery_reissue: {}",
                        self.ctx()
                    );
                    assert_eq!(
                        ublk_after.devices,
                        ublk_before.devices,
                        "online replace/reattach must not alter v3 ublk.json devices: {}",
                        self.ctx()
                    );
                    assert!(
                        ublk_after.config_hash.len() == 32
                            && ublk_after
                                .config_hash
                                .bytes()
                                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                        "v3 ublk.json config_hash must be 32 lowercase hex chars, got {:?}: {}",
                        ublk_after.config_hash,
                        self.ctx()
                    );
                    assert_ne!(
                        ublk_after.config_hash,
                        ublk_before.config_hash,
                        "online replace/reattach must advance v3 ublk.json config_hash on Failed -> Active transition: {}",
                        self.ctx()
                    );
                }
            }
            // Online parity verify when healthy (6%).
            66..=71 => {
                self.verify_parity_zero_mismatches();
            }
            // Simulated SIGKILL -> CrashedQuiesced (16%).
            72..=87 => {
                self.record("sigkill");
                self.sigkill();
            }
            // Clean `down` -> Stopped (12%).
            _ => {
                self.record("stop_clean");
                self.stop_clean();
            }
        }
    }

    fn step_crashed(&mut self, rng: &mut ChaCha8Rng) {
        let (prev_ro, prev_ids, has_fault) = {
            let PoolState::CrashedQuiesced(c) = &self.state else {
                unreachable!()
            };
            (c.prev_read_only, c.prev_dev_ids.clone(), c.fault.is_some())
        };

        let roll = rng.random_range(0..100u8);
        match roll {
            // Seamless restart (same read_only mode, untampered) or faulted restart (40%).
            0..=39 => {
                self.record(format!("restart(ro={prev_ro},fault={has_fault})"));
                self.boot(prev_ro, true);
            }
            // Flip read_only mode on restart -> triggers faulted recovery cleanup (14%).
            40..=53 => {
                let new_ro = !prev_ro;
                self.record(format!("restart_ro_flip({prev_ro}->{new_ro})"));
                self.boot(new_ro, true);
            }
            // Inject fault: drop one quiesced vdev out-of-band (10%).
            54..=63 => {
                if !has_fault && !prev_ids.is_empty() {
                    let pick = rng.random_range(0..prev_ids.len());
                    let dev_id = prev_ids[pick].1;
                    assert!(self.mock_kernel.drop_quiesced_device(dev_id));
                    if let PoolState::CrashedQuiesced(c) = &mut self.state {
                        c.fault = Some(CrashFault::DroppedQuiescedVdev(dev_id));
                    }
                    self.record(format!("fault_drop_quiesced({dev_id})"));
                    self.stats.fault_drop_quiesced += 1;
                } else {
                    self.record(format!("restart_after_fault(ro={prev_ro})"));
                    self.boot(prev_ro, true);
                }
            }
            // Inject fault: stale config_hash or semantically corrupt ublk.json
            // (keeps all dev_ids parseable so cleanup finds them) (12%).
            64..=75 => {
                if !has_fault {
                    let ublk_path = ublk_json_path(&self.run_dir, self.pool_guid);
                    let mut tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
                    let inject_stale_hash = match self
                        .stats
                        .fault_stale_config_hash
                        .cmp(&self.stats.fault_corrupt_ublk_semantic)
                    {
                        Ordering::Less => true,
                        Ordering::Greater => false,
                        Ordering::Equal => rng.random_bool(0.5),
                    };
                    if inject_stale_hash {
                        // Valid JSON & dev_ids with stale config_hash: valid
                        // for `down --force` cleanup, invalid for recovery.
                        tbl.config_hash = "de".repeat(16);
                        self.record("fault_stale_config_hash");
                        self.stats.fault_stale_config_hash += 1;
                    } else {
                        match rng.random_range(0..4u8) {
                            0 => {
                                tbl.schema_version = 99;
                                self.record("fault_corrupt_ublk_semantic(schema)");
                            }
                            1 => {
                                tbl.pool_guid = "ff".repeat(16);
                                self.record("fault_corrupt_ublk_semantic(pool_guid)");
                            }
                            2 => {
                                tbl.devices[0].size_bytes += 4096;
                                self.record("fault_corrupt_ublk_semantic(size)");
                            }
                            _ => {
                                tbl.devices[0].label = "data-99".into();
                                self.record("fault_corrupt_ublk_semantic(label)");
                            }
                        }
                        self.stats.fault_corrupt_ublk_semantic += 1;
                    }
                    write_ublk_table(&ublk_path, &tbl).unwrap();
                    if let PoolState::CrashedQuiesced(c) = &mut self.state {
                        c.fault = Some(CrashFault::CorruptUblkJsonSemantic);
                    }
                } else {
                    self.record(format!("restart_after_fault(ro={prev_ro})"));
                    self.boot(prev_ro, true);
                }
            }
            // Inject fault: fail UBLK_DEV_F_RECOVER_DEV on vdev 0 or mid-recovery vdev 1 (10%).
            76..=85 => {
                if !has_fault && !prev_ids.is_empty() {
                    let choose_mid = prev_ids.len() > 1
                        && match self
                            .stats
                            .fault_fail_recover_mid
                            .cmp(&self.stats.fault_fail_recover_first)
                        {
                            Ordering::Less => true,
                            Ordering::Greater => false,
                            Ordering::Equal => rng.random_bool(0.5),
                        };
                    let pick = if choose_mid {
                        self.stats.fault_fail_recover_mid += 1;
                        1
                    } else {
                        self.stats.fault_fail_recover_first += 1;
                        0
                    };
                    let dev_id = prev_ids[pick].1;
                    self.mock_kernel.inject_fail_recover_for(dev_id);
                    if let PoolState::CrashedQuiesced(c) = &mut self.state {
                        c.fault = Some(CrashFault::FailRecoverVdev(dev_id));
                    }
                    self.record(format!("fault_fail_recover(vdev={pick},id={dev_id})"));
                } else {
                    self.record(format!("restart_after_fault(ro={prev_ro})"));
                    self.boot(prev_ro, true);
                }
            }
            // `down --force` (with occasional EBUSY del_dev retry) -> Stopped (14%).
            _ => {
                let retry_busy = rng.random_bool(0.35);
                self.record(format!("force_down(busy_retry={retry_busy})"));
                self.force_down(retry_busy);
            }
        }
    }

    fn step_stopped(&mut self, rng: &mut ChaCha8Rng) {
        // If we injected syntax-corrupt ublk.json on the previous step, boot
        // now so the recovery fallback path executes immediately.
        if self.stopped_corrupt_ublk {
            self.record("boot_after_syntax_corrupt_ublk");
            self.boot(false, true);
            return;
        }

        let roll = rng.random_range(0..100u8);
        match roll {
            // Boot Live (R/W mostly, occasionally R/O) (34%).
            0..=33 => {
                let ro = rng.random_bool(0.2);
                self.record(format!("boot(ro={ro})"));
                self.boot(ro, true);
            }
            // Offline rename (`rename_pool_offline`) (14%).
            34..=47 => {
                self.rename_seq += 1;
                let new_name = format!("lcfuzz{}_r{}", self.seed & 0xffff, self.rename_seq);
                let scan = self.scan();
                let rep = rename_pool_offline(
                    &self.pool_name,
                    &new_name,
                    &scan,
                    Some(self.host_dir.as_path()),
                    Some(&self.run_dir),
                )
                .unwrap_or_else(|e| panic!("offline rename failed ({e:#}): {}", self.ctx()));
                assert_eq!(rep.new_name, new_name);
                self.pool_name = new_name;
                self.record(format!("offline_rename({})", self.pool_name));
                self.stats.offline_renames += 1;
            }
            // Offline recover (`recover_pool_offline`) (10%).
            48..=57 => {
                let scan = self.scan();
                let rep = recover_pool_offline(
                    &self.pool_name,
                    &scan,
                    false,
                    Some(self.host_dir.as_path()),
                    Some(&self.run_dir),
                )
                .unwrap_or_else(|e| panic!("offline recover failed ({e:#}): {}", self.ctx()));
                assert!(rep.new_seqno > rep.prev_seqno);
                self.record(format!("offline_recover(seq={})", rep.new_seqno));
                self.stats.offline_recovers += 1;
            }
            // Offline add data disk (`add_data_disks_with_options`) (12%).
            58..=69 => {
                let any_failed_data = self
                    .failed_members
                    .iter()
                    .any(|lbl| lbl.starts_with("data-"));
                if self.data_labels().len() < MAX_DATA_DISKS && !any_failed_data {
                    let new_disk = self.next_disk_path("add");
                    let scan = self.scan();
                    let rep = add_data_disks_with_options(
                        &self.pool_name,
                        &scan,
                        std::slice::from_ref(&new_disk),
                        &AddOptions {
                            data_init: DataInitMode::Fresh,
                            force: false,
                            host_config_dir: Some(self.host_dir.clone()),
                            intent_log_dir: None,
                            run_dir: Some(self.run_dir.clone()),
                            ..Default::default()
                        },
                    )
                    .unwrap_or_else(|e| panic!("offline add failed ({e:#}): {}", self.ctx()));
                    let added_lbl = rep.added[0].0.clone();
                    self.members.insert(added_lbl.clone(), new_disk);
                    self.shadows
                        .insert(added_lbl.clone(), vec![0u8; SHADOW_LEN]);
                    self.record(format!("offline_add({added_lbl})"));
                    self.stats.offline_adds += 1;
                } else if any_failed_data {
                    // Growing with a failed data member must fail closed cleanly.
                    let candidate = self.next_disk_path("add_refused");
                    let scan = self.scan();
                    let res = add_data_disks_with_options(
                        &self.pool_name,
                        &scan,
                        std::slice::from_ref(&candidate),
                        &AddOptions {
                            data_init: DataInitMode::Fresh,
                            force: false,
                            host_config_dir: Some(self.host_dir.clone()),
                            intent_log_dir: None,
                            run_dir: Some(self.run_dir.clone()),
                            ..Default::default()
                        },
                    );
                    assert!(
                        res.is_err(),
                        "offline add must refuse failed data member: {}",
                        self.ctx()
                    );
                } else {
                    self.record("boot(ro=false)");
                    self.boot(false, true);
                }
            }
            // Offline remove (`remove_disk_with_wipe`): remove a failed data disk
            // (when >= 2 data disks) or remove an extra parity disk (when P >= 2) (8%).
            70..=77 => {
                let failed_data = self
                    .failed_members
                    .iter()
                    .find(|lbl| lbl.starts_with("data-"))
                    .cloned();
                let parities = self.parity_labels();
                let removable_parity = if parities.len() >= 2 {
                    // Prefer removing a failed parity if one is failed, else the last parity.
                    parities
                        .iter()
                        .find(|p| self.failed_members.contains(*p))
                        .or_else(|| parities.last())
                        .cloned()
                } else {
                    None
                };
                let target_opt = if self.data_labels().len() >= 2 && failed_data.is_some() {
                    failed_data
                } else {
                    removable_parity
                };
                if let Some(target) = target_opt {
                    let scan = self.scan();
                    let wipe_now = rng.random_bool(0.5);
                    let rep = remove_disk_with_wipe(
                        &self.pool_name,
                        &scan,
                        &target,
                        wipe_now,
                        &RemoveOptions {
                            host_config_dir: Some(self.host_dir.clone()),
                            intent_log_dir: None,
                            run_dir: Some(self.run_dir.clone()),
                        },
                    )
                    .unwrap_or_else(|e| panic!("offline remove failed ({e:#}): {}", self.ctx()));
                    assert_eq!(rep.removed.label(), target);
                    let old_path = self.members.remove(&target).unwrap();
                    self.failed_members.remove(&target);
                    self.shadows.remove(&target);
                    let target_had_p2 = self.placement == ConfigPlacement::OnDisk;
                    if !wipe_now && target_had_p2 {
                        self.retired_meta_disks.push(old_path);
                    }
                    self.record(format!("offline_remove({target},wipe={wipe_now})"));
                    self.stats.offline_removes += 1;
                } else {
                    self.record("boot(ro=false)");
                    self.boot(false, true);
                }
            }
            // Offline rebind (`rebind_disks`) on !has_config data member (6%).
            78..=83 => {
                if self.placement == ConfigPlacement::Host {
                    let data_lbls = self.data_labels();
                    let target = data_lbls[rng.random_range(0..data_lbls.len())].clone();
                    let old_path = self.members.get(&target).cloned().unwrap();
                    let new_path = self.next_disk_path("rebind");
                    fs::copy(&old_path, &new_path).unwrap();
                    {
                        let f = OpenOptions::new()
                            .read(true)
                            .write(true)
                            .open(&new_path)
                            .unwrap();
                        let mut tbl = read_gpt_at(&f, DISK_LEN, 512, 1)
                            .unwrap()
                            .expect("data disk GPT");
                        assert_eq!(tbl.partitions.len(), 1);
                        tbl.partitions[0].part_uuid = generate_gpt_uuid().unwrap();
                        let new_disk_guid = generate_gpt_uuid().unwrap();
                        let parts = tbl.partitions;
                        write_gpt_layout(&f, DISK_LEN, 512, new_disk_guid, &parts).unwrap();
                    }
                    let scan = self.scan();
                    let rep = rebind_disks(
                        &self.pool_name,
                        &scan,
                        &[(target.clone(), new_path.clone())],
                        Some(self.host_dir.as_path()),
                        true,
                        Some(&self.run_dir),
                    )
                    .unwrap_or_else(|e| panic!("offline rebind failed ({e:#}): {}", self.ctx()));
                    assert_eq!(rep.rebound[0].0, target);
                    self.members.insert(target.clone(), new_path);
                    self.record(format!("offline_rebind({target})"));
                    self.stats.offline_rebinds += 1;
                } else {
                    self.record("boot(ro=false)");
                    self.boot(false, true);
                }
            }
            // Offline wipe (`wipe_devices_for_pool`) on a retired P2-bearing disk (10%).
            84..=93 => {
                if let Some(retired) = self.retired_meta_disks.pop() {
                    let rep = wipe_devices_for_pool(
                        std::slice::from_ref(&retired),
                        &self.pool_name,
                        Some(self.host_dir.as_path()),
                        Some(&self.run_dir),
                    )
                    .unwrap_or_else(|e| panic!("offline wipe failed ({e:#}): {}", self.ctx()));
                    assert_eq!(rep.pool_guid, self.pool_guid);
                    assert_eq!(rep.wiped_devices, vec![retired]);
                    self.record("offline_wipe(retired)");
                    self.stats.offline_wipes += 1;
                } else {
                    self.record("boot(ro=false)");
                    self.boot(false, true);
                }
            }
            // Inject syntax-corrupt `ublk.json` while Stopped -> next boot falls back cleanly (6%).
            _ => {
                let ublk_path = ublk_json_path(&self.run_dir, self.pool_guid);
                fs::create_dir_all(ublk_path.parent().unwrap()).unwrap();
                fs::write(&ublk_path, b"{ syntax-corrupt ublk.json").unwrap();
                self.stopped_corrupt_ublk = true;
                self.record("fault_corrupt_ublk_syntax");
                self.stats.fault_corrupt_ublk_syntax += 1;
            }
        }
    }

    fn run(mut self, rng: &mut ChaCha8Rng, ops: usize) -> LifecycleStats {
        // Start from Stopped -> initial Live boot.
        self.assert_invariants(false);
        self.record("initial_boot");
        self.boot(false, true);
        self.assert_invariants(true);

        for step in 0..ops {
            match &self.state {
                PoolState::Live(_) => self.step_live(rng),
                PoolState::CrashedQuiesced(_) => self.step_crashed(rng),
                PoolState::Stopped => self.step_stopped(rng),
            }
            let check_excl = step % 3 == 0 || matches!(self.state, PoolState::CrashedQuiesced(_));
            self.assert_invariants(check_excl);
        }

        // Final convergence: bring pool Live R/W, repair any failed member,
        // verify 100% shadow + 0 parity mismatches, clean down, verify 0 leaks.
        match &self.state {
            PoolState::Live(l) if l.read_only => {
                self.stop_clean();
                self.assert_invariants(false);
                self.boot(false, true);
            }
            PoolState::Live(_) => {}
            PoolState::CrashedQuiesced(_) => {
                self.boot(false, true);
            }
            PoolState::Stopped => {
                self.boot(false, true);
            }
        }
        self.assert_invariants(true);

        // Repair any failed member so final parity verify exercises full redundancy.
        let failed: Vec<String> = {
            let PoolState::Live(live) = &self.state else {
                unreachable!()
            };
            live.handle
                .status()
                .unwrap()
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Failed)
                .map(|m| m.label())
                .collect()
        };
        for target in failed {
            let spare = self.next_disk_path("final_rep");
            {
                let PoolState::Live(live) = &self.state else {
                    unreachable!()
                };
                live.handle.replace(&target, &spare).unwrap();
                let rep = live.handle.wait_rebuild().unwrap();
                assert_eq!(rep.terminal, JobTerminalState::Succeeded);
            }
            self.members.insert(target, spare);
        }

        self.verify_all_shadows();
        self.verify_parity_zero_mismatches();
        self.stop_clean();
        self.assert_invariants(false);

        // Final offline open check confirms host config & members agree cleanly.
        let lp = open_pool_in(&self.pool_name, &self.scan(), Some(&self.host_dir)).unwrap();
        assert_eq!(lp.meta.array_name, self.pool_name);
        assert_eq!(lp.meta.array_guid.as_guid(), self.pool_guid);

        self.stats
    }
}

#[test]
#[ignore = "slow simulation soak; run via just test or --profile test-opt -- --ignored"]
fn sim_pool_lifecycle_state_machine() {
    let (master, is_default_seed) =
        ferraid_core::test_seed::env_u64("FERRAID_TEST_SEED", DEFAULT_BASE_SEED);
    let n_seeds = seed_count();
    let mut totals = LifecycleStats::default();

    for i in 0..n_seeds {
        let seed = master.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let env = FuzzEnv::new(seed, &mut rng);
        let s = env.run(&mut rng, DEFAULT_OPS_PER_SEED);
        totals.merge(&s);
    }

    eprintln!(
        "sim_pool_lifecycle: seeds={n_seeds} ops_per_seed={DEFAULT_OPS_PER_SEED} master={master:#x}\n{totals:#?}"
    );

    if n_seeds >= DEFAULT_SEEDS {
        // Core non-vacuity holds on every seed sweep.
        assert!(totals.boots_fresh > 0, "expected fresh boots");
        assert!(totals.sigkills > 0, "expected sigkills");
        assert!(totals.guest_writes > 0 && totals.guest_reads > 0);
    }

    // Default `cargo test` enforces zero dead arms across all transitions and
    // fault branches; arbitrary `FERRAID_TEST_SEED` runs skip this canary to
    // avoid Poisson-tail false positives on ~5%-probability Markov arms while
    // still enforcing all 6 universal safety invariants on every step.
    if is_default_seed && n_seeds >= DEFAULT_SEEDS {
        assert!(
            totals.boots_seamless_recovery > 0,
            "expected seamless SIGKILL recoveries"
        );
        assert!(
            totals.boots_faulted_recovery > 0,
            "expected faulted recovery fallbacks"
        );
        assert!(totals.clean_downs > 0, "expected clean downs");
        assert!(totals.force_downs > 0, "expected force downs");
        assert!(
            totals.exclusivity_checks_live > 0 && totals.exclusivity_checks_quiesced > 0,
            "expected exclusivity checks in both Live and CrashedQuiesced"
        );
        assert!(totals.online_replaces_data > 0 && totals.online_replaces_parity > 0);
        assert!(totals.online_verifies > 0);
        assert!(totals.offline_renames > 0);
        assert!(totals.offline_recovers > 0);
        assert!(totals.offline_adds > 0);
        assert!(totals.offline_removes > 0);
        assert!(totals.offline_rebinds > 0);
        assert!(totals.offline_wipes > 0);
        assert!(totals.fault_drop_quiesced > 0);
        assert!(totals.fault_corrupt_ublk_semantic > 0);
        assert!(totals.fault_stale_config_hash > 0);
        assert!(totals.fault_corrupt_ublk_syntax > 0);
        assert!(totals.fault_fail_recover_first > 0);
        assert!(totals.fault_fail_recover_mid > 0);
        assert!(totals.fault_ro_flip > 0);
    }
}
