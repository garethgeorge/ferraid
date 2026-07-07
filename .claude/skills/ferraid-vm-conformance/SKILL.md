---
name: ferraid-vm-conformance
description: Use for anything involving the Lima VM tier of ferraid testing — running or writing root conformance tests, dm-flakey/dm-dust fault-injection tests, manual end-to-end smokes on real XFS, or detecting and cleaning up leaked ublk/dm/loop devices after failed runs.
---

# ferraid VM conformance tier

Conformance tests run the real daemon over real ublk devices and real XFS inside the Lima VM `ferraid` (Ubuntu 24.04, kernel 6.8.x, `ublk_drv` loaded). They prove the *plumbing*; the host-native simulator proves the *algebra* (see `docs/05-simulation-and-testing.md`). Jargon (vdev, granule, region, intent log) is defined in the glossary of the ferraid-onboarding skill.

## 1. VM basics

All host commands below run from the repo root. `just` recipes live in `justfile`.

| Task | Command (host, repo root) | Success criterion |
|---|---|---|
| Boot the VM | `just vm-start` | ends "READY"; first boot provisions Ubuntu + Rust, takes minutes |
| Check status | `limactl list` | row `ferraid  Running` |
| Interactive shell | `just vm-shell` | prompt inside the VM |
| One-off command | `limactl shell ferraid -- bash -lc '<cmd>'` | `bash -lc` gives the login env (cargo on PATH) |
| Stop / delete | `just vm-stop` / `just vm-delete` | delete wipes the VM disk (cold rebuild next boot) |

Expected `limactl list` row when healthy:

```
NAME       STATUS     SSH                CPUS    MEMORY    DISK     DIR
ferraid    Running    127.0.0.1:NNNNN    4       8GiB      40GiB    ~/.lima/ferraid
```

The VM mounts your home directory writable, so the repo is visible **at the same absolute path** inside the VM as on the host. Verify: `limactl shell ferraid -- bash -lc 'ls $(pwd)/justfile'` from the repo root prints the path. Confirm ublk support: `limactl shell ferraid -- bash -lc 'ls /dev/ublk-control'` prints `/dev/ublk-control`.

Root is needed only for ublk/dm/loop/mount operations — i.e. the conformance recipes. The justfile obtains it per recipe (quoted verbatim):

```
conformance *args:
    {{run}} 'cd {{justfile_directory()}} && sudo -E $(which cargo) test -p ferraid-test -- --ignored {{args}}'
```

`sudo -E` preserves the user's cargo env (`CARGO_HOME`, `RUSTUP_HOME`, `RUST_LOG`); `$(which cargo)` resolves the rustup-installed cargo, which is not on root's PATH. `just build` / `just test` / `just ci` run in the VM **without** root and skip all `#[ignore]`d conformance tests.

## 2. Conformance suite map

Every conformance test is `#[ignore]` and lives in `crates/ferraid-test/tests/`. `just conformance <filter>` passes `<filter>` as a libtest **test-function-name substring** — file names do not participate in matching. With **no filter, the entire ignored set runs, including the timing-dependent nightly `dm_` tests**.

| File | Test fns | Proves | Run with |
|---|---|---|---|
| `crates/ferraid-test/tests/ramdisk_conformance.rs` | `conformance_ext4_default`, `conformance_xfs_default`, `conformance_ext4_large_files` | ramdisk-backed ublk device: mkfs, mount, randomized workload, SHA-256 verify | `just conformance conformance_` — **a `ramdisk` filter matches nothing**; the fns are named `conformance_*` |
| `crates/ferraid-test/tests/passthrough_conformance.rs` | `passthrough_ext4_default`, `passthrough_xfs_default`, `passthrough_ext4_buffered`, `passthrough_durability_smoke` | 1:1 file-backed passthrough (O_DIRECT and page-cache paths); durability smoke proves guest FLUSH reaches the backing file | `just conformance passthrough` |
| `crates/ferraid-test/tests/array_conformance.rs` | `array_xfs_multidev`, `array_restart_reverify`, `array_eject_readable`, `array_unclean_restart_recovers` | full array lifecycle: concurrent 2-vdev XFS workloads; clean restart re-verifies (note: the FIRST start after create reports non-clean recovery — that is the initial parity sync, marked at create); ejected data disk mounts as plain XFS; real-daemon `kill -9` then restart reports non-clean recovery with intact data | `just conformance array` |
| `crates/ferraid-test/tests/degraded_scrub_conformance.rs` | `degraded_scrub_read_and_rebuild`, `degraded_scrub_adopts_backing_corruption` | admin-verb flows: fail → degraded reads reconstruct → replace → rebuild → scrub clean; silent backing-file corruption of a DATA disk is detected as inconsistency and ADOPTED — scrub rewrites parity to match the corrupt data, the data disk is never repaired (renamed/flipped from the pre-refactor `..._repairs_backing_corruption`) | `just conformance degraded_scrub` |
| `crates/ferraid-test/tests/pool_cli_conformance.rs` | `pool_cli_end_to_end` | M4: drives the real, pool-oriented `ferraidd` binary (not the in-process `ArrayRig`/`ArrayHandle` API) through `create`/offline `status` scan/child-daemon `start` (conventional socket resolved by pool name alone)/`status <pool>`/`add` refused while a daemon answers/`stop` | `just conformance pool_cli` |
| `crates/ferraid-test/tests/dm_faults_conformance.rs` | `dm_flakey_transient_eio`, `dm_dust_silent_bad_sectors`, `dm_fallback_random_corruption_scrub` | never-serve-wrong-data under dm-flakey EIO storms and bad sectors; the fallback test's random data-disk corruption is adopted (parity rewritten), not repaired; **nightly tier, timing-dependent** | `just conformance-faults` (= filter `dm_`) |

Success criterion for any run: every `test result:` line reads `ok. N passed; 0 failed`. libtest prints one summary per test binary, and the filter applies across all six, so most binaries report `0 tests` — that is fine. Example tail of a passing `just conformance array`:

```
running 4 tests
....
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 12 filtered out; finished in ...
```

`dm_dust_silent_bad_sectors` printing `SKIP ... dm-dust target unavailable` and still passing is expected on this VM (see §7).

Do not pass `--test-threads=1`: tests are written for the default parallel harness (kernel-allocated device ids, process-unique dm/loop names, RAII teardown).

## 3. Harness anatomy (`crates/ferraid-test/src/`)

- **`array_rig.rs` — `ArrayRig`**: builds a complete throwaway pool (always named `"rig"`) — sized backing files for data + parity disks, each stamped with a write-once identity anchor and a mirrored config document (no host config file of any kind) — in a `tempfile::TempDir` **under `/var/tmp`** (via `ferraid_test::scratch_base()`, base overridable with `FERRAID_TEST_TMPDIR` to another real-disk fs), formatted via `pool_create::format_pool`. Sizing: data backing = usable size + the fixed `DATA_META_BYTES` (64 MiB) tail reserve (`data_backing_len`); parity backing = parity cover + ~8 MiB tail-metadata headroom (`parity_backing_len`), and the rig pins `RIG_REGION_SIZE = 64 MiB` (the production default of 1 GiB is bigger than the test disks and would fail create with `DiskTooSmall`). `/var/tmp` and never `/tmp` because `/tmp` is tmpfs and **O_DIRECT fails on tmpfs**, breaking all ublk backing IO. The rig's `Drop` removes the whole scratch dir; backing files deliberately survive `ArrayHandle::stop` so one test can stop/restart the same array. Key API: `ArrayRig::create_mb(&[450, 400], 1)`, `rig.start() -> ArrayHandle` (in-process, via `array_target::start_array` over `rig.device_paths()` — equivalent to `ferraidd start rig --device ...`), `rig.data_backing(i)`, `rig.array_guid`, `rig.control_socket()` (for a *child-daemon* run's `--socket`; the in-process `start()` serves no RPC), `rig.make_spare(i)`.
- **`ArrayHandle`** (from `crates/ferraidd/src/array_target.rs`): `stop()` is the clean shutdown; `Drop` tears the ublk devices down regardless. Admin verbs for tests: `handle.status()`, `handle.fail(DiskRef::Data(1))`, `handle.replace(dref, &path)`, `handle.scrub()` — they round-trip through the coordinator mailbox exactly as the daemon's control RPC does.
- **`device.rs` — `DeviceProvider`**: `RamdiskProvider` / `PassthroughProvider` implement `with_device(closure)`; the device is created before the closure and **shut down after it on every path, including closure failure**.
- **`fs.rs` — `MountGuard`**: `fs::mkfs(dev, FsType::Xfs)`, `fs::mount(dev, dir) -> MountGuard` (unmounts on drop), `fs::mount_loop_ro(image, dir)` (the eject path: `mount -o loop,ro,norecovery`, loop device auto-allocated and auto-detached).
- **`workload.rs`**: `run_workload(mount, &WorkloadConfig)` writes seeded random files, syncs, verifies SHA-256; `verify_workload(mount, &same_config)` regenerates the identical byte stream from the seed and re-verifies **without rewriting** — use it after restart/eject/degraded to prove exact bytes survived.
- **`rig.make_spare(i)`**: fresh zeroed backing file the size of data disk `i`, inside the rig's scratch dir — the argument for `handle.replace`.

**The rule**: every acquired resource — mount, loop device, dm target, ublk device, child daemon process — must be released by a guard that also runs on panic (`MountGuard`, `LoopDev`/`DmDevice` in `dm_faults_conformance.rs`, `DaemonChild` in `array_conformance.rs`, `ArrayHandle`'s `Drop`). A leaked device breaks every subsequent test run. Declaration order matters: the array handle must drop **first** (releasing its fd on `/dev/mapper/...`), then the dm target, then the loop device, then the scratch dir — declare guards in the reverse of that order.

## 4. Recipe: write a new conformance test

1. Pick the template closest to your scenario:

   | Scenario | Copy from |
   |---|---|
   | Lifecycle / eject / kill-and-recover (incl. spawning the real `ferraidd` binary — see `ferraidd_binary()` for the locate-or-build-into-isolated-`CARGO_TARGET_DIR` trick, and `DaemonChild` for kill-safe child ownership) | `crates/ferraid-test/tests/array_conformance.rs` |
   | Admin-verb flows: fail / replace / rebuild / scrub | `crates/ferraid-test/tests/degraded_scrub_conformance.rs` |
   | Device-mapper fault targets (loop + dmsetup plumbing, `dm_target_available()` module-check SKIP pattern) | `crates/ferraid-test/tests/dm_faults_conformance.rs` |

2. Add the test fn to the matching `crates/ferraid-test/tests/*_conformance.rs` file, marked `#[test] #[ignore]`, first line `env_logger::try_init().ok();`.
3. **Naming rule**: prefix the fn with its suite token (`array_`, `degraded_scrub_`, `dm_`, ...) so a substring filter selects the suite. Timing-dependent tests (real-time up/down windows, sleeps, races) must use the `dm_` prefix — that is what routes them to `just conformance-faults` (nightly) instead of the CI-safe `just conformance <filter>` runs.
4. Build the array with `ArrayRig::create_mb(...)`: **≥ 400 MiB** for any disk you will `mkfs.xfs` (see §7), 64 MiB for disks exercised only with raw markers (fast rebuild/scrub).
5. Drive IO through `fs::` + `workload::`; for raw device markers copy `write_marker`/`read_dev`/`flush_bufs` from `degraded_scrub_conformance.rs` (`blockdev --flushbufs` before reading back, or you read stale page cache, not the array).
6. Hold every resource in a guard per §3; end the happy path with `handle.stop().expect("clean stop")`.
7. Run it: from the repo root, `just conformance <your_prefix>`. Success: `test result: ok. 1 passed`.
8. If the test proves a new invariant, add it to the suite table in `docs/05-simulation-and-testing.md` §5 (separate change; docs are the source of truth).

Minimal skeleton (verified against the current APIs in `crates/ferraid-test/src/`):

```rust
use ferraid_test::array_rig::ArrayRig;
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};

#[test]
#[ignore] // root + ublk_drv; run: just conformance mysuite
fn mysuite_writes_survive_restart() {
    env_logger::try_init().ok();
    let rig = ArrayRig::create_mb(&[450, 64], 1).expect("create rig"); // 450 MiB: gets XFS; 64 MiB: raw only
    let wl = WorkloadConfig { seed: 1, num_files: 20, min_file_size: 1, max_file_size: 128 * 1024 };
    {
        let handle = rig.start().expect("start");
        let dev0 = handle.vdevs()[0].bdev_path.clone();
        fs::mkfs(&dev0, FsType::Xfs).expect("mkfs");
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&dev0, md.path()).expect("mount"); // MountGuard: unmounts on panic too
        workload::run_workload(guard.path(), &wl).expect("workload");
        guard.unmount().expect("unmount");
        handle.stop().expect("clean stop"); // Drop would tear down ublk anyway
    }
    let handle = rig.start().expect("restart");
    assert!(handle.was_clean, "clean stop must recover clean");
    // ... verify_workload against the remounted vdev, then handle.stop() ...
}
```

## 5. Manual smoke

The full manual end-to-end script (daemon under a supervisor, day-2 verbs) is in the ferraid-daemon-change skill — do not duplicate it. Quick variant, inside the VM (`just vm-shell`), with `REPO` set to the repo's absolute path and `just build --release` done. There is no config file: `create`/`start` take a pool name plus `--data`/`--parity`/`--device` paths.

```sh
sudo mkdir -p /var/tmp/smoke && cd /var/tmp/smoke && sudo truncate -s 450M d0.img p0.img
sudo $REPO/target/release/ferraidd create smoke --data /var/tmp/smoke/d0.img --parity /var/tmp/smoke/p0.img --region-size 67108864   # region_size 64 MiB: the 1 GiB default fails create on 450M disks
sudo $REPO/target/release/ferraidd start smoke --device /var/tmp/smoke/d0.img --device /var/tmp/smoke/p0.img --socket /var/tmp/smoke/ctl.sock &   # note the printed "d0 -> /dev/ublkbN"; first start reports clean=false — the initial parity sync (create marks all regions dirty)
sudo mkfs.xfs /dev/ublkbN && sudo mkdir -p /mnt/smoke && sudo mount /dev/ublkbN /mnt/smoke && echo hi | sudo tee /mnt/smoke/f && sync && sudo umount /mnt/smoke
sudo $REPO/target/release/ferraidd status smoke --socket /var/tmp/smoke/ctl.sock && sudo $REPO/target/release/ferraidd stop smoke --socket /var/tmp/smoke/ctl.sock     # expect state healthy, then "stopped"
```

## 6. Cleanup and debugging

Run everything here **inside the VM**. Detect leaks after any failed/interrupted run:

```sh
ls /sys/block | grep ublkb     # leftover vdevs (no output = clean)
pgrep -a ferraidd              # daemons that own them
sudo dmsetup ls                # expect "No devices found"; leaks look like ferraid-flakey-*/ferraid-dust-*
losetup -a                     # expect empty; leaks point at deleted /var/tmp files
```

A live `/dev/ublkbN` always has an owning process. This project never sets `UBLK_F_USER_RECOVERY`, so **the kernel auto-deletes a ublk device when its owner dies** — killing the owner IS the cleanup (verified: device node gone within ~3 s of `kill -9`). Cleanup order: kill daemons first, then dm targets, then loop devices.

```sh
sudo kill <pid>                                  # SIGTERM = clean stop; kill -9 also fine, device auto-deletes
sudo dmsetup remove --retry <name>               # for each leaked ferraid-* target
sudo losetup -d /dev/loopN                       # for each leaked loop device
```

Orphaned ublk device with **no** owning process: this should not persist (no USER_RECOVERY); give teardown a few seconds. If a node truly lingers, the programmatic route is `UblkCtrl::new_simple(dev_id)?.kill_dev()` (`docs/03-libublk-and-io.md` §2) — no CLI wrapper ships with the repo. The sledgehammer is `sudo modprobe -r ublk_drv && sudo modprobe ublk_drv`, which only succeeds when `cat /sys/module/ublk_drv/refcnt` is `0`; with any device live it fails "in use" (observed refcnt 9 with 3 vdevs up), so kill all owners first. If even that is stuck: `just vm-stop && just vm-start` (host) — the definitive reset; arrays recover on next start.

Kernel logs: `sudo dmesg | tail -30` (plain `dmesg` is permission-denied in this VM).

| Symptom | Cause | Fix |
|---|---|---|
| `sudo dmesg` shows `XFS (ublkbN): Filesystem has been shut down due to log error` and mounted fs returns EIO | daemon behind the vdev was killed while the fs was mounted — **expected** (`docs/06-footguns-and-future-work.md` §1) | `umount` the dead mount; restart the daemon (it gets **new** device ids); remount the new node |
| Remount after `kill -9` + restart fails with duplicate-UUID error | the old lazily-unmounted XFS instance still holds the filesystem UUID until it fully dies — expected | `umount` the old mountpoint, wait a moment, mount the new `/dev/ublkbN` |
| Device create / backing IO fails EINVAL opening with O_DIRECT | backing file on tmpfs (`/tmp`) | put backing files under `/var/tmp` (real fs) |
| `dmsetup create` fails "busy", or `ferraid-flakey-*` names in `sudo dmsetup ls` | leaked dm target from a previous crashed run | `sudo dmsetup remove --retry <name>`, then detach its loop device |
| New run fails at device create; stray `/dev/ublkbN` with a live `ferraidd` you don't recognize | orphaned daemon from an earlier run (or someone's manual array — **check the config path in `pgrep -a ferraidd` before killing**) | kill the pid; node auto-deletes |
| `just conformance` seems to hang for minutes on first invocation | cold cargo build under `sudo -E` (separate artifacts) or first VM build | wait; subsequent runs are incremental |

## 7. Footguns

- **`mkfs.xfs` refuses filesystems < 300 MB** (`Filesystem must be larger than 300MB.`, verified with xfsprogs 6.6.0 in this VM). Size any disk that gets XFS at **≥ 400 MiB**; disks used only for raw markers can be 64 MiB.
- **First VM build is slow**: fresh registry + full workspace compile inside the VM. `just vm-delete` throws this cache away.
- **`sudo -E $(which cargo)`** in the conformance recipes is load-bearing: dropping `-E` or the `$(which ...)` breaks cargo resolution under root.
- **dm-dust is absent on this VM kernel** (6.8.0-124-generic; `modprobe dm-dust` → `FATAL: Module dm-dust not found`, verified — kernel/arch dependent). `dm_dust_silent_bad_sectors` printing SKIP and passing is correct; the bad-sector contract is carried by `dm_fallback_random_corruption_scrub`. dm-flakey IS available.
- **No-filter `just conformance` includes the nightly `dm_` tests.** For a CI-safe pass run the four filters from §2 individually.
- **`/var/tmp`, never `/tmp`** for anything a ublk device will read with O_DIRECT. Test rigs get this base from `ferraid_test::scratch_base()` (override via `FERRAID_TEST_TMPDIR`, real-disk fs only).
- After making a mess, always re-run the §6 detection block before the next test run — a leaked device fails every subsequent run in confusing ways.
