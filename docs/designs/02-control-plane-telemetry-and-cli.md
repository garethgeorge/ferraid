# Control Plane, Telemetry, CLI & WebUI Architecture

Design specification for ferraid's production process topology, privilege
boundaries, control-plane RPC protocol, pure/OS telemetry split, clean-break
`ferraid` CLI, and unprivileged `ferraid-web` bridge.

This document is part of a three-part architectural suite and cross-references:
- [01-zero-touch-metadata-and-config.md](01-zero-touch-metadata-and-config.md)
  (`MetadataMode::{ParityMeta, OffArray}`, `HostConfigStore`,
  `/var/lib/ferraid/pools/<pool_guid>/config.json`, `DataDiskIdentity`,
  `parity_epoch`, `intent_degraded`, and foreign pool import).
- [03-nonraid-compat-mode.md](03-nonraid-compat-mode.md)
  (`ParityScheme::NonraidPq`, sparse fixed slots, `ferraid nonraid` workflow,
  and mandatory read-only pre-flight verification).

---

## 1. Goals, Non-Goals, and Load-Bearing Invariants

### Goals

1. **Zero custom 24/7 root supervisor.** Active pools run as fault-isolated
   per-pool worker processes managed directly by `systemd` template units
   (`ferraid@<pool>.service`), with an identical in-process `--foreground`
   mode for local development, containers, and `ferraid-test`.
2. **Crash-resilient ublk serving.** Worker crashes (`SIGKILL`, OOM, panic,
   watchdog kill) quiesce `/dev/ublkbN` via `UBLK_F_USER_RECOVERY` so mounted
   filesystems survive worker restarts without `-EIO` shutdowns.
3. **Three-ring least-privilege trust model.** Kernel-verified `SO_PEERCRED` /
   `SO_PEERGROUPS` on every pool socket separates read-only monitoring from
   online pool administration and host-level disk mutations.
4. **Pure/OS telemetry split.** Full IOPS, byte throughput, write-amplification,
   intent-log, and latency visibility without introducing a single wall-clock
   call or `dyn Trait` into `ferraid-common`.
5. **API-first streaming & unified mutation guard.** One versioned NDJSON
   protocol with a two-step `ActionPlan -> Execute` commit guard serves the
   CLI, Prometheus, and a separate unprivileged `crates/ferraid-web` crate.
6. **Visually modern, ZFS-reminiscent hybrid CLI & live TUI.** Clean break
   from legacy `ferraidd` flags: two-word daily verbs for routine ops,
   explicit namespaces for topology/destructive actions, semantic ANSI styling
   (with strict `NO_COLOR`/non-TTY fallback), detailed one-shot statuses with
   exact IO/latency numbers, a live interactive `ferraid top` / `status -w`
   dashboard with real-time IO graphs, and uniform exit codes across human and
   `--json` output.

### Non-Goals

- No embedded HTTP server, TLS stack, or `tokio` runtime inside the root
  `ferraid` binary.
- No bespoke daemon supervisor reimplementing `systemd` restart policies,
  cgroups, boot ordering, or journald routing.
- No changes to the proven async ublk lifecycle internals in `ramdisk.rs`.

### Load-Bearing Invariants

- **Core purity:** `ferraid-common` has zero wall-clock reads, zero `spawn`,
  and zero `dyn Trait`. All telemetry adapters compose via monomorphized
  `BlockDev` wrappers.
- **Unbypassable exclusivity:** Every pool worker and offline admin verb holds
  kernel `flock(LOCK_EX | LOCK_NB)` on `pool.lock` and on every member disk fd
  (acquired in ascending `st_rdev` order). Alternate `--run-dir` paths or
  device aliases (`/dev/sda` vs `/dev/disk/by-id/...`) cannot bypass it.
- **Recovery before ublk resume:** Under `UBLK_F_USER_RECOVERY`, a restarted
  worker MUST finish dirty-region parity recovery before invoking
  `UBLK_CMD_END_USER_RECOVERY`.
- **Socket-unlink ordering:** `pool.sock` stays alive (answering `Ping` and
  streaming `StopPhase` frames while rejecting new mutations) until
  `ArrayHandle::stop()` finishes draining ublk queues, settling parity, and
  joining the coordinator thread.

---

## 2. Process Topology & Runtime Directory Convention

### 2.1 Why Per-Pool `systemd` Workers + Socket-Dir

| Property | Legacy foreground `ferraidd` | Monolithic multi-pool daemon | Custom 24/7 supervisor + workers | **Per-Pool `systemd` Workers + Socket-Dir (Selected)** |
|---|---|---|---|---|
| **Fault blast radius** | Pool-isolated | **Poor**: one panic/OOM kills all pools | Pool-isolated | **Optimal**: per-pool OS process, cgroup, and journal tag |
| **Extra 24/7 root daemon** | None | Yes (monolith) | Yes (custom supervisor) | **None** (`systemd` IS the supervisor) |
| **`UBLK_F_USER_RECOVERY`** | Not supported | Tears down all pools on restart | Custom backoff + respawn logic | **Native**: `Restart=on-failure` + `ublk.json` + `StartLimitBurst` |
| **Boot / `fstab` ordering** | Ad-hoc scripts | Single unit blocks all pools | Custom readiness bridge | **Native**: `ferraid@<pool>.service` (`Type=notify`, `Before=local-fs.target`) |
| **Multi-pool & WebUI discovery** | Fragile `--socket` guesses | Single socket | Single supervisor socket | **Clean**: `inotify` on `/run/ferraid/pools/` + `/var/lib/ferraid/pools/` |
| **Dev & `ferraid-test`** | Direct foreground | Requires daemon setup | Requires `--foreground` bypass | **Direct**: `ferraid up <pool> --foreground` runs the exact same `PoolService` |

One single binary (`ferraid`) implements all modes — eliminating binary version
skew between CLI, workers, and helpers:
- `ferraid serve <pool>` — `systemd` template unit entrypoint running
  `PoolService` (coordinator thread + `UringReactor` + per-vdev ublk threads +
  non-blocking `smol` IPC server).
- `ferraid up <pool> --foreground` — invokes the exact same `PoolService`
  in-process without `systemd` (used for local dev, non-systemd environments,
  and `ferraid-test`).

### 2.2 Standardized Runtime Directory Layout

Default base is `/run/ferraid` (overridable via `--run-dir` or
`FERRAID_RUN_DIR` for tests and non-root sandboxes):

```text
/run/ferraid/                         # 0755 root:root (tmpfiles.d / RuntimeDirectory=ferraid)
├── admin.sock                        # 0660 root:ferraid — OPTIONAL systemd-activated Ring-3 socket
└── pools/                            # 0755 root:root — watched via inotify by ferraid-web & CLI
    └── <pool_guid>/                  # 0755 root:root — canonical 64-char lowercase hex GUID
        ├── pool.sock                 # 0666 root:root — versioned NDJSON UDS; SO_PEERCRED/SO_PEERGROUPS gated
        ├── pool.lock                 # 0600 root:root — flock(LOCK_EX) held by live worker OR offline verb
        ├── meta.json                 # 0644 root:root — atomic runtime identity & liveness metadata
        └── ublk.json                 # 0600 root:root — atomic ublk dev_id table for UBLK_F_USER_RECOVERY
```

**Runtime file schemas & atomicity:**
- `meta.json` and `ublk.json` are always written atomically
  (`write(.tmp.<pid>) -> fsync -> rename -> fsync(dir)`):
  ```json
  // /run/ferraid/pools/<pool_guid>/meta.json
  {
    "pool_guid": "8f3a...c201",
    "pool_name": "tank",
    "pid": 4120,
    "boot_id": 1734087325001,
    "protocol_version": 2,
    "started_at_unix": 1734087325
  }
  ```
  ```json
  // /run/ferraid/pools/<pool_guid>/ublk.json
  {
    "schema_version": 1,
    "pool_guid": "8f3a...c201",
    "recovery_reissue": true,
    "devices": [
      { "member_guid": "11ab...0001", "name": "d0", "dev_id": 0, "size_bytes": 4000787030016 },
      { "member_guid": "11ab...0002", "name": "d1", "dev_id": 1, "size_bytes": 4000787030016 }
    ]
  }
  ```
- **Stale file reclamation:** A leftover `pool.sock` or `meta.json` after a
  hard crash is never blindly unlinked. A starting worker acquires `pool.lock`
  (`flock(LOCK_EX | LOCK_NB)`) first; because the kernel automatically releases
  `flock` on process death, holding `pool.lock` proves no live worker or
  offline verb owns the pool. As defense-in-depth, `pool.sock` is still probed
  (only `ECONNREFUSED` is reclaimed).
- **Stopped pool discovery:** Stopped local pools are discovered without root
  privileges by reading `/var/lib/ferraid/pools/<pool_guid>/config.json`
  (`0640 root:ferraid-mon`; see
  [01-zero-touch-metadata-and-config.md](01-zero-touch-metadata-and-config.md)).
  Combining `/run/ferraid/pools/*/meta.json` with `/var/lib/ferraid/pools/*/config.json`
  gives any Ring-1 client a complete view of both live and stopped pools.

### 2.3 `systemd` Template Unit (`ferraid@.service`)

`<pool>` in `ferraid@<pool>.service` accepts either the pool name (resolved
from `/var/lib/ferraid/pools/*/config.json` to its canonical `pool_guid`) or
the canonical `pool_guid` hex (recommended for `systemctl enable` so pool
renames never break unit enablement):

```ini
[Unit]
Description=Ferraid storage pool %i
Documentation=man:ferraid(8)
After=local-fs-pre.target systemd-udev-settle.service
Before=local-fs.target
StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
Type=notify
NotifyAccess=main
ExecStart=/usr/bin/ferraid serve %i
RuntimeDirectory=ferraid
RuntimeDirectoryPreserve=yes
Restart=on-failure
RestartSec=1s
WatchdogSec=30s
TimeoutStartSec=infinity
TimeoutStopSec=330s
KillMode=process
OOMScoreAdjust=-500

[Install]
WantedBy=multi-user.target
```

**`sd_notify` lifecycle invariants:**
1. Immediately after assembling the pool and binding `pool.sock`, the worker
   begins emitting `STATUS=recovering dirty regions (cursor/total)` and
   `WATCHDOG=1` keepalives — so `ferraid status` and `systemctl status` work
   during a multi-hour initial sync or crash recovery.
2. `READY=1` is sent **strictly after** recovery completes, ublk devices are
   attached/reattached, and `/dev/disk/by-ferraid/<pool>/<member>` symlinks
   exist. This guarantees `Before=local-fs.target` never races `mount(8)` on
   boot. `TimeoutStartSec=infinity` prevents `systemd` from killing a valid
   long-running recovery.
3. **Meaningful watchdog:** The `WATCHDOG=1` thread issues a lightweight
   liveness probe through the coordinator mailbox (every `WatchdogSec / 3 = 10s`)
   rather than blindly ticking. A wedged coordinator thread stops petting the
   watchdog, causing `systemd` to send `SIGABRT` and trigger clean
   `UBLK_F_USER_RECOVERY` restart.
4. `RuntimeDirectoryPreserve=yes` preserves `ublk.json` across
   `Restart=on-failure`. `TimeoutStopSec=330s` exceeds the coordinator's 300 s
   parity `SETTLE_TIMEOUT`.
5. Graceful `ferraid down` exits with status `0`, so `Restart=on-failure` does
   not respawn the worker.

### 2.4 Native `UBLK_F_USER_RECOVERY` Recovery Flow

Workers create data vdevs with
`UblkFlags::UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE` (falling back
to standard non-recovery mode only on kernels lacking `UBLK_F_USER_RECOVERY`,
recorded in `ublk.json` and warned in `status`).

`UBLK_F_USER_RECOVERY_REISSUE` is required for XFS survival: plain
`UBLK_F_USER_RECOVERY` fails in-flight blk-mq requests with `-EIO` at crash
time, causing XFS to shut down the filesystem immediately. With `_REISSUE`,
the kernel quiesces `/dev/ublkbN` and holds uncompleted guest IOs until the
restarted worker reattaches and reissues them. Because ferraid marks the
write-intent bitmap durable *before* any write hits a disk, reissuing unacked
guest writes after dirty-region parity recovery is safe and idempotent.

```mermaid
sequenceDiagram
    participant XFS as Mounted XFS (/dev/ublkbN)
    participant Kern as Linux ublk_drv
    participant Sysd as systemd
    participant W1 as ferraid serve (PID 4120)
    participant W2 as ferraid serve (PID 4891)

    W1->>Kern: Create ublk devs (USER_RECOVERY | REISSUE)
    W1->>W1: Atomic write ublk.json + create by-ferraid symlinks
    W1-->>Sysd: sd_notify(READY=1)
    XFS->>Kern: Active R/W IO
    Note over W1: Crash (SIGKILL / panic / watchdog)
    Kern->>Kern: /dev/ublkbN -> UBLK_S_DEV_QUIESCED (queues XFS IO)
    Kern->>Kern: Kernel auto-releases flock(pool.lock & member fds)
    Sysd->>W2: Restart=on-failure -> exec ferraid serve <pool>
    W2->>W2: Acquire pool.lock + member flocks (ascending st_rdev)
    W2->>Kern: Read ublk.json; verify each dev_id == UBLK_S_DEV_QUIESCED
    W2->>W2: Bind pool.sock; run dirty-region parity recovery FIRST
    W2->>Kern: UBLK_CMD_START_USER_RECOVERY (all vdevs)
    W2->>W2: Spawn queue threads + prep io_uring tag rings
    W2->>Kern: UBLK_CMD_END_USER_RECOVERY
    Kern->>W2: Reissue quiesced XFS IOs
    W2-->>Sysd: sd_notify(READY=1) + emit WorkerRecovered event
    W2->>XFS: Completions resume cleanly (0 EIO)
```

**Edge-case handling on restart:**
- **Stale / partial `ublk.json`:** If some recorded `dev_id`s are missing,
  not in `UBLK_S_DEV_QUIESCED`, or disagree on `size_bytes`, the worker deletes
  any orphaned quiesced ferraid devices via `UBLK_CMD_DEL_DEV`, removes stale
  `ublk.json`, and falls back to fresh vdev creation (logging a warning event).
- **Crash loop exhaustion:** If the worker crashes 5 times in 60 s, `systemd`'s
  `StartLimitBurst` marks `ferraid@<pool>.service` `failed`. Operators inspect
  via `journalctl -u ferraid@<pool>` or tear down stuck quiesced devices with
  `ferraid down <pool> --force` (which invokes `UBLK_CMD_DEL_DEV` on any
  quiesced `dev_id`s from `ublk.json` when no worker is running).

### 2.5 Stable Device Naming, `st_rdev` Mount Tracking & Phased `down`

#### Stable Symlinks (`/dev/disk/by-ferraid/<pool>/<member>`)
- Pool and member names are validated against `[A-Za-z0-9][A-Za-z0-9._-]{0,62}`
  (forbidding `/`, `..`, and whitespace).
- On vdev attach/reattach, the worker atomically creates
  `/dev/disk/by-ferraid/<pool>/<member> -> /dev/ublkbN` (symlink temp path +
  `rename`) and removes it on graceful `down` (leaving the symlink intact
  across crashes so `UBLK_F_USER_RECOVERY` reuses the exact `/dev/ublkbN`
  target).
- Online `pool rename` and `disk rename` atomically rotate the symlink
  directory/target without interrupting mounted filesystems.
- **Optional `udev` rule (`/usr/lib/udev/rules.d/90-ferraid.rules`):**
  ```udev
  ACTION=="add|change", SUBSYSTEM=="block", KERNEL=="ublkb*", \
    IMPORT{program}="/usr/bin/ferraid internal udev-link %k"
  ENV{ID_FERRAID_POOL}=="?*", ENV{ID_FERRAID_MEMBER}=="?*", \
    SYMLINK+="disk/by-ferraid/$env{ID_FERRAID_POOL}/$env{ID_FERRAID_MEMBER}"
  ```
  `ferraid internal udev-link <ublkbN>` inspects `/run/ferraid/pools/*/ublk.json`
  and `meta.json` (read-only, zero disk IO) and prints `ID_FERRAID_POOL=...`
  and `ID_FERRAID_MEMBER=...`, ensuring `udevadm trigger` preserves symlinks
  and exposes metadata to `lsblk` and `systemd` `.mount` units.

#### `st_rdev`-Matched `/proc/self/mountinfo` Tracking
Literal path comparison against `/proc/self/mounts` misses UUID/LABEL/symlink
mounts, bind mounts, and escaped mountpoint spaces. Replace it with `st_rdev`
matching against `/proc/self/mountinfo`:

1. Call `stat(vdev.bdev_path)` and extract `(major(st_rdev), minor(st_rdev))`.
2. Parse `/proc/self/mountinfo` line by line:
   - Field 3 (`maj:min`) matched strictly against `(major, minor)`.
   - Field 5: mountpoint, decoded with octal unescaping (`\040` -> `' '`,
     `\011` -> `'\t'`, `\012` -> `'\n'`, `\134` -> `'\\'`).
   - Field 6: comma-separated mount options — extract `ro` vs `rw`.
   - Locate the `-` separator token; field `+1` is `fstype`, field `+2` is
     mount source.
3. Collect **all** matching entries per vdev into `Vec<VdevMount>` so bind
   mounts and multi-mounts are reported completely.

#### Mount-Aware Phased `down`
1. Client sends `RpcRequest::Stop { force, timeout_ms }` over `pool.sock`
   (streaming connection).
2. Worker refreshes `mountinfo` for all attached vdevs. If any vdev has
   non-empty `mounts` and `!force`, worker replies immediately with
   `RpcResponse::Conflict(ConflictReason::MountedVdevs(mounts))` and keeps
   running; CLI prints the active mount table and exits `3`.
3. When unmounted (or `force == true`), worker marks `stopping = true`
   (rejecting further mutating RPCs) and streams `StreamFrame::StopPhase`
   updates while keeping `pool.sock` open:
   - `DrainingUblk`: stop ublk queues and issue `UBLK_CMD_DEL_DEV`
   - `SettlingParity`: flush dirty intent regions & sync clean flag
   - `SyncingMetadata`: flush config mirror & off-array files
   - `RemovingLinks`: unlink `/dev/disk/by-ferraid/<pool>/*` and `ublk.json`
   - `Complete`: `ArrayHandle::stop()` returned cleanly
4. Worker sends `StreamFrame::Done { exit_code: 0 }`, shuts down the IPC
   reactor, unlinks `pool.sock` and `meta.json`, releases `flock`s, and exits
   `0`.

#### Unbypassable Exclusivity (`flock` Ordering)
- Every opener (`serve`, `up --foreground`, `pool create`, `pool import`,
  `disk add/remove/wipe`, `nonraid import/convert`) opens each target member
  block device and acquires `flock(fd, LOCK_EX | LOCK_NB)`.
- **Deadlock-free lock order:**
  1. `pool.lock` (if pool directory exists) — `flock(LOCK_EX | LOCK_NB)`
  2. Target member device fds sorted strictly ascending by `stat(fd).st_rdev`
     — `flock(LOCK_EX | LOCK_NB)`
- If any lock returns `EWOULDBLOCK`, release all acquired fds immediately and
  return `ConflictReason::PoolLocked` (CLI exit `3` / HTTP `409`).
- Member disk pre-flight also checks `mountinfo`, `/sys/block/.../holders`,
  and foreign signatures as defined in
  [01-zero-touch-metadata-and-config.md](01-zero-touch-metadata-and-config.md).

---

## 3. Security Model: 3 Privilege Rings & `SO_PEERCRED`

Linux groups separate operational authority cleanly without introducing a
monolithic root daemon:
- `root` (UID 0): full host & storage administration.
- `ferraid` (GID): online pool administration (and optional Ring-3 admin
  helper if explicitly enabled).
- `ferraid-mon` (GID): strictly read-only observability across live and
  stopped pools.

| Ring | Capabilities | Transport / Data Source | Kernel Authorization |
|---|---|---|---|
| **Ring 1: Read-Only Observability** | `status`, `events`, `subscribe`, Prometheus `/metrics`, stopped-pool inspection | Live: `/run/ferraid/pools/<guid>/pool.sock`<br>Stopped: `/var/lib/ferraid/pools/*/config.json` (`0640 root:ferraid-mon`) | `SO_PEERCRED` + `SO_PEERGROUPS`: `uid == 0 \|\| gid ∈ {ferraid, ferraid-mon}` |
| **Ring 2: Online Pool Mutations** | `scrub`, `verify`, `cancel`/`pause`/`resume`, `disk fail`/`replace`/`reattach`/`rename`, `pool rename`, `down` | Directly on `/run/ferraid/pools/<guid>/pool.sock` — **zero extra daemon** | `SO_PEERCRED` + `SO_PEERGROUPS`: `uid == 0 \|\| gid == ferraid` |
| **Ring 3: Stopped-Pool & Host Disk Admin** | `pool create`/`import`/`recover`, `up`, offline `disk add`/`remove`/`wipe`/`rebind`, `nonraid import`/`convert`, raw block/GPT foreign-pool scan | **CLI:** direct execution as `root`/`sudo` (`up` calls `systemctl start ferraid@<pool>.service`)<br>**WebUI (optional):** socket-activated `/run/ferraid/admin.sock` | CLI: UID 0<br>`admin.sock`: `0660 root:ferraid` + `SO_PEERCRED`/`SO_PEERGROUPS` |

### 3.1 `SO_PEERCRED` + `SO_PEERGROUPS` Enforcement on `pool.sock`

Because a user in supplementary group `ferraid` or `ferraid-mon` typically has
a distinct primary GID, checking `ucred.gid` alone is insufficient, and reading
`/proc/<pid>/status` introduces a PID-reuse TOCTOU race. Every Linux kernel
supporting `ublk_drv` (6.0+) supports `SO_PEERGROUPS` (added in Linux 4.13),
which returns the exact supplementary GID list snapshotted by the kernel at
`connect(2)` time:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerRole {
    ReadOnly,
    Admin,
}

#[derive(Debug, Clone, Copy)]
pub struct PeerAuth {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
    pub role: PeerRole,
}
```

On every `accept()` on `pool.sock` — **before reading a single byte**:
1. Query `getsockopt(fd, SOL_SOCKET, SO_PEERCRED)` -> `(pid, uid, gid)`.
2. Query `getsockopt(fd, SOL_SOCKET, SO_PEERGROUPS)` -> supplementary GIDs.
3. Classify:
   - `uid == 0` OR `ferraid_gid` in `{gid} ∪ peer_groups` -> `PeerRole::Admin`
   - else `ferraid_mon_gid` in `{gid} ∪ peer_groups` -> `PeerRole::ReadOnly`
   - else -> send `RpcResponse::Error { code: PermissionDenied, .. }`, audit
     log `(pid, uid, gid)`, and close fd immediately.

`pool.sock` uses mode `0666` inside `/run/ferraid/pools/<guid>/` (or ACL
`g:ferraid:rw,g:ferraid-mon:rw,o::---` where ACLs are enabled) so both groups
can reach `connect(2)` and be authenticated atomically by the kernel peer
credentials. Users in `ferraid` are also added to `ferraid-mon` (or ACL-granted
read) so they can inspect stopped `/var/lib/ferraid/pools/*/config.json` files
(`0640 root:ferraid-mon`).

### 3.2 Optional Stateless Socket-Activated Ring-3 Helper (`ferraid-admin.socket`)

CLI administrators never need `ferraid-admin.socket` — they run Ring-3 commands
directly under `sudo` / `root`. For deployments enabling unprivileged
`ferraid-web` to perform Ring-3 mutations (creating pools, importing foreign
pools, starting stopped pools, adding/wiping disks), ferraid ships an
**optional, disabled-by-default** `systemd` socket-activated helper:

```ini
# /usr/lib/systemd/system/ferraid-admin.socket
[Unit]
Description=Ferraid on-demand Ring-3 administration socket

[Socket]
ListenStream=/run/ferraid/admin.sock
SocketUser=root
SocketGroup=ferraid
SocketMode=0660
Accept=no

[Install]
WantedBy=sockets.target
```

```ini
# /usr/lib/systemd/system/ferraid-admin.service
[Unit]
Description=Ferraid stateless Ring-3 admin helper
Requires=ferraid-admin.socket

[Service]
Type=simple
ExecStart=/usr/bin/ferraid internal admin-helper --idle-timeout 30s
```

**Properties:**
- **Zero persistent footprint:** Spawns only when a `ferraid`-group client
  connects to `/run/ferraid/admin.sock` and exits automatically after 30 s with
  no active connections or in-flight plans.
- **Identical protocol:** Speaks the exact same versioned NDJSON +
  `Plan -> Execute` wire protocol as `pool.sock`.
- **Pool start handoff:** `StartPool` validates the pool and starts
  `ferraid@<pool_guid>.service` via systemd D-Bus / `systemctl start` — the
  admin helper never hosts ublk threads itself.
- **Hardened deployments:** Leaving `ferraid-admin.socket` disabled removes
  Ring-3 exposure from `ferraid-web` entirely while keeping full Ring-1
  monitoring and Ring-2 online operations working.

---

## 4. Control-Plane Wire Protocol & Unified Two-Step `Plan -> Execute` Guard

### 4.1 Non-Blocking Versioned NDJSON Transport

Replace the thread-per-connection blocking loop in `ipc.rs` with a single
non-blocking `smol` reactor thread inside each pool worker (reusing `smol`
already linked for ublk queue threads; zero `tokio` dependency):

- **Framing:** One UTF-8 JSON object per `\n`-terminated line. Hard frame cap
  of `1 MiB` (oversized lines immediately close with `InvalidRequest`).
- **Connection & backpressure limits:** Max `64` concurrent UDS clients per
  pool. Each `Subscribe` client has a bounded outbound queue (`CAP = 64`
  frames). If a subscriber falls behind, the server drops queued delta events
  and enqueues a single `StreamFrame::Lagged { skipped_events }` notice —
  ensuring a stalled client never blocks `Ping`, `Status`, or `Stop`.
- **Protocol versioning:**
  ```rust
  pub const PROTOCOL_VERSION: u32 = 2;

  #[derive(Debug, Clone, Serialize, Deserialize)]
  pub struct WireRequest {
      pub protocol_version: u32,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub id: Option<u64>,
      #[serde(flatten)]
      pub req: RpcRequest,
  }

  #[derive(Debug, Clone, Serialize, Deserialize)]
  pub struct WireResponse {
      pub protocol_version: u32,
      #[serde(default, skip_serializing_if = "Option::is_none")]
      pub id: Option<u64>,
      #[serde(flatten)]
      pub resp: RpcResponse,
  }
  ```
  Version mismatches immediately return `RpcResponse::Error { code:
  UnsupportedVersion, .. }` without attempting to deserialize unknown fields.

### 4.2 Core RPC Schema (`crates/ferraid-common/src/rpc.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RpcErrorCode {
    InvalidRequest,
    PermissionDenied,
    UnsupportedVersion,
    NotFound,
    AlreadyRunning,
    Conflict,
    InvalidState,
    IoError,
    Internal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobAction {
    Cancel,
    Pause,
    Resume,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopPhaseKind {
    DrainingUblk,
    SettlingParity,
    SyncingMetadata,
    RemovingLinks,
    Complete,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevMount {
    pub mountpoint: String,
    pub fstype: String,
    pub read_only: bool,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ConflictReason {
    MountedVdevs { vdevs: Vec<(String, Vec<VdevMount>)> },
    PoolLocked { holder_pid: Option<u32> },
    StalePlan { expected: String, current: String },
    PlanExpired,
    ForeignPoolNotImported { pool_guid: Guid },
    UnverifiedNonraidPool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RpcRequest {
    // --- Ring 1: ReadOnly (pool.sock) ---
    Ping,
    Status,
    Events {
        #[serde(default)]
        since_seq: Option<u64>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Subscribe {
        #[serde(default)]
        since_event_seq: Option<u64>,
        /// Compact high-frequency telemetry tick cadence in ms (recommended
        /// 500..=1000 ms; clamped to >= 250 ms). Powers real-time graphs in
        /// `ferraid top`, `ferraid status --watch`, and `ferraid-web` without
        /// resending static metadata every tick. None disables ticks.
        #[serde(default)]
        metrics_interval_ms: Option<u64>,
        /// Full `StatusInfo` resync cadence in ms (e.g. 5000..=10000 ms).
        /// Initial `Snapshot` is always sent on subscribe; topology/health/mount
        /// changes also emit an immediate `Snapshot`.
        #[serde(default)]
        status_interval_ms: Option<u64>,
    },

    // --- Ring 2: Online Admin (pool.sock) ---
    Scrub { verify_only: bool },
    JobControl { op: OpKind, action: JobAction },
    Stop { force: bool, timeout_ms: u64 },

    // --- Unified Two-Step Guard (Ring 2 on pool.sock, Ring 3 on admin.sock) ---
    Plan { action: PlanAction },
    Execute { plan_token: String, confirm: ConfirmFlags },

    // --- Ring 3: Host / Stopped-Pool Admin (admin.sock only) ---
    ScanSystem,
    StartPool {
        pool: String,
        allow_degraded: bool,
        read_only: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayLiveTotals {
    pub guest_read_iops: u64,
    pub guest_write_iops: u64,
    pub guest_read_bps: u64,
    pub guest_write_bps: u64,
    pub dev_read_iops: u64,
    pub dev_write_iops: u64,
    pub dev_read_bps: u64,
    pub dev_write_bps: u64,
    pub intent_writes_per_sec: u64,
    pub intent_bps: u64,
    /// Total physical-write / guest-write amplification scaled by 100:
    /// `((dev_write_bps + intent_bps) * 100) / guest_write_bps` (None when guest_write_bps == 0).
    pub write_amp_x100: Option<u32>,
    pub guest_p50_us: Option<u64>,
    pub guest_p99_us: Option<u64>,
    pub dev_p50_us: Option<u64>,
    pub dev_p99_us: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskTickSample {
    /// Index into `StatusInfo.status.members` (stable for a given `config_seqno`).
    pub member_idx: u16,
    pub inflight: u32,
    pub rates: DiskLiveRates,
    pub intent_writes_per_sec: u64,
    pub intent_p99_us: Option<u64>,
    pub read_errors: u64,
    pub write_errors: u64,
    pub intent_errors: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevTickSample {
    /// Index into `StatusInfo.vdevs`.
    pub vdev_idx: u16,
    pub guest_rates: DiskLiveRates,
}

/// Lightweight real-time telemetry frame (~1-2 KiB JSON) emitted at 500-1000 ms
/// cadence on `Subscribe` streams. Contains zero static strings (device paths,
/// GUIDs, mount tables), letting `ferraid top` and `ferraid-web` render smooth
/// real-time IO graphs and progress curves with minimal serialization overhead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsTick {
    pub uptime_ms: u64,
    pub config_seqno: u64,
    pub dirty_regions: u64,
    pub array_totals: ArrayLiveTotals,
    pub disks: Vec<DiskTickSample>,
    pub vdevs: Vec<VdevTickSample>,
    pub ops: Vec<OpProgress>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "frame", rename_all = "snake_case")]
pub enum StreamFrame {
    Snapshot(Box<StatusInfo>),
    MetricsTick(MetricsTick),
    Event(ArrayEvent),
    StopPhase { phase: StopPhaseKind, detail: String },
    Lagged { skipped_events: u64 },
    Done { exit_code: u8, message: Option<String> },
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RpcResponse {
    Pong,
    Status(StatusInfo),
    Events { events: Vec<ArrayEvent>, latest_seq: u64 },
    Plan(ActionPlan),
    Accepted { job: Option<OpKind> },
    Ok,
    SystemScan(SystemScanResult),
    Conflict(ConflictReason),
    Error { code: RpcErrorCode, message: String },
}
```

Streaming requests (`Subscribe` and `Stop`) switch the UDS connection from
single-reply mode into newline-delimited `StreamFrame` emission until
`StreamFrame::Done` or client disconnect. On `Subscribe`, the server emits one
initial `Snapshot` (establishing static member/vdev tables and `config_seqno`),
replays any missed `Event` frames since `since_event_seq`, and then streams
compact `MetricsTick` frames at `metrics_interval_ms` alongside immediate
`Event` frames and `Snapshot` updates whenever topology, health, or mounts
change. Both the interactive CLI TUI (`ferraid top` / `status --watch`) and
`ferraid-web` WebSocket/SSE charts consume this exact stream with zero
protocol duplication.

### 4.3 Unified Two-Step `ActionPlan` (`plan_token`) -> `Execute` Guard

Every destructive, geometry-changing, or potentially surprising action routes
through ONE shared pre-flight planner (used identically by direct CLI
execution, Ring-2 `pool.sock`, and Ring-3 `admin.sock`):

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanAction {
    // Ring 2 (online)
    PoolRename { new_name: String },
    DiskFail { disk: String },
    DiskReplace { disk: String, new_dev: String },
    DiskReattach { disk: String },
    DiskRename { disk: String, new_name: String },

    // Ring 3 (offline / host)
    PoolCreate(PoolCreateSpec),
    PoolImport { pool_or_guid: String, assume_clean: bool },
    PoolRecover { pool: String },
    DiskAdd { pool: String, devices: Vec<String>, zeroed_slot: Option<u32> },
    DiskRemove { pool: String, disk: String, wipe: bool },
    DiskWipe { devices: Vec<String> },
    DiskRebind { pool: String, disk: String, dev: String },
    NonraidImport(NonraidImportSpec),
    NonraidConvert { pool: String },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmFlags {
    pub adopt: bool,
    pub force: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_pool: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "impact", rename_all = "snake_case")]
pub enum PlanImpact {
    DestroysData { device: String, detail: String },
    ForeignSignature { device: String, signature: String },
    AdoptsExistingData { device: String, fstype: Option<String> },
    MountedVdev { vdev: String, mounts: Vec<VdevMount> },
    FullParityResync { bytes: u64 },
    DegradesRedundancy { remaining_fault_tolerance: u32 },
    SingleConfigCopyWarning { parity_count: usize },
    OneWayConversion { from: ParityScheme, to: ParityScheme },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionPlan {
    /// Hex SHA-256 over canonical action + target_fingerprint + config_seqno + nonce.
    pub plan_token: String,
    pub ttl_secs: u64,                 // default 120 s
    pub summary: String,
    pub target_fingerprint: String,
    pub impacts: Vec<PlanImpact>,
    pub required_confirmations: ConfirmFlags,
}
```

**Anti-TOCTOU Execution Protocol:**
1. **Phase 1 (`Plan`):** Read-only probe of target devices (`stat.st_rdev`,
   size, serial/WWN, `mountinfo`, `/sys/block/.../holders`, GPT/blkid/anchor
   signatures) and current pool `config_seqno`. Computes `target_fingerprint`
   (SHA-256 over sorted device identities + `config_seqno`), derives `impacts`
   and `required_confirmations`, caches the pending plan with `ttl_secs = 120`
   (capped at 32 pending plans per process), and returns `ActionPlan`.
2. **Phase 2 (`Execute`):** Re-acquires `pool.lock` + member `flock`s, re-probes
   devices and `config_seqno`, and verifies:
   - Plan exists and has not expired (`ConflictReason::PlanExpired`).
   - Freshly computed `target_fingerprint` matches the planned fingerprint
     bit-for-bit (`ConflictReason::StalePlan` -> CLI exit `3` / HTTP `409`).
   - Caller's `ConfirmFlags` satisfies every bit of `required_confirmations`
     (e.g., `--adopt` for populated data disks, `--force` for foreign
     signatures on parity targets, `--confirm-pool <name|guid>` for `disk wipe`).
3. **CLI & WebUI parity:**
   - CLI `--dry-run` stops after rendering `ActionPlan`.
   - Interactive CLI TTY prints `ActionPlan.impacts`, validates required flags
     (`--adopt`/`--force`/`--confirm-pool`), and prompts `Proceed? [y/N]`.
   - Non-interactive scripts pass `--yes` alongside any required safety flags.
   - WebUI renders `ActionPlan.impacts` verbatim in a confirmation modal and
     posts `plan_token` + checked confirmations to `POST /api/v1/execute`.

---

## 5. Telemetry & Observability: Pure Core vs. OS Wall-Clock Split

`ferraid-common` MUST stay 100% clock-free so `SimExecutor` remains strictly
deterministic and `ArrayCore<D, M>` avoids a `Clock` generic. Latency and
wall-clock rate telemetry attach strictly at the OS `BlockDev` composition
boundary in `ferraidd` (zero `dyn Trait`).

```text
  ublk queue thread (array_target.rs)
    │  records end-to-end guest IO latency in AtomicLatencyHist
    ▼
  ArrayCore<WindowedDev<MeteredUringDev>, IntentMeteredDev<WindowedDev<MeteredUringDev>>>
    ├── DataDiskManager / ManagedDisk ──► updates pure Cell<DiskMetrics> (guest_* & dev_*)
    ├── ParityDiskManager ──► ManagedDisk (dev_*) + IntentMeteredDev (intent_*)
    │                         both share Rc<Cell<DiskMetrics>>
    └── MeteredUringDev (ferraidd) ──► times UringDev::*.await with Instant::now()
                                       updates Rc<Cell<DevOsTelemetry>> by IoClass
```

### 5.1 Layer A — Pure Deterministic Core Metrics (`ferraid-common`)

All types below live in `crates/ferraid-common/src/disk/metrics.rs`, are
`Copy`, hold no clocks or heap allocations, and work identically inside
`ferraid-sim`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoOpKind {
    Read,
    Write,
    Flush,
    IntentRead,
    IntentWrite,
    IntentFlush,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDiskError {
    pub op: IoOpKind,
    pub offset: u64,
    /// Raw OS errno when available; None for DevError::Dead / InvalidRange.
    pub errno: Option<i32>,
    pub transient: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskMetrics {
    // Guest-level (attributed on data vdevs in ArrayCore::{read, write})
    pub guest_reads: u64,
    pub guest_writes: u64,
    pub guest_read_bytes: u64,
    pub guest_write_bytes: u64,
    pub degraded_reads: u64,
    pub reconstructed_granules: u64,

    // Device-level (attributed inside ManagedDisk::{read_at, write_at, flush})
    pub dev_reads: u64,
    pub dev_writes: u64,
    pub dev_read_bytes: u64,
    pub dev_write_bytes: u64,
    pub dev_flushes: u64,

    // Intent-level (attributed via ParityDiskManager's IntentMeteredDev<M>)
    pub intent_reads: u64,
    pub intent_writes: u64,
    pub intent_bytes: u64,
    pub intent_flushes: u64,

    // Live depth, failures, and error counters
    pub inflight: u32,
    pub failed: u64,
    pub read_errors: u64,
    pub write_errors: u64,
    pub transient_errors: u64,
    pub intent_errors: u64,
    pub last_error: Option<CoreDiskError>,
}
```

**Attribution contracts:**
- `ManagedDisk::{read_at, write_at, flush}` increment `inflight` on entry (with
  a RAII drop guard so cancellation cannot leak `inflight`), bump `dev_*`
  counters on issue/completion, and stamp `last_error` + `{read,write,transient}_errors`
  on any `Err`. This eliminates the legacy `0 / 0` blind spot on parity disks
  and lets `ferraid-sim` assert exact write-amplification budgets.
- `ParityDiskManager<D, M>` wraps `M` in a zero-cost `IntentMeteredDev<M>`
  adapter sharing `Rc<Cell<DiskMetrics>>` with its embedded `ManagedDisk<D>`.
  Every `IntentLog` read/write/flush automatically updates `intent_*` counters
  and records `IoOpKind::Intent*` errors.
- **`OffArray` vs `ParityMeta` intent failure policy:** In
  `MetadataMode::ParityMeta`, a fatal `IntentError::Dev` on the parity disk's
  own metadata partition marks that parity disk `Failed`. In
  `MetadataMode::OffArray`, a fatal `IntentError::Dev` on an off-array OS-disk
  file increments `intent_errors`, latches `intent_degraded = true` (forcing
  full-array parity resync on next crash), and emits `EventKind::IntentDegraded`
  **without** falsely failing a healthy parity HDD (cross-ref
  [01-zero-touch-metadata-and-config.md](01-zero-touch-metadata-and-config.md)).
- `ArrayStats` continues to sum per-member `DiskMetrics` on demand.

### 5.2 Layer B — OS Wall-Clock Latency & `MeteredUringDev` (`ferraidd`)

```rust
/// 16-bucket log2-microsecond latency histogram.
/// `idx = (63 - us.max(1).leading_zeros()).min(15)`:
///   - bucket 0:       < 2 us
///   - bucket i (1..15): [2^i, 2^(i+1)) us  (e.g. 9: 512..1024 us, 10: ~1..2 ms)
///   - bucket 15:      >= 32_768 us (>= 32.768 ms)
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyHist {
    pub buckets: [u64; 16],
    pub count: u64,
    pub sum_us: u64,
    pub max_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoClass {
    Data,
    Parity,
    Intent,
    Config,
}
```

- **Physical device timing (`metered_dev.rs`):** Coordinator replaces
  `type Dev = WindowedDev<UringDev>` with
  `type Dev = WindowedDev<MeteredUringDev>`. Each physical member disk owns one
  `Rc<Cell<DevOsTelemetry>>` holding `LatencyHist` per `(IoClass, op)` plus
  `last_error_at: Option<Instant>`. Clones tagged via
  `MeteredUringDev::with_class(IoClass::{Data, Parity, Intent, Config})` share
  the same cell, timing every real `UringDev` `.await` with `Instant::now()`.
- **Guest vdev timing (`array_target.rs`):** Each ublk queue thread owns a
  lock-free `AtomicLatencyHist` (`[AtomicU64; 16]`) timing every `vd_io_task`
  request end-to-end (from `get_iod` until ublk completion submission).
  Separating guest vdev p99 from physical disk p99 immediately reveals whether
  tail latency originates in drive hardware or in coordinator queueing /
  stripe-lock / RMW contention.

### 5.3 Layer C — Monotonic Counters, 1 s `LiveRates` & `MetricsTick` Cadence

- **Monotonic truth:** `StatusInfo` ALWAYS ships raw monotonic `DiskMetrics`
  and cumulative `LatencyHist` buckets so Prometheus `rate()` /
  `histogram_quantile()` and WebUI time-series charts never miss data between
  scrapes.
- **Adaptive worker tick (`500 ms` active / `1000 ms` idle):** The coordinator
  background ticker runs at `1000 ms` normally (computing 1 s rolling
  `DiskLiveRates` and `ArrayLiveTotals`, while dwell idle-clear continues on
  `DWELL_MS = 10_000`). Whenever one or more `Subscribe` clients request
  `metrics_interval_ms < 1000` (e.g., `500 ms` for `ferraid top` or an open
  WebUI dashboard), the ticker steps up to `500 ms` and drops back to `1000 ms`
  automatically once those subscribers disconnect.
- **Instant rolling snapshot:** On each tick, the worker diffs the previous
  snapshot's counters and `LatencyHist` buckets to compute:
  ```rust
  #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
  pub struct DiskLiveRates {
      pub read_iops: u64,
      pub write_iops: u64,
      pub read_bps: u64,
      pub write_bps: u64,
      pub read_p50_us: Option<u64>,
      pub read_p99_us: Option<u64>,
      pub write_p50_us: Option<u64>,
      pub write_p99_us: Option<u64>,
  }
  ```
  as well as aggregate `ArrayLiveTotals` (guest vs. physical IOPS/bandwidth,
  intent-log rate, and live write-amplification `write_amp_x100`). One-shot
  `ferraid status` renders live IOPS, bandwidth, write-amplification, and
  p50/p99 latency immediately without sleeping, while `MetricsTick` feeds the
  same numbers directly into real-time TUI and WebUI graphs.

### 5.4 Live Background Jobs, Cancel/Pause & Persisted Rebuild Checkpoints

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    pub progress: Progress,
    pub clean_granules: u64,
    pub mismatched_granules: u64,
    pub mismatches: BoundedSample<u64>,
    pub aborted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveJobSnapshot {
    Recovery(RecoveryReport),
    Rebuild(RebuildReport),
    Scrub(ScrubReport),
    Verify(VerifyReport),
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowedRate {
    pub bytes_per_sec: u64,
    pub eta_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpProgress {
    pub snapshot: LiveJobSnapshot,
    pub elapsed_ms: u64,
    pub rate: WindowedRate, // 8-sample sliding window owned by worker
    pub paused: bool,
    pub cancellable: bool,
}
```

- **`BackgroundJob<S, O>` upgrade:** Preserves the existing two publication
  orderings (*acceptance before reply*; *outcome recorded before progress
  clears*) while publishing full `LiveJobSnapshot`s (surfacing live
  `repaired_parity`, `read_errors`, `mismatched_granules`, and
  `unrecoverable_granules`), computing the 8-sample `WindowedRate` + ETA once
  on the worker, and owning `CancelToken` (`Cell<bool>`) + `PauseToken`
  (`Cell<bool>`).
- **Cooperative `Cancel` / `Pause` / `Resume`:** Checked between `step()`
  batches (never holding a stripe lock while paused):
  - `Cancel` on `Scrub`/`Verify`: halts cleanly, records `aborted: true` in
    the summary, emits `JobFinished { aborted: true }`.
  - `Cancel` on `Rebuild`: rolls back `ReplacementMeta` via `ConfigMirror`,
    leaves the member `Failed`/`Absent`, releases the replacement fd, emits
    `JobFinished { aborted: true }`.
  - `Pause` parks the background driver task on a single `Cell<Option<Waker>>`
    until `Resume` or `Cancel` arrives.
- **Persisted rebuild cursor checkpoints:** `ReplacementMeta` in `ArrayMeta`
  carries `cursor_granule: u64` (cross-ref
  [01-zero-touch-metadata-and-config.md](01-zero-touch-metadata-and-config.md)).
  The rebuild driver flushes the target disk and commits a `cursor_granule`
  checkpoint every `1 GiB` written or `60 s` elapsed. On worker crash/restart
  (including `UBLK_F_USER_RECOVERY` or host reboot), assembly resumes the
  rebuild from `cursor_granule` instead of restarting from granule `0`.

### 5.5 Bounded `ArrayEvent` Ring (`CAP = 256`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity { Info, Warn, Error }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureReason { IoError, AdminFail, AbsentOnBoot, ConfigFailed }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    StateChanged { from: ArrayState, to: ArrayState },
    DiskFailed { disk: String, reason: FailureReason, error: Option<String> },
    FailurePersisted { disk: String, seqno: u64 },
    JobStarted { op: OpKind },
    JobPaused { op: OpKind },
    JobResumed { op: OpKind },
    JobFinished { op: OpKind, error: Option<String>, aborted: bool },
    ScrubRepaired { granule: u64 },
    VerifyMismatch { granule: u64 },
    IdleClearFailed { error: String },
    IntentDegraded { disk: String, detail: String },
    ConfigMirrorDegraded { detail: String },
    MountChanged { vdev: String, mounts: Vec<VdevMount> },
    WorkerRecovered { reattached_vdevs: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayEvent {
    pub seq: u64,
    pub boot_id: u64,
    pub timestamp_unix_ms: u64,
    pub uptime_ms: u64,
    pub severity: Severity,
    pub kind: EventKind,
}
```

`CoordState` keeps a `VecDeque<ArrayEvent>` capped at `256` entries and fans
every emitted event out to active `Subscribe` clients immediately.

### 5.6 Metadata Modes, Warnings & `nonraid-compat` Status Fields

`ArrayStatus` and `StatusInfo` are extended additively to surface every
operational state defined in Docs 01 and 03:

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum MetadataStatus {
    ParityMeta { placement: String, copies: usize }, // "tail_16m" | "head_960k"
    OffArray {
        meta_dir: String,
        config_copies: usize,
        backup_paths: Vec<String>,
    },
    LegacyTailAll { copies: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "warning", rename_all = "snake_case")]
pub enum PoolWarning {
    /// Emitted when OffArray mode with P >= 2 has only 1 config.json copy.
    SingleConfigCopy { parity_count: usize },
    /// Off-array intent log hit EIO; crash recovery will require full resync.
    IntentDegraded { disk: String, detail: String },
    /// Imported nonraid pool has not completed read-only parity verification.
    UnverifiedNonraidPool,
    /// Kernel lacks UBLK_F_USER_RECOVERY; crashes will drop mounted vdevs.
    UserRecoveryUnavailable,
    /// Pool uses retired v1 tail-all metadata layout.
    LegacyMetadataFormat,
}
```

Additional additive fields on `ArrayStatus` / `MemberStatus` / `StatusInfo`:
- `ArrayStatus`: `parity_scheme: ParityScheme` (`NativeXor`, `NativeRs`,
  `NonraidPq`), `metadata: MetadataStatus`, `intent_degraded: bool`,
  `warnings: Vec<PoolWarning>`, `last_verify: Option<VerifySummary>`.
- `MemberStatus`: `slot: Option<u32>` (populated for `NonraidPq`: `0` = P,
  `1..=28` = data, `29` = Q), `io_offset: u64`, `failure_reason:
  Option<FailureReason>`.
- `StatusInfo`: `pid: u32`, `boot_id: u64`, `array_totals: ArrayLiveTotals`,
  `disk_os: Vec<DiskOsSnapshot>` (per-member cumulative `LatencyHist`s +
  `DiskLiveRates` + `last_error_age_ms`, parallel to `status.members`),
  `vdevs: Vec<VdevStatus>` (`name`, `dev_id`, `bdev_path`, `symlink_path`,
  `size_bytes`, `mounts: Vec<VdevMount>`, `guest_lat: LatencyHist`,
  `guest_rates: DiskLiveRates`), and `recent_events: Vec<ArrayEvent>` (last 10
  events for zero-round-trip `status` rendering).

---

## 6. Isolated Unprivileged `crates/ferraid-web` Bridge

`crates/ferraid-web` is a standalone workspace crate and binary. Keeping HTTP,
WebSocket, SSE, TLS, `tokio`, `axum`, and auth libraries in a separate
unprivileged process protects the root ublk/io_uring data path from network
dependencies and attack surface.

### 6.1 Discovery, Aggregation & Privilege Isolation

- **Process sandboxing (`ferraid-web.service`):**
  - `User=ferraid-web`, `NoNewPrivileges=yes`, `PrivateDevices=yes`,
    `ProtectSystem=strict`, `ProtectHome=yes`, `CapabilityBoundingSet=`.
  - **Read-only appliance profile:** `Group=ferraid-mon`. Even full process
    compromise can only read `/var/lib/ferraid/pools/*/config.json` and call
    Ring-1 RPCs on `pool.sock`; all mutations are rejected by kernel
    `SO_PEERCRED` inside the workers.
  - **Admin profile:** `Group=ferraid`, `SupplementaryGroups=ferraid-mon`.
    Can execute Ring-2 online actions on `pool.sock`, and Ring-3 actions only
    if the host operator explicitly enabled `ferraid-admin.socket`.
- **`inotify` aggregation:**
  - Watches `/run/ferraid/pools/` and `/var/lib/ferraid/pools/` via `inotify`.
  - Maintains one persistent `Subscribe` UDS stream per live pool worker.
  - When a worker restarts via `UBLK_F_USER_RECOVERY`, `ferraid-web` detects
    the new `pool.sock` / `meta.json` (`boot_id` change), reconnects
    automatically, and forwards fresh frames to connected browser clients
    without closing their SSE/WebSocket streams.

### 6.2 HTTP, Streaming & Prometheus Endpoints

| Endpoint | Method | Ring | Description |
|---|---|---|---|
| `/api/v1/pools` | `GET` | 1 | Combined live (`StatusInfo` summary), stopped (`config.json`), and (if `admin.sock` enabled) foreign pool list |
| `/api/v1/pools/{guid}` | `GET` | 1 | Full live `StatusInfo` or offline `StoppedPoolInfo` |
| `/api/v1/pools/{guid}/events` | `GET` | 1 | Event ring query (`?since=SEQ&limit=N`) |
| `/api/v1/stream` | `GET` | 1 | Server-Sent Events (SSE) forwarding `StreamFrame` JSON (`Snapshot`, `MetricsTick`, `Event`; optional `?pool={guid}&interval_ms=500`) |
| `/api/v1/ws` | `GET` | 1 | Multiplexed WebSocket forwarding `StreamFrame` envelopes (`MetricsTick` drives browser real-time IO charts directly) |
| `/api/v1/plan` | `POST` | 2 / 3 | Routes `PlanAction` to target `pool.sock` (Ring 2) or `admin.sock` (Ring 3); returns `ActionPlan` (`200`) |
| `/api/v1/execute` | `POST` | 2 / 3 | Submits `{ target_pool, plan_token, confirm }`; returns `200`/`202`, `403` (ReadOnly), `409` (`ConflictReason`), or `422` (missing confirm flags) |
| `/metrics` | `GET` | 1 | OpenMetrics / Prometheus exposition built directly from monotonic counters & cumulative `LatencyHist`s |

**Prometheus metric families:**
- `ferraid_pool_info{pool,guid,scheme,meta_mode}` (gauge `1`)
- `ferraid_pool_state{pool,guid,state}` (gauge `0|1` per `ArrayState`)
- `ferraid_pool_dirty_regions{pool,guid}`, `ferraid_pool_intent_degraded{pool,guid}`,
  `ferraid_pool_config_copies{pool,guid}`
- `ferraid_disk_health{pool,disk,role,slot,health}` (gauge `0|1`)
- `ferraid_disk_io_ops_total{pool,disk,role,layer,op}` (`layer` ∈ `{guest, dev, intent}`)
- `ferraid_disk_io_bytes_total{pool,disk,role,layer,op}`
- `ferraid_disk_errors_total{pool,disk,role,kind}` (`kind` ∈ `{read, write, transient, intent}`)
- `ferraid_disk_io_latency_microseconds_{bucket,sum,count}{pool,disk,class,op,le}`
- `ferraid_vdev_guest_latency_microseconds_{bucket,sum,count}{pool,vdev,op,le}`
- `ferraid_job_progress_ratio{pool,op}`, `ferraid_job_rate_bytes_per_second{pool,op}`

**Network auth discipline:**
- Production binds `127.0.0.1:8443` by default, requiring bearer-token /
  session auth (with CSRF protection on `POST` routes) or trusted reverse-proxy
  OIDC headers.
- Local dev escape hatch: `ferraid-web --listen 127.0.0.1:8080 --run-dir
  /tmp/ferraid-$UID --dev-no-auth`. Binding any non-loopback address with
  `--dev-no-auth` is a hard startup error.

---

## 7. Clean-Break Hybrid `ferraid` CLI & Terminal Mockups

Clean break from the legacy `ferraidd` command tree: one binary named `ferraid`
with a ZFS-reminiscent hybrid grammar — short two-word top-level commands for
daily observability and lifecycle ops, explicit namespaces (`pool`, `disk`,
`nonraid`) for structural and destructive operations.

**Target resolution rules:**
- `<pool>` matches either exact pool name or a unique hex prefix of `pool_guid`
  (>= 4 hex chars); ambiguous prefixes fail with candidate listing.
- **Single-pool auto-selection:** Allowed ONLY on read-only / safe top-level
  verbs (`status`, `top`, `events`, `scrub`) when exactly one local pool exists.
  NEVER permitted on lifecycle or destructive verbs (`down`, `cancel`,
  `disk *`, `pool rename`, etc.).

### 7.1 Complete Command Surface

#### Daily Top-Level Verbs
| Command | Ring | Notes |
|---|---|---|
| `ferraid status [pool] [-w\|--watch] [--all] [--plain] [--color auto\|always\|never] [--json]` | 1 | Alias `st`. Auto-selects sole pool; `--all` (or omitting `[pool]` when >1 pools exist) shows live + stopped + discovered foreign pools. `-w` launches the live TUI dashboard on a TTY (or periodic plain updates when piped / `--plain`). |
| `ferraid top [pool] [--interval MS]` | 1 / 2 | Full-screen interactive live dashboard (real-time IO graphs, exact numbers, live job progress, per-disk drill-down, live events). Default `500 ms` `MetricsTick` cadence (`250..=5000 ms`). |
| `ferraid events [pool] [-f\|--follow] [--since SEQ] [--json]` | 1 | Prints bounded event ring; `-f` tails live `StreamFrame::Event` frames. |
| `ferraid up <pool> [--allow-degraded] [--read-only] [--foreground] [--run-dir DIR] [--device DEV...]` | 3 | Starts `ferraid@<pool>.service` and streams recovery until ready (or runs `PoolService` in-process with `--foreground`). Refuses unimported foreign pools and unverified `nonraid` R/W boots. |
| `ferraid down <pool> [--force] [--timeout SECS]` | 2 | Mount-aware phased stop. Exits `3` with mount table if mounted unless `--force`. Streams `StopPhase`. |
| `ferraid scrub [pool] [--verify-only] [--no-wait]` | 2 | Starts scrub (or read-only `Verify` with `--verify-only`); streams live progress unless `--no-wait`. |
| `ferraid cancel\|pause\|resume <pool> <scrub\|verify\|rebuild>` | 2 | Cooperative background job control via `JobControl`. |

#### Explicit Namespaces (All Mutations Use `Plan -> Execute`)
| Command | Ring | Notes |
|---|---|---|
| `ferraid pool list [--scan-dir DIR] [--all] [--json]` | 1 / 3 | Lists local live/stopped pools (`config.json` + `meta.json`); when run as root (or with `admin.sock`), also scans GPT `FERRAID_META_TYPE_GUID` partitions for foreign unimported pools. |
| `ferraid pool create <pool> --data DEV... --parity DEV... [--meta-mode parity-meta\|off-array] [--meta-dir DIR] [--config-backup PATH...] [--raw] [--adopt] [--dry-run] [--force] [--yes]` | 3 | Full pre-flight (`flock`, `mountinfo`, `holders`, signatures, GPT layout). `--adopt` required for populated data disks; `--force` for overwriting foreign parity signatures. |
| `ferraid pool import <pool-or-guid> [--scan-dir DIR] [--assume-clean] [--dry-run] [--yes]` | 3 | Explicit ZFS-style foreign pool import (Doc 01). Writes local `/var/lib/ferraid/pools/<guid>/config.json`; marks parity for resync/verify unless `--assume-clean`. |
| `ferraid pool rename <pool> <new-name> [--dry-run] [--yes]` | 2 / 3 | Updates `ArrayMeta`, `meta.json`, and `/dev/disk/by-ferraid/<new-name>/` symlinks. |
| `ferraid pool recover <pool> [--dry-run] [--yes]` | 3 | Offline 2PC `ConfigMirror` fork/roll-forward repair helper (Doc 01). |
| `ferraid disk fail <pool> <disk> [--dry-run] [--yes]` | 2 | Administratively fails member and persists config commit. |
| `ferraid disk replace <pool> <old> <new-dev> [--no-wait] [--dry-run] [--force] [--yes]` | 2 | Validates replacement device (`flock`, signatures), starts checkpointed rebuild, streams progress unless `--no-wait`. |
| `ferraid disk reattach <pool> <disk> [--no-wait] [--dry-run] [--yes]` | 2 | Self-replaces a temporarily dropped member onto its recorded device path. |
| `ferraid disk add <pool> --data DEV... [--zeroed --slot K] [--adopt] [--dry-run] [--force] [--yes]` | 3 | Offline-enforced (`pool.lock` + member `flock`). Previews resync cost (`--zeroed --slot K` skips full resync on sparse `nonraid-compat` pools; Doc 03). |
| `ferraid disk remove <pool> <disk> [--wipe] [--dry-run] [--force] [--yes]` | 3 | Offline-enforced shrink; `--wipe` cleans ferraid metadata on the removed disk. |
| `ferraid disk rename <pool> <disk> <new-name> [--dry-run] [--yes]` | 2 / 3 | Updates `MemberMeta.name` and `/dev/disk/by-ferraid/<pool>/<new-name>` symlink. |
| `ferraid disk wipe <dev>... --confirm-pool <pool-or-guid> [--dry-run] [--yes]` | 3 | Safely erases ferraid metadata partition/anchor after proving `flock` and stopped pool state. |
| `ferraid disk rebind <pool> <disk> <dev> [--dry-run] [--yes]` | 3 | Rebinds a `--raw` / HBA-swapped data disk identity in `ArrayMeta` (Doc 01). |
| `ferraid nonraid import <pool> (--super PATH \| --from-nmdctl \| --slot K=DEV...) [--meta-dir DIR] [--config-backup PATH...] [--dry-run] [--yes]` | 3 | Zero-touch `OffArray` import into unverified state (Doc 03). |
| `ferraid nonraid verify <pool> [--sample N] [--no-wait]` | 2 / 3 | Mandatory read-only P+Q verification before R/W mount (Doc 03). |
| `ferraid nonraid convert <pool> --to-native [--dry-run] [--force] [--yes]` | 3 | Explicit one-way migration from `NonraidPq` / `OffArray` to native `ParityMeta` (Doc 03). |

#### Systemd & Internal Entrypoints
- `ferraid serve <pool> [--run-dir DIR] [--allow-degraded] [--read-only]` —
  `ferraid@.service` worker entrypoint.
- `ferraid internal admin-helper [--idle-timeout SECS]` *(hidden)* —
  `ferraid-admin.service` entrypoint.
- `ferraid internal udev-link <devname>` *(hidden)* — `90-ferraid.rules` helper.

### 7.2 Unified Exit Codes

Honored identically in both human-formatted and `--json` output modes:

| Code | Meaning | Trigger Conditions |
|---|---|---|
| **`0`** | OK / Healthy | Command succeeded; for `status`, pool(s) `healthy`, zero failed members, zero IO errors, zero active `PoolWarning`s, and no failed recent ops. |
| **`1`** | Error / Usage | Bad CLI arguments, permission denied (`SO_PEERCRED`), pool not found, unrecoverable runtime error, or missing required safety flag (`--adopt`/`--force`). |
| **`2`** | Needs Attention | Pool `degraded`/`rebuilding`/`recovering`, any config-`failed` member, accumulated IO errors, `intent_degraded`, `last_idle_clear.error`, `unrecoverable_granules > 0`, failed last job, or any active `PoolWarning` (including `SingleConfigCopy` on `OffArray` + `P >= 2` and `UnverifiedNonraidPool`). For `--all`, returns the highest attention/error code observed (`2` if any pool needs attention). |
| **`3`** | Busy / Conflict | Mounted vdevs on `down` without `--force`, `pool.lock` or member `flock` held, stale/expired `plan_token`, or `up` attempted on an unimported foreign pool. |

### 7.3 Visually Modern One-Shot Status & Terminal Mockups

`ferraid` adopts a crisp, modern terminal visual language while preserving
deterministic scriptability:
- **Semantic ANSI palette (16-color safe, dark & light terminal friendly):**
  - Green (`● healthy`, `ok`), Amber (`▲ degraded`, `warning`, `paused`),
    Cyan (`↻ rebuilding`, `scrubbing`, `verifying`, `recovering`), Red
    (`✖ failed`, `error`, `unrecoverable`), Bold white (primary numbers &
    pool names), Dim gray (table rules, units, device paths, timestamps).
- **Strict fallback discipline:** Honors `NO_COLOR` (`no-color.org`),
  `--color=never`, `--plain`, and automatic non-TTY detection (`!isatty(1)`).
  When disabled, all ANSI escape sequences are omitted and Unicode box/badge
  glyphs degrade cleanly to plain ASCII (`[OK]`, `[WARN]`, `[RUN]`, `[FAIL]`,
  `[####....]`), keeping pipes, logs, and conformance tests clean and grep-friendly.
- **Rich exact numbers alongside visual affordances:** Every one-shot
  `ferraid status` includes an `ARRAY IO` summary strip (aggregate guest vs.
  physical IOPS, read/write MiB/s, write-amplification, intent IO, guest vs.
  physical p50/p99 latency) plus per-disk exact numbers, fractional-block
  progress bars (`██████████▓░░░░░░░░░`), mounts, active jobs, and recent events.

#### Mockup 1 — Modern One-Shot Degraded + Rebuilding (`ferraid status tank`)

```text
╭─ POOL tank  ↻ rebuilding (degraded) ─────────────── native-rs 4D+2P · up 3d14h · seqno 17 ─╮
│ meta: parity-meta (tail 16 MiB, 2 copies)  dirty: 4 regions (4.0 GiB)  worker: pid 4120    │
│ idle-clear: ● ok (12s ago, 0.4s)           sock:  /run/ferraid/pools/8f3a...c201/pool.sock │
╰────────────────────────────────────────────────────────────────────────────────────────────╯

ARRAY IO (1s live)
  guest     65 R /  42 W IOPS    26.0 R / 12.6 W MiB/s   lat p50/p99: 1.4 / 9.8 ms
  physical 587 R / 204 W IOPS   230.6 R / 73.2 W MiB/s   lat p50/p99: 1.1 / 6.2 ms   amp: 5.81x (incl. rebuild)
  intent    18 W ops/s (72 KiB/s, p99 0.9 ms)            errors: 0 R / 3 W / 0 I

DISKS
  NAME  ROLE    HEALTH             SIZE     IOPS(R/W)  BW(R/W MiB/s)  p50/p99(ms)  INTENT  ERRS  DEVICE
  ────  ──────  ─────────────────  ───────  ─────────  ─────────────  ───────────  ──────  ────  ────────────────────────────────
  d0    data    ● healthy          3.6 TiB  150 /  38  60.0 / 11.4    1.1 / 4.8    —       0     /dev/disk/by-id/ata-WD40-A-part1
  d1    data    ↻ rebuilding 42%   3.6 TiB    0 / 120   0.0 / 48.0    1.8 / 6.2    —       0     /dev/disk/by-id/ata-NEW-D1-part1
  d2    data    ● healthy          3.6 TiB  145 /   0  58.0 /  0.0    0.9 / 2.0    —       0     /dev/disk/by-id/ata-WD40-C-part1
  d3    data    ● healthy          3.6 TiB  130 /   4  52.0 /  1.2    1.0 / 3.9    —       0     /dev/disk/by-id/ata-WD40-D-part1
  p0    parity  ● healthy          3.6 TiB  162 /  42  60.6 / 12.6    1.2 / 5.1    18/s    0     /dev/disk/by-id/ata-WD40-P0-part1
  p1    parity  ✖ failed (eio)     3.6 TiB    0 /   0   0.0 /  0.0    —   / —      0/s     3W    /dev/disk/by-id/ata-WD40-P1-part1
    └─ last error: write @ 1.42 TiB (EIO, 4h12m ago) -> persisted at seqno 16

VOLUMES
  NAME  UBLK         SYMLINK                       GUEST p50/p99   MOUNT    FS   MODE
  ────  ───────────  ────────────────────────────  ──────────────  ───────  ───  ────
  d0    /dev/ublkb0  /dev/disk/by-ferraid/tank/d0  1.4 / 9.8 ms    /mnt/d0  xfs  rw
  d1    /dev/ublkb1  /dev/disk/by-ferraid/tank/d1  —   / —         (not mounted)
  d2    /dev/ublkb2  /dev/disk/by-ferraid/tank/d2  1.1 / 2.2 ms    /mnt/d2  xfs  rw
  d3    /dev/ublkb3  /dev/disk/by-ferraid/tank/d3  1.2 / 8.1 ms    /mnt/d3  xfs  rw

ACTIVE JOBS
  ↻ rebuild d1  █████████▓░░░░░░░░░░░░  42%  1.52 / 3.64 TiB  48.0 MiB/s  ETA 12h45m  (0 read errs)

RECENT EVENTS (last 3 of 46)
  #44  4h12m ago  [error]  p1 failed (io_error): write EIO @ offset 0x14a00000000
  #45  4h11m ago  [warn]   persisted failure of p1 to config (seqno 16)
  #46  2h18m ago  [info]   rebuild started: d1 -> /dev/disk/by-id/ata-NEW-D1-part1
```

#### Mockup 2 — `nonraid-compat` Pool with `OffArray` Metadata Warnings (`ferraid status media`)

```text
╭─ POOL media  ▲ healthy (warnings) ──────── nonraid-pq GF(2^8) 3D+2P · up 14h22m · seqno 4 ─╮
│ meta: off-array (/var/lib/ferraid/pools/a91c...e04b, 1 config copy)     worker: pid 5204   │
│ dirty: 0 regions (intent: ▲ degraded on p0)   verified: ● ok (14h20m ago, 0 mismatches)    │
╰────────────────────────────────────────────────────────────────────────────────────────────╯

WARNINGS (exit code 2)
  ▲ single config copy: off-array metadata with P=2 parity has only 1 config.json copy
    hint: configure backup mirror paths (e.g. USB or mounted data FS) via --config-backup
  ▲ intent degraded on p0: off-array intent write EIO (/var/lib/ferraid/pools/a91c.../intent_p0.img)
    parity disk p0 remains healthy; next unclean shutdown will require full parity resync

DISKS
  SLOT  NAME  ROLE      HEALTH     OFFSET  SIZE     IOPS(R/W)  BW(R/W MiB/s)  p50/p99(ms)  INTENT  ERRS  DEVICE
  ────  ────  ────────  ─────────  ──────  ───────  ─────────  ─────────────  ───────────  ──────  ────  ─────────────────────────────
  0     p0    parity-P  ● healthy  0       7.3 TiB  12 / 12    4.1 / 4.1      1.4 / 4.2    ▲ err   1I    /dev/disk/by-partuuid/aa11...
  1     d0    data      ● healthy  0       7.3 TiB  88 / 12    31.0 / 4.1     1.1 / 4.0    —       0     /dev/disk/by-partuuid/bb22...
  2     d1    data      ● healthy  0       3.6 TiB  40 / 0     14.2 / 0.0     0.9 / 2.1    —       0     /dev/disk/by-partuuid/cc33...
  4     d2    data      ● healthy  0       3.6 TiB   0 / 0     0.0 / 0.0      —   / —      —       0     /dev/disk/by-partuuid/dd44...
  29    p1    parity-Q  ● healthy  0       7.3 TiB  12 / 12    4.1 / 4.1      1.5 / 4.4    12/s    0     /dev/disk/by-partuuid/ee55...
```

*(In the `ERRS` column, suffixes `R`/`W`/`I` denote read, write, and intent
errors respectively.)*

#### Mockup 3 — Multi-Pool & Foreign Pool Discovery (`ferraid status --all`)

```text
POOLS
  NAME     GUID          STATUS      HEALTH          SCHEME             META          DISKS      ACTION / NOTE
  ───────  ────────────  ──────────  ──────────────  ─────────────────  ────────────  ─────────  ─────────────────────────
  tank     8f3a...c201   online      ↻ rebuilding    native-rs (4D+2P)  parity-meta   5/6 ok     rebuild d1 42% (pid 4120)
  backup   3c19...9b10   stopped     ● clean         native-xor (2D+1P) parity-meta   3/3 found  ferraid up backup
  archive  d40e...77a2   foreign     ▲ unimported    native-rs (4D+2P)  parity-meta   6/6 found  ferraid pool import archive
```

#### Mockup 4 — Two-Step `ActionPlan` & Busy-Mount Refusal

```text
$ ferraid down tank
error: pool 'tank' has mounted volumes (exit 3)
  VOLUME  UBLK         MOUNT    FS   MODE
  d0      /dev/ublkb0  /mnt/d0  xfs  rw
  d2      /dev/ublkb2  /mnt/d2  xfs  rw
hint: unmount volumes first, or re-run with --force to tear down anyway

$ ferraid disk add backup --data /dev/sde
PLAN  add 1 data disk to stopped pool 'backup' (seqno 9, token 7a9f2c11...)
  TARGET   /dev/sde (3.6 TiB, WDC WD40EFPX, serial WD-WX1234, blank)
  IMPACTS
    * FullParityResync: adding a non-zeroed disk marks all regions dirty (3.6 TiB resync on next 'ferraid up')
Proceed? [y/N]:
```

### 7.4 Interactive Live TUI Dashboard (`ferraid top` & `ferraid status --watch`)

For live monitoring, troubleshooting, and watching long-running rebuild/scrub
operations, `ferraid top [pool]` (and `ferraid status [pool] --watch` on an
interactive TTY) renders a full-screen, responsive terminal dashboard fed
directly by `RpcRequest::Subscribe` (`metrics_interval_ms: Some(500)`,
`status_interval_ms: Some(10_000)`).

#### Architecture & Zero-Duplication Wiring
- **Isolated `tui` module (`crates/ferraidd/src/tui/`):** Built with `ratatui`
  + `crossterm` behind a default-enabled `tui` Cargo feature (strippable via
  `--no-default-features` for minimal/initramfs builds, which cleanly falls
  back to plain-TTY periodic snapshots).
- **Single wire contract:** Consumes the exact same `StreamFrame::{Snapshot,
  MetricsTick, Event, Lagged}` stream used by `ferraid-web`. Static topology,
  device paths, and mount tables come from `Snapshot`; smooth `500 ms` graph
  updates come from `MetricsTick`.
- **Client-side rolling ring (`60–120 s` window):** Stores up to `240` recent
  `MetricsTick` samples per pool (`30s` / `60s` / `120s` zoom via `[1]`/`[2]`/
  `[3]`), tracking both aggregate array series (Guest R/W, Physical R/W,
  Intent W, Guest & Disk p50/p99) and per-disk series for sparklines and
  drill-down views.
- **Graceful reconnect across `UBLK_F_USER_RECOVERY`:** If the worker restarts
  while `ferraid top` is open, the TUI preserves prior graph history, renders a
  `"reconnecting to worker..."` banner, and resumes seamlessly on the new
  `pool.sock` (`boot_id` change triggers a fresh `Snapshot`).
- **Ring-1 safe by default, Ring-2 hotkeys gated:** Works seamlessly for
  `ferraid-mon` users (read-only). Pressing mutating hotkeys (`[p]` pause/resume,
  `[c]` cancel, `[s]` start scrub/verify) opens an inline confirmation modal
  before sending `RpcRequest::JobControl` / `Scrub`; if the peer is
  `PeerRole::ReadOnly`, the footer displays a clear non-fatal notice
  (`"read-only session (ferraid-mon): control keys disabled"`).

#### Full-Screen Live TUI Layout Mockup (`ferraid top tank`)

```text
┌─ ferraid top ─ POOL: tank [↻ rebuilding (degraded)] ── native-rs 4D+2P · seqno 17 · dirty 4 (4.0 GiB) · 500ms ─┐
│                                                                                                                │
│ ┌─ THROUGHPUT (MiB/s · last 60s) ─────── Guest vs Physical ─┐ ┌─ ARRAY LIVE STATS & LATENCY (last 60s) ──────┐ │
│ │ 250┤                              ╭─╮   ╭──╮              │ │ Guest IO:     65 R /  42 W IOPS              │ │
│ │ 188┤   ╭───╮  ╭────╮     ╭───────╯  ╰──╯  ╰──╮  Phys R    │ │               26.0 R / 12.6 W MiB/s          │ │
│ │ 125┤ ──╯   ╰──╯    ╰────╯                    ╰── Phys W   │ │ Phys IO:     587 R / 204 W IOPS   amp 5.81x  │ │
│ │  62┤   ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄  Guest R/W │ │              230.6 R / 73.2 W MiB/s          │ │
│ │   0┴───────45s────────30s────────15s────────now           │ │ Intent IO:    18 W/s (72 KiB/s, p99 0.9 ms)  │ │
│ │                                                           │ │ Guest p99:   ▁▂▃▂▄▆▅▃▃▂  9.8 ms (p50 1.4 ms) │ │
│ │   ━ Phys R 230.6  ━ Phys W 73.2  ┄ Guest R/W 26.0/12.6    │ │ Disk  p99:   ▁▁▂▁▃▄▃▂▂▁  6.2 ms (p50 1.1 ms) │ │
│ └───────────────────────────────────────────────────────────┘ └──────────────────────────────────────────────┘ │
│ ┌─ ACTIVE OPERATION: rebuild d1 (→ ata-NEW-D1-part1) ───────────────────────────── [p] Pause   [c] Cancel ───┐ │
│ │ █████████▓░░░░░░░░░░░░░░░░░░░░░░  42.1%   1.52 / 3.64 TiB    48.0 MiB/s  ▅▆▇▇▇▆▇▇   ETA 12h45m             │ │
│ │ elapsed: 2h18m   read_errors: 0   checkpoint: granule 12,582,912 (14s ago)   status: running               │ │
│ └────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌─ DISKS (↑/↓ select · Enter histogram drill-down) ──────────────────────────────────────────────────────────┐ │
│ │   DISK  ROLE    HEALTH           IOPS(R/W)   BW(R/W MiB/s)  p50/p99(ms)  INTENT  QD  ERRS  MOUNT / IO(60s) │ │
│ │   d0    data    ● healthy        150 /  38    60.0 /  11.4   1.1 / 4.8    —       2   0    /mnt/d0 ▃▄▅▅▄▃▄ │ │
│ │ > d1    data    ↻ rebuild 42%      0 / 120     0.0 /  48.0   1.8 / 6.2    —       8   0    (unmnt) ▆▇▇▇▆▇▇ │ │
│ │   d2    data    ● healthy        145 /   0    58.0 /   0.0   0.9 / 2.0    —       1   0    /mnt/d2 ▄▃▄▅▄▃▄ │ │
│ │   d3    data    ● healthy        130 /   4    52.0 /   1.2   1.0 / 3.9    —       1   0    /mnt/d3 ▄▃▄▅▄▃▄ │ │
│ │   p0    parity  ● healthy        162 /  42    60.6 /  12.6   1.2 / 5.1    18/s    3   0    (par)   ▅▄▅▆▅▄▅ │ │
│ │   p1    parity  ✖ failed (eio)     0 /   0     0.0 /   0.0   —   / —      0/s     0   3W   (par)   ─────── │ │
│ └────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌─ DRILL-DOWN: d1 (/dev/disk/by-id/ata-NEW-D1-part1 · /dev/ublkb1 · /dev/disk/by-ferraid/tank/d1) ───────────┐ │
│ │ Write LatencyHist (cumulative): <64µs ▏ <256µs ▎ <1ms ████ <2ms ██████████ <4ms ██████ <8ms ██ <16ms ▏     │ │
│ │ Totals: dev 0 R / 8.92M W (1.52 TiB) · flushes 412 · last_error: none                                      │ │
│ └────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
│ ┌─ LIVE EVENTS (cap 256 · [e] errors/warns only) ────────────────────────────────────────────────────────────┐ │
│ │ #46  2h18m ago  [info]   rebuild started: d1 -> /dev/disk/by-id/ata-NEW-D1-part1                           │ │
│ │ #45  4h11m ago  [warn]   persisted failure of p1 to config (seqno 16)                                      │ │
│ │ #44  4h12m ago  [error]  p1 failed (io_error): write EIO @ offset 0x14a00000000                            │ │
│ └────────────────────────────────────────────────────────────────────────────────────────────────────────────┘ │
└─ [↑/↓] Disk  [Enter] Drill-down  [1/2/3] 30s/60s/120s  [p] Pause  [c] Cancel  [e] Filter  [Tab] Pool  [q] Quit ┘
```

#### Plain-TTY Fallback (`ferraid status --watch --plain` or piped stdout)
When stdout is not a TTY or `--plain` is passed, `--watch` skips the
alternate-screen TUI and prints compact, single-line periodic timestamped
metrics derived from `MetricsTick` (`ts`, `state`, `guest_rw_mib_s`,
`phys_rw_mib_s`, `amp`, `guest_p99_ms`, `disk_p99_ms`, `dirty`, `job_pct`,
`eta`), suitable for `tee`, CI artifacts, and headless SSH logging.

---

## 8. Phased Migration Plan & Verification Matrix

### 8.1 Baseline Audit (`master` @ `a3ddeca`)

Three correctness foundations already exist on `master` and are preserved
unchanged:
1. `cmd_status_pool --json` already propagates `StatusOutcome::code()` (exit
   `2`).
2. `needs_attention()` already surfaces `last_idle_clear.error` and
   `RecoveryReport.unrecoverable_granules > 0`.
3. `cli_daemon.rs` already keeps the IPC server alive until
   `ArrayHandle::stop()` finishes before shutting down and unlinking the socket.

The phased rollout builds directly on that baseline without regressing
`ferraid-common`, `ferraid-sim`, or `ferraid-test`.

### 8.2 Phased Implementation Roadmap

- **Phase 0 — Exclusivity, `st_rdev` Mount Tracking & Planner Core (in-place):**
  1. Replace `/proc/self/mounts` string comparison with `st_rdev` matching
     against `/proc/self/mountinfo` (octal unescaping, `fstype`, `ro`/`rw`,
     multi-mounts).
  2. Add mount-busy check to `Stop` (`--force`, exit `3`) and `flock(LOCK_EX |
     LOCK_NB)` on `pool.lock` + sorted member fds across daemon and offline
     verbs.
  3. Introduce the shared `ActionPlan` / `ConfirmFlags` planner module backing
     `pool_create` and `pool_admin`.
- **Phase 1 — Pure/OS Telemetry Split & Streaming UDS (`ferraid-common` + `ferraidd`):**
  1. Extend pure `DiskMetrics` (`guest_*`, `dev_*`, `intent_*`, `inflight`,
     `CoreDiskError`) and add `IntentMeteredDev<M>` inside `ParityDiskManager`.
     Add `VerifyReport` and read-only `ArrayCore::verify_step()`.
  2. Add `MeteredUringDev` (`LatencyHist`, `IoClass`), per-vdev
     `AtomicLatencyHist` in `array_target.rs`, adaptive `500 ms` / `1000 ms`
     `LiveRates` + `MetricsTick` ticker (`ArrayLiveTotals` with write-amp),
     `LiveJobSnapshot`, 8-sample `WindowedRate`, `CancelToken`/`PauseToken`,
     and `ArrayEvent` ring (`CAP = 256`).
  3. Replace blocking thread-per-connection `ipc.rs` with the versioned
     non-blocking `smol` UDS server (`SO_PEERCRED` + `SO_PEERGROUPS`,
     `Subscribe` with `Snapshot`/`MetricsTick`/`Event` + `StopPhase` streaming,
     bounded per-client queue).
- **Phase 2 — Per-Pool `systemd` Workers, Runtime Dir, Modern CLI & Live TUI:**
  1. Introduce the `ferraid` binary (`serve <pool>`, `up --foreground`,
     `ferraid@.service`, `sd_notify` + coordinator-mailbox watchdog), the
     `/run/ferraid/pools/<pool_guid>/` convention, and managed
     `/dev/disk/by-ferraid/<pool>/<member>` symlinks (+ optional `udev` rule).
  2. Land the clean-break hybrid CLI grammar (`status -w/--all/--plain`,
     `top`, `events -f`, `up`/`down`, `scrub`/`cancel`/`pause`/`resume`,
     `pool *`, `disk *`), modern semantic ANSI + `NO_COLOR`/pipe renderer,
     the `ratatui`+`crossterm` live TUI (`tui` feature), and persisted rebuild
     cursor checkpoints (`ReplacementMeta.cursor_granule`).
  3. **Migrate `ferraid-test` in the same PR:** Update `array_rig.rs` and the
     `pool_cli` conformance suite to launch `ferraid up <pool> --foreground
     --run-dir <tmpdir>` (zero systemd dependency in throwaway test rigs) and
     use the new hybrid CLI verbs and exit codes.
- **Phase 3 — `UBLK_F_USER_RECOVERY`, `nonraid` CLI, `ferraid-admin.socket` & `crates/ferraid-web`:**
  1. Enable `UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE` + `ublk.json`
     and recovery-before-`END_USER_RECOVERY` reattach in `array_target.rs` and
     `ferraid serve`.
  2. Wire `ferraid nonraid {import, verify, convert}`, `ParityScheme::NonraidPq`
     slot/offset rendering, `OffArray` warnings, and `intent_degraded` status
     (coordinated with Docs 01 and 03).
  3. Ship optional `ferraid-admin.socket` (Ring 3) and the standalone
     unprivileged `crates/ferraid-web` crate (REST + SSE/WS + Prometheus
     `/metrics` + `inotify` watcher).

### 8.3 Verification Matrix

#### Host Tier (`cargo test` — `ferraid-common` + `ferraid-sim` + unit tests)
- **Pure telemetry determinism:** `ferraid-sim` tests verifying exact `guest_*`,
  `dev_*`, and `intent_*` counter ratios under RMW, degraded reads, rebuild,
  and scrub; verify `OffArray` `IntentError::Dev` latches `intent_degraded`
  without failing the parity disk.
- **Histogram & rate math:** Property tests on `LatencyHist` bucketing,
  monotonic delta subtraction, and `p50`/`p99` interpolation; `WindowedRate`
  monotonicity and pause-gap handling.
- **Protocol, planner & UI units:** `WireRequest` version negotiation,
  `MetricsTick` compact serialization budget (< 2 KiB for 16-disk pool),
  `ActionPlan` SHA-256 fingerprint drift & TTL expiry -> `ConflictReason`,
  `mountinfo` parser fixtures (spaces `\040`, bind mounts, `ro`/`rw`, UUID
  sources), `smol` UDS subscriber backpressure (`Lagged` emission without
  stalling `Ping`/`Stop`), `NO_COLOR`/pipe plain-text render snapshots, and
  `ratatui::backend::TestBackend` frame tests verifying TUI graphs, active job
  panel, disk drill-down histogram drawer, and read-only hotkey gating.
- **Job control & checkpointing in sim:** Cancel/pause/resume mid-scrub and
  mid-rebuild; simulated crash mid-rebuild resuming from persisted
  `cursor_granule` with full data-oracle verification.

#### VM Root Conformance Tier (`just conformance` — `ferraid-test`)
1. **`conformance-flock-exclusivity`:** Live pool rejects duplicate `serve`,
   offline `disk add`/`wipe`, and an alternate `--run-dir` opener with exit `3`.
2. **`conformance-mount-aware-down`:** Mount XFS via
   `/dev/disk/by-ferraid/<pool>/d0` at a path containing spaces plus a bind
   mount -> `ferraid down` exits `3` listing both mountpoints -> `umount` ->
   `ferraid down` streams `StopPhase`, exits `0`, and leaves `pool.sock`
   unlinked strictly after teardown.
3. **`conformance-ublk-user-recovery`:** Active write workload on mounted XFS
   -> `kill -9` worker -> restart `ferraid serve <pool>` -> assert dirty-region
   recovery completes before `END_USER_RECOVERY`, XFS stays mounted read-write
   with zero `-EIO`, and post-workload parity `verify` reports 0 mismatches.
4. **`conformance-so-peercred`:** Connect to `pool.sock` as a `ferraid-mon`
   user (`Status`/`Subscribe` succeed; `Scrub`/`Stop` return
   `PermissionDenied`), as a `ferraid` user (`Scrub` succeeds), and as an
   unrelated UID (rejected before request parsing).
5. **`conformance-systemd-unit`:** End-to-end `ferraid@<pool>.service` start
   verifying `READY=1` fires strictly after recovery and symlink creation, and
   `Restart=on-failure` recovers from simulated worker kill.
6. **`conformance-web-readonly`:** `ferraid-web` running as `ferraid-mon`
   serves `/api/v1/pools`, `/api/v1/stream`, and `/metrics`, while
   `POST /api/v1/execute` fails with HTTP `403`.
