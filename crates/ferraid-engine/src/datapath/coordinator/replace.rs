//! One in-flight disk replacement, from offloaded spare preparation through
//! checkpointed background rebuild and the completing config commit.
//!
//! Contracts & invariants:
//! - Blocking spare syscalls (spare preflight, `write_gpt_layout`,
//!   `reread_partition_table`, `/sys/dev/block` + `DEFAULT_SCAN_DIR` hardware-id
//!   scans, off-array intent file sizing, and post-rebuild `probe_fs_sig_at`)
//!   all execute on [`OffloadPool`] so live disk replacement never stalls guest
//!   IO or `CoordMsg::Heartbeat` on `ferraid-coord`.
//! - Wraps the replacement device and (for parity) its intent log in
//!   [`MeteredUringDev`] sharing one `Arc<AtomicDiskTelemetry>` anchored to the
//!   array's shared `started_at`.
//! - Supports cooperative `Pause` / `Resume` / `Cancel` between `rebuild_step`
//!   batches (never holding stripe locks while paused). On `Cancel`, calls
//!   `ArrayCore::cancel_rebuild`, rolls back `ReplacementMeta` via
//!   `ConfigManager::commit`, releases the replacement fd, and emits
//!   `EventKind::JobFinished { aborted: true }` via `PeekHandle`.
//! - Persists `ReplacementMeta.cursor_granule` checkpoints (flushing the spare
//!   BEFORE committing `ConfigMirror`) every `1 GiB` written or `60 s` elapsed
//!   (configurable for tests), and supports resuming from `cursor_granule` on
//!   boot via `ArrayCore::replace_disk_at_cursor`.

use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::array::{ArrayError, DiskHealth, OpKind, OpUnit, Progress, RebuildReport};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::meta::{
    DataDiskIdentity, FsKind, FsSignature, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ReplacementMeta,
};
use ferraid_core::meta_region::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, MEMBER_META_TAIL_BYTES,
    MetaGeometry, probe_anchor,
};
use ferraid_proto::status::{EventKind, LiveJobSnapshot, RebuildSummary, Severity};
use ferraid_proto::telemetry::IoClass;

use super::boot::{PendingResumeRebuild, make_ephemeral_intent_dev};
use super::{CoordState, Dev};
use crate::datapath::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::datapath::io::uring_dev::UringDev;
use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::discovery::UringSlice;
use crate::storage::gpt::{
    GptPartition, GptTable, generate_gpt_uuid, plan_member_gpt, read_gpt, reread_partition_table,
    write_gpt_layout,
};
use crate::storage::member_format::{
    data_meta_geometry, ensure_external_intent_file, external_intent_path, format_parity_intent,
    intent_params_with_epoch, open_parity_intent, parity_meta_geometry, write_member_anchor_v2,
};
use crate::storage::preflight::format_uuid_be;

struct PreparedSpare {
    fanout_meta: Option<(UringSlice, MetaGeometry)>,
    new_tail_geom: Option<MetaGeometry>,
    new_identity: Option<DataDiskIdentity>,
    new_io_offset: u64,
    payload_offset: u64,
    meta_path: Option<PathBuf>,
    relock_extra: Option<(UringDev, PathBuf)>,
    new_intent_inode: Option<(u16, (u64, u64))>,
}

pub(crate) struct ReplaceJob {
    state: Rc<CoordState>,
    // Per-replacement state:
    disk: String,
    dref: DiskRef,
    role: MemberRole,
    old_guid: Guid,
    old_member: MemberMeta,
    spare_guid: Guid,
    dev: UringDev,
    spare_telem: Arc<AtomicDiskTelemetry>,
    spare_path_buf: PathBuf,
    spare_path: String,
    self_replace: bool,
    /// Starting granule cursor (`0` for fresh replaces; `r.cursor_granule` when
    /// resumed from a flushed checkpoint on boot).
    start_granule: u64,
    /// True when resuming an existing `ReplacementMeta` already persisted on disk.
    resuming: bool,
    // Ambient array facts captured at job creation:
    metadata_mode: MetadataMode,
    array_name: String,
    granule_size: u64,
    region_size: u64,
    required_len: u64,
    total_granules: u64,
}

impl ReplaceJob {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        state: Rc<CoordState>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        spare_guid: Guid,
        dev: UringDev,
        spare_path_buf: PathBuf,
        spare_path: String,
        self_replace: bool,
    ) -> Result<Self, String> {
        Self::with_cursor(
            state,
            disk,
            resolved,
            spare_guid,
            dev,
            spare_path_buf,
            spare_path,
            self_replace,
            0,
            false,
        )
    }

    /// Construct a resumed [`ReplaceJob`] starting at `plan.cursor_granule` for
    /// an in-flight `ReplacementMeta` whose spare was discovered on boot.
    pub(crate) fn new_resumed(
        state: Rc<CoordState>,
        plan: &PendingResumeRebuild,
        dev: UringDev,
    ) -> Result<Self, String> {
        let spare_path = plan.spare_path.display().to_string();
        Self::with_cursor(
            state,
            plan.member_name.clone(),
            (plan.dref, plan.old_guid, plan.role),
            plan.spare_guid,
            dev,
            plan.spare_path.clone(),
            spare_path,
            false,
            plan.cursor_granule,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_cursor(
        state: Rc<CoordState>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        spare_guid: Guid,
        dev: UringDev,
        spare_path_buf: PathBuf,
        spare_path: String,
        self_replace: bool,
        start_granule: u64,
        resuming: bool,
    ) -> Result<Self, String> {
        let (dref, old_guid, role) = resolved;
        let (doc, _) = state.config.current();
        let old_member = doc
            .member(old_guid)
            .cloned()
            .ok_or_else(|| format!("replace target '{}' ({old_guid}) not in config", disk))?;
        let granule_size = state.core.layout().granule_size();
        let region_size = state.core.layout().region_size();
        let (required_len, total_granules) = match dref {
            DiskRef::Data(i) => {
                let len = state.vdev_sizes[i as usize];
                (len, len.div_ceil(granule_size))
            }
            DiskRef::Parity(_) => (
                state.parity_cover,
                state.parity_cover.div_ceil(granule_size),
            ),
        };
        let spare_telem = Arc::new(AtomicDiskTelemetry::new(state.started_at));
        Ok(Self {
            state,
            disk,
            dref,
            role,
            old_guid,
            old_member,
            spare_guid,
            dev,
            spare_telem,
            spare_path_buf,
            spare_path,
            self_replace,
            start_granule: start_granule.min(total_granules),
            resuming,
            metadata_mode: doc.metadata_mode,
            array_name: doc.array_name,
            granule_size,
            region_size,
            required_len,
            total_granules,
        })
    }

    fn member_iparams(&self) -> IntentParams {
        intent_params_with_epoch(
            *self.state.iparams.array_uuid(),
            self.region_size,
            self.state.parity_cover,
            self.old_member.parity_epoch,
        )
    }

    fn spare_logical_bs(&self) -> u64 {
        u64::from(self.dev.io_align()).max(512)
    }

    fn metered_payload(&self, base: u64, len: u64) -> Result<Dev, String> {
        let class = match self.role {
            MemberRole::Data => IoClass::Data,
            MemberRole::Parity => IoClass::Parity,
        };
        let mdev =
            MeteredUringDev::with_telemetry(self.dev.clone(), Arc::clone(&self.spare_telem), class);
        WindowedDev::new(mdev, base, len).map_err(|e| e.to_string())
    }

    fn metered_intent(&self, dev: UringDev, base: u64, len: u64) -> Result<Dev, String> {
        let mdev =
            MeteredUringDev::with_telemetry(dev, Arc::clone(&self.spare_telem), IoClass::Intent);
        WindowedDev::new(mdev, base, len).map_err(|e| e.to_string())
    }

    /// Validate spare geometry and target health, offloading blocking sysfs /
    /// GPT inspection onto [`OffloadPool`].
    pub(crate) async fn validate(&self) -> Result<(), String> {
        let health = self
            .state
            .core
            .health()
            .into_iter()
            .find(|&(d, _)| d == self.dref)
            .map(|(_, h)| h);
        if !matches!(health, Some(DiskHealth::Failed | DiskHealth::Absent)) {
            return Err(format!(
                "replace target '{}' is not failed (health: {health:?})",
                self.disk
            ));
        }

        let dev_len = self.dev.len_bytes();
        let lbs = self.spare_logical_bs();
        let metadata_mode = self.metadata_mode;
        let role = self.role;
        let required_len = self.required_len;
        let region_size = self.region_size;
        let self_replace = self.self_replace;
        let resuming = self.resuming;
        let spare_path_buf = self.spare_path_buf.clone();
        let old_io_offset = self.old_member.io_offset;
        let old_part_uuid = self
            .old_member
            .identity
            .as_ref()
            .and_then(|id| id.part_uuid.clone());
        let array_name = self.array_name.clone();
        let has_meta_path = self.state.config.meta_path(self.old_guid).is_some();
        let parity_intent_on_disk = role == MemberRole::Parity
            && !self.state.clean_flag_only
            && self.state.intent_log_dir.is_none();

        self.state
            .run_offload(move || {
                validate_spare_geometry_blocking(
                    metadata_mode,
                    role,
                    &spare_path_buf,
                    dev_len,
                    lbs,
                    required_len,
                    region_size,
                    self_replace,
                    resuming,
                    old_io_offset,
                    old_part_uuid.as_deref(),
                    &array_name,
                    has_meta_path,
                    parity_intent_on_disk,
                )
            })
            .await
            .map_err(|e| format!("offload spare validation failed: {e}"))?
    }

    async fn check_anchor_on<D: BlockDev>(&self, dev: &D) -> Result<(), String> {
        let anchor = probe_anchor(dev)
            .await
            .map_err(|e| format!("probe replacement device anchor: {e}"))?;
        let Some(a) = anchor else {
            return Ok(());
        };
        if a.array_guid == self.state.array_guid && a.disk_guid == self.old_guid {
            return Ok(());
        }
        if a.array_guid == self.state.array_guid {
            if self.resuming && a.disk_guid == self.spare_guid {
                return Ok(());
            }
            let (doc, _) = self.state.config.current();
            if doc
                .replacements
                .iter()
                .any(|r| r.old == self.old_guid && r.new == a.disk_guid)
            {
                return Ok(());
            }
        }
        let whose = if a.array_guid == self.state.array_guid {
            "another member of this pool"
        } else {
            "another pool"
        };
        Err(format!(
            "replacement device {} already carries a ferraid member anchor for {whose} \
             (array {}, disk {}); refusing to overwrite it. Wipe the disk explicitly first \
             if you really intend to reuse it.",
            self.spare_path, a.array_guid, a.disk_guid
        ))
    }

    async fn prep_and_swap(&self) -> Result<PreparedSpare, String> {
        self.validate().await?;

        let (member_dev, intent, mut prepared): (Dev, Option<IntentLog<Dev>>, PreparedSpare) =
            match self.metadata_mode {
                MetadataMode::Gpt => self.prep_gpt().await?,
                MetadataMode::External => self.prep_external().await?,
            };

        self.state.config.drop_from_fanout(self.old_guid);
        if !self.resuming {
            self.state
                .config
                .commit(|m| {
                    m.replacements.retain(|r| r.old != self.old_guid);
                    m.replacements.push(ReplacementMeta {
                        old: self.old_guid,
                        new: self.spare_guid,
                        role: self.role,
                        cursor_granule: self.start_granule,
                    });
                })
                .await?;
        }

        if let Err(e) = self.state.core.replace_disk_at_cursor(
            self.dref,
            member_dev,
            intent,
            self.start_granule,
        ) {
            if !self.resuming
                && let Err(re) = self
                    .state
                    .config
                    .commit(|m| m.replacements.retain(|r| r.new != self.spare_guid))
                    .await
            {
                log::error!(
                    "replace of {} rejected by the core AND the record rollback failed: {re}",
                    self.disk
                );
            }
            return Err(e.to_string());
        }

        // Bind the spare's atomic OS latency handle to this DiskRef slot so
        // live rebuild IOPS/latency surface immediately in `ferraid-obs`.
        self.state
            .dev_telemetry
            .borrow_mut()
            .insert(self.dref, Arc::clone(&self.spare_telem));

        if self.self_replace
            && let Err(e) = self.dev.try_lock_exclusive(&self.spare_path)
        {
            log::warn!(
                "could not re-acquire exclusive lock on reattached device {}: {e}",
                self.spare_path
            );
        }
        if let Some((extra_dev, extra_path)) = prepared.relock_extra.take()
            && let Err(e) = extra_dev.try_lock_exclusive(&extra_path.display().to_string())
        {
            log::warn!(
                "could not re-acquire exclusive lock on {}: {e}",
                extra_path.display()
            );
        }
        if let Some((parity_idx, ino)) = prepared.new_intent_inode {
            self.state
                .config
                .set_external_intent_inode(parity_idx, Some(ino));
        }
        Ok(prepared)
    }

    async fn prepare_external_or_clean_intent(
        &self,
        parity_idx: u32,
        member_iparams: &IntentParams,
    ) -> Result<
        (
            IntentLog<Dev>,
            Option<(UringDev, PathBuf)>,
            Option<(u16, (u64, u64))>,
        ),
        String,
    > {
        let mut relock_extra: Option<(UringDev, PathBuf)> = None;
        let mut new_intent_inode: Option<(u16, (u64, u64))> = None;
        let log = if self.state.clean_flag_only {
            let edev = make_ephemeral_intent_dev(
                member_iparams.device_len_required(),
                &self.state.reactor,
            )
            .map_err(|e| format!("{e:#}"))?;
            let elen = edev.len_bytes();
            let win = self.metered_intent(edev, 0, elen)?;
            format_parity_intent(win, member_iparams)
                .await
                .map_err(|e| format!("format ephemeral clean-flag intent: {e}"))?
        } else {
            let meta_dir = self.state.intent_log_dir.as_ref().ok_or_else(|| {
                "pool missing external intent_log_dir for parity replace".to_string()
            })?;
            let intent_path = external_intent_path(meta_dir, parity_idx as usize);
            let req_intent_len = member_iparams.device_len_required();
            let owned_inode = self.state.config.external_intent_inode(parity_idx as u16);
            let intent_path_bg = intent_path.clone();

            let (ifile, ilen, ialign, owned_by_self) = self
                .state
                .run_offload(move || {
                    ensure_external_intent_file(&intent_path_bg, req_intent_len)
                        .map_err(|e| format!("{e:#}"))?;
                    let path_ino = std::fs::metadata(&intent_path_bg)
                        .ok()
                        .map(|m| (m.dev(), m.ino()));
                    let owned_by_self = path_ino.is_some() && owned_inode == path_ino;
                    let (f, len, align) =
                        UringDev::open_backing(&intent_path_bg, !owned_by_self)
                            .map_err(|e| format!("open {}: {e:#}", intent_path_bg.display()))?;
                    Ok::<_, String>((f, len, align, owned_by_self))
                })
                .await
                .map_err(|e| format!("offload external intent open failed: {e}"))??;

            let idev = UringDev::from_opened(ifile, ilen, ialign, self.state.reactor.clone());
            if owned_by_self {
                relock_extra = Some((idev.clone(), intent_path.clone()));
            }
            if let Some(ino) = idev.dev_inode() {
                new_intent_inode = Some((parity_idx as u16, ino));
            }
            let win = self.metered_intent(idev, 0, ilen)?;
            format_parity_intent(win, member_iparams)
                .await
                .map_err(|e| format!("format external spare intent log: {e}"))?
        };
        Ok((log, relock_extra, new_intent_inode))
    }

    async fn prep_gpt(&self) -> Result<(Dev, Option<IntentLog<Dev>>, PreparedSpare), String> {
        let dev_len = self.dev.len_bytes();
        let lbs = self.spare_logical_bs();
        let parity_intent_on_disk = self.role == MemberRole::Parity
            && !self.state.clean_flag_only
            && self.state.intent_log_dir.is_none();
        let old_part_uuid = self
            .old_member
            .identity
            .as_ref()
            .and_then(|id| id.part_uuid.clone());

        // Case A: kernel partition-node reattach with a known separate P2 path
        // (works symmetrically for BOTH data and parity members).
        if self.self_replace
            && let Some(p2_path) = self.state.config.meta_path(self.old_guid)
        {
            let p2_path_open = p2_path.clone();
            let (p2_file, p2_len, p2_align) = self
                .state
                .run_offload(move || {
                    UringDev::open_backing(&p2_path_open, false)
                        .map_err(|e| format!("open Partition 2 {}: {e:#}", p2_path_open.display()))
                })
                .await
                .map_err(|e| format!("offload open Partition 2 failed: {e}"))??;
            let p2_dev =
                UringDev::from_opened(p2_file, p2_len, p2_align, self.state.reactor.clone());
            self.check_anchor_on(&p2_dev).await?;
            let p2_geom = if parity_intent_on_disk {
                parity_meta_geometry(p2_len, self.required_len, self.region_size)
                    .map_err(|e| format!("parity Partition 2 geometry: {e}"))?
            } else {
                data_meta_geometry(p2_len)
                    .map_err(|e| format!("member Partition 2 geometry: {e}"))?
            };

            let mut new_intent_inode = None;
            let intent = match self.dref {
                DiskRef::Data(_) => None,
                DiskRef::Parity(j) => {
                    let member_iparams = self.member_iparams();
                    let log = if parity_intent_on_disk {
                        let intent_win = self.metered_intent(
                            p2_dev.clone(),
                            p2_geom.usable(),
                            p2_geom.intent_window_len(),
                        )?;
                        format_parity_intent(intent_win, &member_iparams)
                            .await
                            .map_err(|e| format!("format parity spare intent log: {e}"))?
                    } else {
                        let (log, _ext_relock, ino) = self
                            .prepare_external_or_clean_intent(j, &member_iparams)
                            .await?;
                        new_intent_inode = ino;
                        log
                    };
                    Some(log)
                }
            };

            write_member_anchor_v2(
                &p2_dev,
                &p2_geom,
                self.state.array_guid,
                self.spare_guid,
                self.role,
            )
            .await
            .map_err(|e| format!("write v2 anchor: {e}"))?;

            let member_dev = self.metered_payload(self.old_member.io_offset, self.required_len)?;
            let prepared = PreparedSpare {
                fanout_meta: Some((UringSlice::whole(p2_dev.clone()), p2_geom)),
                new_tail_geom: Some(p2_geom),
                new_identity: self.old_member.identity.clone(),
                new_io_offset: self.old_member.io_offset,
                payload_offset: self.old_member.io_offset,
                meta_path: Some(p2_path.clone()),
                relock_extra: Some((p2_dev, p2_path)),
                new_intent_inode,
            };
            return Ok((member_dev, intent, prepared));
        }

        // Case B: whole-disk or regular `.img` symmetric GPT spare (Data OR Parity).
        let spare_path_buf = self.spare_path_buf.clone();
        let spare_path = self.spare_path.clone();
        let self_replace = self.self_replace;
        let resuming = self.resuming;
        let role = self.role;
        let required_len = self.required_len;
        let region_size = self.region_size;
        let array_name = self.array_name.clone();
        let old_part_uuid_bg = old_part_uuid.clone();

        let (table, reused_existing) = self
            .state
            .run_offload(move || {
                let file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&spare_path_buf)
                    .map_err(|e| format!("open spare {spare_path}: {e}"))?;

                let existing_table = if self_replace || resuming {
                    read_gpt_any_lbs(&file, dev_len, lbs).filter(|t| {
                        member_gpt_is_reusable(
                            t,
                            role,
                            required_len,
                            region_size,
                            parity_intent_on_disk,
                            old_part_uuid_bg.as_deref(),
                        )
                    })
                } else {
                    None
                };

                if let Some(t) = existing_table {
                    return Ok::<_, String>((t, true));
                }

                let p1_label = match role {
                    MemberRole::Data => format!("ferraid-data-{array_name}"),
                    MemberRole::Parity => format!("ferraid-parity-{array_name}"),
                };
                let specs = plan_member_gpt(
                    dev_len,
                    lbs,
                    role,
                    &p1_label,
                    &array_name,
                    MEMBER_META_TAIL_BYTES,
                )
                .map_err(|e| {
                    format!(
                        "cannot plan symmetric GPT (P1+P2) on spare {spare_path} \
                         ({dev_len} bytes): {e:#}"
                    )
                })?;
                let p1_len = specs[0].len_bytes(lbs);
                let p2_len = specs[1].len_bytes(lbs);
                if p1_len < required_len {
                    return Err(format!(
                        "spare {spare_path} too small: GPT Partition 1 is {p1_len} bytes, \
                         {required_len} required"
                    ));
                }
                let p2_ok = if parity_intent_on_disk {
                    parity_meta_geometry(p2_len, required_len, region_size).is_ok()
                } else {
                    data_meta_geometry(p2_len).is_ok()
                };
                if !p2_ok {
                    return Err(format!(
                        "spare {spare_path} Partition 2 ({p2_len} bytes) cannot hold metadata"
                    ));
                }
                let disk_guid = generate_gpt_uuid().map_err(|e| format!("{e:#}"))?;
                let written = write_gpt_layout(&file, dev_len, lbs, disk_guid, &specs)
                    .map_err(|e| format!("write symmetric GPT: {e:#}"))?;
                if let Err(e) = reread_partition_table(&file) {
                    log::debug!("BLKRRPART on spare {spare_path} skipped: {e:#}");
                }
                Ok((written, false))
            })
            .await
            .map_err(|e| format!("offload GPT spare prep failed: {e}"))??;

        let tl = table.logical_bs;
        let p1 = select_member_gpt_p1(&table, self.role, old_part_uuid.as_deref())
            .ok_or_else(|| "spare GPT missing payload Partition 1".to_string())?;
        let p2 = table
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .ok_or_else(|| "spare GPT missing metadata Partition 2".to_string())?;
        let p1_start = p1.start_bytes(tl);
        let p1_len = p1.len_bytes(tl);
        let p2_start = p2.start_bytes(tl);
        let p2_len = p2.len_bytes(tl);

        if reused_existing {
            let p2_win = WindowedDev::new(self.dev.clone(), p2_start, p2_len)
                .map_err(|e| format!("member P2 window: {e}"))?;
            self.check_anchor_on(&p2_win).await?;
        }

        let p2_geom = if parity_intent_on_disk {
            parity_meta_geometry(p2_len, self.required_len, self.region_size)
                .map_err(|e| format!("parity Partition 2 geometry: {e}"))?
        } else {
            data_meta_geometry(p2_len).map_err(|e| format!("member Partition 2 geometry: {e}"))?
        };

        let mut relock_extra: Option<(UringDev, PathBuf)> = None;
        let mut new_intent_inode: Option<(u16, (u64, u64))> = None;
        let intent = match self.dref {
            DiskRef::Data(_) => None,
            DiskRef::Parity(j) => {
                let member_iparams = self.member_iparams();
                let log = if parity_intent_on_disk {
                    if self.resuming {
                        let open_win = self.metered_intent(
                            self.dev.clone(),
                            p2_start,
                            p2_geom.intent_window_len(),
                        )?;
                        match open_parity_intent(
                            open_win,
                            self.state.array_guid.uuid16(),
                            Some(&member_iparams),
                        )
                        .await
                        .map_err(|e| format!("open resumed parity spare intent log: {e}"))?
                        {
                            Some(existing) => existing,
                            None => {
                                let fmt_win = self.metered_intent(
                                    self.dev.clone(),
                                    p2_start,
                                    p2_geom.intent_window_len(),
                                )?;
                                format_parity_intent(fmt_win, &member_iparams)
                                    .await
                                    .map_err(|e| format!("format parity spare intent log: {e}"))?
                            }
                        }
                    } else {
                        let intent_win = self.metered_intent(
                            self.dev.clone(),
                            p2_start,
                            p2_geom.intent_window_len(),
                        )?;
                        format_parity_intent(intent_win, &member_iparams)
                            .await
                            .map_err(|e| format!("format parity spare intent log: {e}"))?
                    }
                } else {
                    let (log, ext_relock, ino) = self
                        .prepare_external_or_clean_intent(j, &member_iparams)
                        .await?;
                    relock_extra = ext_relock;
                    new_intent_inode = ino;
                    log
                };
                Some(log)
            }
        };

        if !self.resuming {
            let p2_win = WindowedDev::new(self.dev.clone(), p2_start, p2_len)
                .map_err(|e| format!("member P2 window: {e}"))?;
            write_member_anchor_v2(
                &p2_win,
                &p2_geom,
                self.state.array_guid,
                self.spare_guid,
                self.role,
            )
            .await
            .map_err(|e| format!("write v2 anchor: {e}"))?;
        }

        let member_dev = self.metered_payload(p1_start, self.required_len)?;
        let identity = DataDiskIdentity {
            dev_len_bytes: p1_len,
            part_uuid: Some(p1.part_uuid_str()),
            gpt_disk_guid: Some(table.disk_guid_str()),
            hw_ids: Vec::new(),
            fs_sig: None,
            file_hint: None,
        };
        let prepared = PreparedSpare {
            fanout_meta: Some((UringSlice::new(self.dev.clone(), p2_start, p2_len), p2_geom)),
            new_tail_geom: Some(p2_geom),
            new_identity: Some(identity),
            new_io_offset: 0,
            payload_offset: p1_start,
            meta_path: None,
            relock_extra,
            new_intent_inode,
        };
        Ok((member_dev, intent, prepared))
    }

    async fn prep_external(&self) -> Result<(Dev, Option<IntentLog<Dev>>, PreparedSpare), String> {
        let dev_len = self.dev.len_bytes();
        let lbs = self.spare_logical_bs();
        let spare_path_buf = self.spare_path_buf.clone();
        let old_io_offset = self.old_member.io_offset;
        let required_len = self.required_len;
        let old_identity = self.old_member.identity.clone();

        let (payload_offset, new_io_offset, identity) = self
            .state
            .run_offload(move || {
                inspect_existing_payload_identity(
                    &spare_path_buf,
                    dev_len,
                    lbs,
                    old_io_offset,
                    required_len,
                    old_identity.as_ref(),
                )
            })
            .await
            .map_err(|e| format!("offload external identity probe failed: {e}"))??;
        let member_dev = self.metered_payload(payload_offset, self.required_len)?;

        let mut relock_extra: Option<(UringDev, PathBuf)> = None;
        let mut new_intent_inode: Option<(u16, (u64, u64))> = None;
        let intent = match self.dref {
            DiskRef::Data(_) => None,
            DiskRef::Parity(j) => {
                let member_iparams = self.member_iparams();
                let (log, ext_relock, ino) = self
                    .prepare_external_or_clean_intent(j, &member_iparams)
                    .await?;
                relock_extra = ext_relock;
                new_intent_inode = ino;
                Some(log)
            }
        };

        let prepared = PreparedSpare {
            fanout_meta: None,
            new_tail_geom: None,
            new_identity: Some(identity),
            new_io_offset,
            payload_offset,
            meta_path: None,
            relock_extra,
            new_intent_inode,
        };
        Ok((member_dev, intent, prepared))
    }

    async fn flush_and_checkpoint(&self, cursor: u64) {
        if let Err(e) = self.dev.flush().await {
            log::warn!(
                "rebuild checkpoint flush of {} at granule {cursor} failed: {e}",
                self.disk
            );
            return;
        }
        let spare_guid = self.spare_guid;
        match self
            .state
            .config
            .commit(|m| {
                if let Some(r) = m.replacements.iter_mut().find(|r| r.new == spare_guid) {
                    r.cursor_granule = cursor;
                }
            })
            .await
        {
            Ok(seqno) => {
                log::info!(
                    "persisted rebuild checkpoint for {} at granule {cursor} (config seqno {seqno})",
                    self.disk
                );
                self.state.publish_core_snapshot();
            }
            Err(e) => {
                log::warn!(
                    "rebuild checkpoint config commit for {} at granule {cursor} failed: {e}",
                    self.disk
                );
                self.state.publish_core_snapshot();
            }
        }
    }

    /// Background rebuild driver: steps `ArrayCore::rebuild_step(16)`, honors
    /// cooperative pause/cancel between steps (never holding stripe locks),
    /// publishes full [`LiveJobSnapshot::Rebuild`] snapshots, and checkpoints
    /// `ReplacementMeta.cursor_granule` every `checkpoint_bytes` written or
    /// `checkpoint_interval` elapsed.
    async fn drive_rebuild(&self) -> RebuildRunOutcome {
        let mut last: Option<RebuildReport> = None;
        let mut last_ckpt_cursor = self.start_granule;
        let mut last_ckpt_at = Instant::now();

        loop {
            self.state
                .rebuild
                .wait_if_paused(&self.state.shutdown_flag)
                .await;
            if self.state.rebuild.is_cancelled() {
                let cancelled = self.state.core.cancel_rebuild().or(last);
                return RebuildRunOutcome::Cancelled(cancelled);
            }
            if self.state.shutdown_flag.get() {
                return RebuildRunOutcome::Interrupted(last);
            }
            match self.state.core.rebuild_step(16).await {
                Ok(r) => {
                    let done = r.progress.done;
                    let cursor = r.progress.cursor;
                    self.state
                        .rebuild
                        .publish_snapshot(LiveJobSnapshot::Rebuild(r));
                    last = Some(r);
                    if done {
                        return RebuildRunOutcome::Done(last.expect("just set"));
                    }
                    let written_since_ckpt = cursor
                        .saturating_sub(last_ckpt_cursor)
                        .saturating_mul(self.granule_size);
                    if cursor > last_ckpt_cursor
                        && (written_since_ckpt >= self.state.rebuild_checkpoint_bytes
                            || last_ckpt_at.elapsed() >= self.state.rebuild_checkpoint_interval)
                    {
                        self.flush_and_checkpoint(cursor).await;
                        last_ckpt_cursor = cursor;
                        last_ckpt_at = Instant::now();
                    }
                }
                Err(e) => return RebuildRunOutcome::Failed(last, e),
            }
        }
    }

    /// Run the whole replacement, invoking `on_accept` as soon as
    /// `prep_and_swap` accepts or rejects (BEFORE driving the background
    /// rebuild loop).
    pub(crate) async fn run(self, on_accept: impl FnOnce(Result<(), String>)) {
        let mut prepared = match self.prep_and_swap().await {
            Err(e) => {
                self.state.rebuild.abort();
                on_accept(Err(e));
                return;
            }
            Ok(prepared) => {
                let initial = RebuildReport {
                    target: self.dref,
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Granules,
                        cursor: self.start_granule,
                        total: self.total_granules,
                        done: false,
                    },
                    read_errors: 0,
                };
                self.state
                    .rebuild
                    .publish_snapshot(LiveJobSnapshot::Rebuild(initial));
                self.state.check_state_transition();
                self.state.publish_core_snapshot();
                self.state.peek.record_transition(
                    Severity::Info,
                    EventKind::JobStarted {
                        op: OpKind::Rebuild,
                    },
                    true,
                );
                on_accept(Ok(()));
                prepared
            }
        };

        let outcome = self.drive_rebuild().await;
        let zero_report = || RebuildReport {
            target: self.dref,
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Granules,
                cursor: self.start_granule,
                total: self.total_granules,
                done: false,
            },
            read_errors: 0,
        };
        let ReplaceJob {
            state,
            disk,
            role,
            old_guid,
            spare_guid,
            dev,
            spare_path_buf,
            spare_path,
            required_len,
            ..
        } = self;
        let dev_path = spare_path.clone();
        let spare_inode = dev.dev_inode();
        let (report, error, aborted) = match outcome {
            RebuildRunOutcome::Done(report) => {
                if role == MemberRole::Data
                    && let Some(ref mut id) = prepared.new_identity
                {
                    let payload_offset = prepared.payload_offset;
                    let fs_sig = state
                        .run_offload(move || {
                            std::fs::File::open(&spare_path_buf)
                                .ok()
                                .and_then(|f| probe_fs_sig_at(&f, payload_offset, required_len))
                        })
                        .await
                        .ok()
                        .flatten();
                    id.fs_sig = fs_sig;
                }

                if let Some((slice, geom)) = prepared.fanout_meta {
                    state.config.add_to_fanout(spare_guid, slice, geom);
                }
                let new_tail_geom = prepared.new_tail_geom;
                let new_identity = prepared.new_identity;
                let new_io_offset = prepared.new_io_offset;
                let commit = state
                    .config
                    .commit(|m| {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == old_guid) {
                            mm.guid = spare_guid;
                            mm.state = MemberState::Ok;
                            mm.tail_geom = new_tail_geom;
                            mm.usable_bytes = required_len;
                            mm.io_offset = new_io_offset;
                            mm.identity = new_identity.clone();
                        }
                        m.replacements.retain(|r| r.new != spare_guid);
                    })
                    .await;
                let err = match commit {
                    Ok(seqno) => {
                        state.config.replace_dev_path(
                            old_guid,
                            spare_guid,
                            spare_path,
                            prepared.meta_path,
                            spare_inode,
                        );
                        state.failure_reasons.borrow_mut().remove(&old_guid);
                        log::info!("rebuild of {disk} complete (config seqno {seqno})");
                        None
                    }
                    Err(e) => {
                        // If Phase 2 already committed `spare_guid` on at least
                        // one replica before returning a non-fatal error, keep
                        // `dev_paths` aligned with the refreshed cache.
                        if state.config.current().0.member(spare_guid).is_some() {
                            state.config.replace_dev_path(
                                old_guid,
                                spare_guid,
                                spare_path,
                                prepared.meta_path,
                                spare_inode,
                            );
                            state.failure_reasons.borrow_mut().remove(&old_guid);
                        }
                        log::error!("rebuild of {disk} complete but the config commit failed: {e}");
                        Some(format!(
                            "rebuild completed but the config commit failed: {e}"
                        ))
                    }
                };
                (report, err, false)
            }
            RebuildRunOutcome::Cancelled(last) => {
                // Drop spare fd and roll back ReplacementMeta via ConfigMirror.
                drop(dev);
                drop(prepared);
                if let Err(e) = state
                    .config
                    .commit(|m| m.replacements.retain(|r| r.new != spare_guid))
                    .await
                {
                    log::error!(
                        "rebuild of {disk} cancelled but ReplacementMeta rollback failed: {e}"
                    );
                }
                log::info!("rebuild of {disk} cancelled; member remains failed");
                (
                    last.unwrap_or_else(zero_report),
                    Some("rebuild cancelled".into()),
                    true,
                )
            }
            RebuildRunOutcome::Interrupted(last) => {
                log::info!(
                    "rebuild of {disk} interrupted by shutdown; resumes from checkpoint on next start"
                );
                (
                    last.unwrap_or_else(zero_report),
                    Some("rebuild interrupted by shutdown".into()),
                    true,
                )
            }
            RebuildRunOutcome::Failed(last, e) => {
                log::error!(
                    "rebuild of {disk} failed: {e} (run replace again with a fresh device)"
                );
                (last.unwrap_or_else(zero_report), Some(e.to_string()), false)
            }
        };
        let event_err = if aborted { None } else { error.clone() };
        state.rebuild.finish(Some(RebuildSummary {
            disk,
            dev_path,
            report,
            duration_ms: state.rebuild.elapsed_ms(),
            error,
        }));
        state.check_state_transition();
        state.publish_core_snapshot();
        state.peek.record_transition(
            if event_err.is_some() {
                Severity::Error
            } else if aborted {
                Severity::Warn
            } else {
                Severity::Info
            },
            EventKind::JobFinished {
                op: OpKind::Rebuild,
                error: event_err,
                aborted,
            },
            true,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_spare_geometry_blocking(
    metadata_mode: MetadataMode,
    role: MemberRole,
    spare_path_buf: &Path,
    dev_len: u64,
    lbs: u64,
    required_len: u64,
    region_size: u64,
    self_replace: bool,
    resuming: bool,
    old_io_offset: u64,
    old_part_uuid: Option<&str>,
    array_name: &str,
    has_meta_path: bool,
    parity_intent_on_disk: bool,
) -> Result<(), String> {
    match metadata_mode {
        MetadataMode::Gpt => {
            if self_replace && has_meta_path {
                let avail = dev_len.saturating_sub(old_io_offset);
                if avail < required_len {
                    return Err(format!(
                        "reattach Partition 1 too small: {avail} < {required_len}"
                    ));
                }
                return Ok(());
            }
            if (self_replace || resuming)
                && !is_block_partition(spare_path_buf)
                && let Ok(f) = std::fs::File::open(spare_path_buf)
                && let Some(gpt) = read_gpt_any_lbs(&f, dev_len, lbs)
                && member_gpt_is_reusable(
                    &gpt,
                    role,
                    required_len,
                    region_size,
                    parity_intent_on_disk,
                    old_part_uuid,
                )
            {
                return Ok(());
            }
            if is_block_partition(spare_path_buf) {
                return Err(format!(
                    "replacement device {} is a partition node; --mode gpt requires a whole disk \
                     for symmetric Partition 1 + Partition 2",
                    spare_path_buf.display()
                ));
            }
            let p1_label = match role {
                MemberRole::Data => format!("ferraid-data-{array_name}"),
                MemberRole::Parity => format!("ferraid-parity-{array_name}"),
            };
            let specs = plan_member_gpt(
                dev_len,
                lbs,
                role,
                &p1_label,
                array_name,
                MEMBER_META_TAIL_BYTES,
            )
            .map_err(|e| {
                format!(
                    "replacement GPT disk too small ({dev_len} bytes) for Partition 1 \
                     ({required_len} bytes) + 16 MiB Partition 2 metadata: {e:#}"
                )
            })?;
            let p1_len = specs[0].len_bytes(lbs);
            let p2_len = specs[1].len_bytes(lbs);
            if p1_len < required_len {
                return Err(format!(
                    "replacement GPT disk too small: Partition 1 is {p1_len} bytes, \
                     {required_len} required"
                ));
            }
            let p2_ok = if parity_intent_on_disk {
                parity_meta_geometry(p2_len, required_len, region_size).is_ok()
            } else {
                data_meta_geometry(p2_len).is_ok()
            };
            if !p2_ok {
                return Err(format!(
                    "replacement GPT Partition 2 ({p2_len} bytes) cannot hold metadata"
                ));
            }
        }
        MetadataMode::External => {
            let avail = existing_data_usable(spare_path_buf, dev_len, lbs, old_io_offset);
            if avail < required_len {
                return Err(format!(
                    "replacement External device too small: {avail} usable bytes, \
                     {required_len} required"
                ));
            }
        }
    }
    Ok(())
}

fn is_block_partition(path: &Path) -> bool {
    let Ok(md) = std::fs::metadata(path) else {
        return false;
    };
    if !md.file_type().is_block_device() {
        return false;
    }
    let rdev = md.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    PathBuf::from(format!("/sys/dev/block/{maj}:{min}/partition")).exists()
}

fn read_gpt_any_lbs(file: &std::fs::File, dev_len: u64, lbs: u64) -> Option<GptTable> {
    if let Ok(Some(g)) = read_gpt(file, dev_len, lbs) {
        return Some(g);
    }
    if lbs == 512
        && let Ok(Some(g)) = read_gpt(file, dev_len, 4096)
    {
        return Some(g);
    }
    None
}

fn existing_data_usable(path: &Path, dev_len: u64, lbs: u64, io_offset: u64) -> u64 {
    if io_offset == 0
        && !is_block_partition(path)
        && let Ok(f) = std::fs::File::open(path)
        && let Some(gpt) = read_gpt_any_lbs(&f, dev_len, lbs)
        && let Some(p1) = gpt.partition(1)
    {
        return p1.len_bytes(gpt.logical_bs);
    }
    dev_len.saturating_sub(io_offset)
}

fn select_member_gpt_p1<'a>(
    table: &'a GptTable,
    role: MemberRole,
    expected_part_uuid: Option<&str>,
) -> Option<&'a GptPartition> {
    if let Some(pu) = expected_part_uuid
        && let Some(p) = table.partitions.iter().find(|p| {
            p.type_guid != FERRAID_META_TYPE_GUID_BYTES
                && p.part_uuid_str().eq_ignore_ascii_case(pu)
        })
    {
        return Some(p);
    }
    if role == MemberRole::Parity {
        let p1s = table.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES);
        if p1s.len() == 1 {
            return Some(p1s[0]);
        }
    }
    table
        .partition(1)
        .filter(|p| p.type_guid != FERRAID_META_TYPE_GUID_BYTES)
}

fn member_gpt_is_reusable(
    table: &GptTable,
    role: MemberRole,
    required_len: u64,
    region_size: u64,
    parity_intent_on_disk: bool,
    expected_part_uuid: Option<&str>,
) -> bool {
    let Some(p1) = select_member_gpt_p1(table, role, expected_part_uuid) else {
        return false;
    };
    let p2s = table.find_by_type(&FERRAID_META_TYPE_GUID_BYTES);
    if p2s.len() != 1 {
        return false;
    }
    let tl = table.logical_bs;
    let p2_len = p2s[0].len_bytes(tl);
    let p2_ok = if parity_intent_on_disk {
        parity_meta_geometry(p2_len, required_len, region_size).is_ok()
    } else {
        data_meta_geometry(p2_len).is_ok()
    };
    p1.len_bytes(tl) >= required_len && p2_ok
}

fn inspect_existing_payload_identity(
    path: &Path,
    dev_len: u64,
    lbs: u64,
    io_offset: u64,
    required_len: u64,
    prior_id: Option<&DataDiskIdentity>,
) -> Result<(u64, u64, DataDiskIdentity), String> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let file = std::fs::File::open(&canon)
        .map_err(|e| format!("open spare {} for identity probe: {e}", canon.display()))?;
    let is_block = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", canon.display()))?
        .file_type()
        .is_block_device();
    let is_part = is_block && is_block_partition(&canon);

    if io_offset == 0
        && !is_part
        && let Some(gpt) = read_gpt_any_lbs(&file, dev_len, lbs)
        && let Some(p1) = gpt.partition(1)
    {
        let p1_start = p1.start_bytes(gpt.logical_bs);
        let p1_len = p1.len_bytes(gpt.logical_bs);
        if p1_len >= required_len {
            let id = DataDiskIdentity {
                dev_len_bytes: p1_len,
                part_uuid: Some(p1.part_uuid_str()),
                gpt_disk_guid: Some(gpt.disk_guid_str()),
                hw_ids: Vec::new(),
                fs_sig: None,
                file_hint: None,
            };
            return Ok((p1_start, 0, id));
        }
    }

    let end = io_offset
        .checked_add(required_len)
        .ok_or_else(|| "spare payload range overflow".to_string())?;
    if end > dev_len {
        return Err(format!(
            "replacement device {} too small: need {end} bytes, have {dev_len}",
            canon.display()
        ));
    }

    let mut part_uuid = None;
    let mut gpt_disk_guid = None;
    let mut hw_ids = Vec::new();
    if is_block {
        let md = file.metadata().map_err(|e| format!("stat: {e}"))?;
        let rdev = md.rdev();
        let maj = libc::major(rdev);
        let min = libc::minor(rdev);
        if is_part
            && let Ok(part_num) =
                std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
                    .and_then(|s| s.trim().parse::<u32>().map_err(std::io::Error::other))
            && let Ok(parent_dev) =
                std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/../dev"))
            && let Some((pmaj, pmin)) = parent_dev.trim().split_once(':')
            && let Ok(uevent) =
                std::fs::read_to_string(format!("/sys/dev/block/{pmaj}:{pmin}/uevent"))
            && let Some(devname) = uevent.lines().find_map(|l| l.strip_prefix("DEVNAME="))
            && let Ok(pf) = std::fs::File::open(PathBuf::from("/dev").join(devname.trim()))
            && let Ok(pgeo) = backing_geometry(&pf)
            && let Some(gpt) = read_gpt_any_lbs(&pf, pgeo.size_bytes, 1u64 << pgeo.logical_bs_shift)
            && let Some(part) = gpt.partition(part_num)
        {
            part_uuid = Some(part.part_uuid_str());
            gpt_disk_guid = Some(gpt.disk_guid_str());
        }
        if let Ok(entries) = std::fs::read_dir(crate::storage::discovery::DEFAULT_SCAN_DIR) {
            for e in entries.flatten() {
                if let Ok(c) = std::fs::canonicalize(e.path())
                    && let Ok(m) = std::fs::metadata(&c)
                    && m.file_type().is_block_device()
                    && m.rdev() == rdev
                {
                    hw_ids.push(e.file_name().to_string_lossy().into_owned());
                }
            }
            hw_ids.sort();
            hw_ids.dedup();
        }
    }

    let file_hint =
        if !is_block && part_uuid.is_none() && gpt_disk_guid.is_none() && hw_ids.is_empty() {
            Some(canon.display().to_string())
        } else if part_uuid.is_none() && gpt_disk_guid.is_none() && hw_ids.is_empty() {
            prior_id.and_then(|p| p.file_hint.clone())
        } else {
            None
        };

    let id = DataDiskIdentity {
        dev_len_bytes: dev_len,
        part_uuid,
        gpt_disk_guid,
        hw_ids,
        fs_sig: None,
        file_hint,
    };
    Ok((io_offset, io_offset, id))
}

fn probe_fs_sig_at(file: &std::fs::File, base: u64, len: u64) -> Option<FsSignature> {
    let read_at = |rel: u64, dst: &mut [u8]| -> bool {
        let Some(end) = rel.checked_add(dst.len() as u64) else {
            return false;
        };
        if end > len {
            return false;
        }
        let Some(abs) = base.checked_add(rel) else {
            return false;
        };
        file.read_exact_at(dst, abs).is_ok()
    };
    let mut xfs = [0u8; 48];
    if read_at(0, &mut xfs) && &xfs[0..4] == b"XFSB" {
        let uuid: [u8; 16] = xfs[32..48].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Xfs,
            uuid: format_uuid_be(&uuid),
        });
    }
    let mut ext = [0u8; 120];
    if read_at(1024, &mut ext) && u16::from_le_bytes([ext[56], ext[57]]) == 0xEF53 {
        let uuid: [u8; 16] = ext[104..120].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Ext4,
            uuid: format_uuid_be(&uuid),
        });
    }
    let mut btrfs = [0u8; 72];
    if read_at(65536, &mut btrfs) && &btrfs[64..72] == b"_BHRfS_M" {
        let fsid: [u8; 16] = btrfs[32..48].try_into().unwrap();
        return Some(FsSignature {
            kind: FsKind::Btrfs,
            uuid: format_uuid_be(&fsid),
        });
    }
    None
}

enum RebuildRunOutcome {
    Done(RebuildReport),
    Cancelled(Option<RebuildReport>),
    Interrupted(Option<RebuildReport>),
    Failed(Option<RebuildReport>, ArrayError),
}
