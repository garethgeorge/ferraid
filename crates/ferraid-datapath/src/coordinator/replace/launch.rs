//! Target classification, self-member release, slot claiming, and offloaded
//! replacement/reattach/resume launch on `ferraid-coord`.

use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, PayloadPartUuid};
use ferraid_proto::status::JobHandle;

use super::super::CoordState;
use super::super::boot::MatchedResumeSpare;
use super::super::faults::check_member_failed_health;
use super::super::jobs::BackgroundJob;
use super::super::mailbox::wake_doorbell;
use super::{ReplaceJob, ReplaceParams};
use crate::disk::device::{
    BackingOpenError, ExclusiveBacking, ReadWrite, open_exclusive_backing, open_inspect_backing,
};
use crate::disk::preflight::{
    InspectedDevice, PreflightOpts, TargetRole, VerifiedTarget, preflight_locked_backing,
    verify_locked_inspected,
};

/// Exclusively opened and classified replacement target, witnessed strictly
/// from the held fd's `(st_dev, st_ino)` (zero pre-open `stat` TOCTOU).
pub(in crate::coordinator) enum PreparedReplaceTarget {
    /// Held fd matches the failed member's recorded `(st_dev, st_ino)`.
    SelfMember(VerifiedTarget<ReadWrite>),
    /// Held fd is a distinct spare device that passed preflight.
    Spare(VerifiedTarget<ReadWrite>),
}

/// Outcome of the initial offloaded open in `spawn_replace_with_offloaded_prep`.
enum InitialReplaceOpen {
    /// Exclusively opened and verified on the first attempt.
    Ready(PreparedReplaceTarget),
    /// Exclusive open hit lock contention while this coordinator still holds
    /// the failed member's config replica or draining inflight handle, and
    /// lockless `open_inspect_backing` confirmed from the held fd that `path`
    /// matches `old_inode`. Caller persists `Failed`, drops `old_pu`'s
    /// replica, drains inflight, and reopens exclusively (re-verifying the
    /// reopened fd's `(st_dev, st_ino)`).
    NeedsSelfRelease,
}

pub(in crate::coordinator) enum ReplaceMode {
    Replace {
        path: PathBuf,
        force: bool,
        pre_verified: Option<Box<PreparedReplaceTarget>>,
    },
    Reattach,
}

pub(in crate::coordinator) fn file_dev_inode(file: &std::fs::File) -> Option<(u64, u64)> {
    file.metadata().ok().map(|md| (md.dev(), md.ino()))
}

pub(in crate::coordinator) fn verify_classified_target(
    path: PathBuf,
    backing: ExclusiveBacking<ReadWrite>,
    inspected: Option<InspectedDevice>,
    is_self: bool,
    role: MemberRole,
    force: bool,
) -> Result<PreparedReplaceTarget, String> {
    if is_self {
        let verified =
            VerifiedTarget::for_existing_member(path, backing).map_err(|e| format!("{e:#}"))?;
        Ok(PreparedReplaceTarget::SelfMember(verified))
    } else {
        let target_role = match role {
            MemberRole::Data => TargetRole::DataReplace,
            MemberRole::Parity => TargetRole::Parity,
        };
        let opts = PreflightOpts {
            adopt: false,
            force,
        };
        let verified = match inspected {
            Some(inspected) => verify_locked_inspected(backing, inspected, target_role, opts),
            None => preflight_locked_backing(&path, backing, target_role, opts),
        }
        .map_err(|e| format!("{e:#}"))?;
        Ok(PreparedReplaceTarget::Spare(verified))
    }
}

pub(in crate::coordinator) fn classify_and_verify_exclusive(
    path: PathBuf,
    backing: ExclusiveBacking<ReadWrite>,
    old_inode: Option<(u64, u64)>,
    role: MemberRole,
    force: bool,
    is_reattach: bool,
) -> Result<PreparedReplaceTarget, String> {
    let target_inode = file_dev_inode(backing.as_file());
    if is_reattach && old_inode.is_some() && target_inode != old_inode {
        return Err(format!(
            "reattach target {} changed identity (device/inode drift); \
             refusing replacement",
            path.display()
        ));
    }
    let is_self = target_inode.is_some() && target_inode == old_inode;
    verify_classified_target(path, backing, None, is_self, role, force)
}

impl CoordState {
    pub(in crate::coordinator) fn replace_job_slot(&self, role: MemberRole) -> &BackgroundJob {
        match role {
            MemberRole::Data => &self.jobs.rebuild,
            MemberRole::Parity => &self.jobs.sync_parity,
        }
    }

    pub(in crate::coordinator) fn claim_replace_slot(
        &self,
        role: MemberRole,
    ) -> Result<u64, String> {
        if self.jobs.rebuild.running() || self.jobs.sync_parity.running() {
            return Err("another rebuild or parity sync is already running".into());
        }
        let slot = self.replace_job_slot(role);
        let id = self
            .jobs
            .try_begin(slot)
            .ok_or_else(|| "another rebuild or parity sync is already running".to_string())?;
        if role == MemberRole::Parity {
            slot.set_cancellable(true);
        }
        Ok(id)
    }

    pub(in crate::coordinator) fn abort_replace_and_resume_boot_chain(
        self: &Rc<Self>,
        role: MemberRole,
    ) {
        self.replace_job_slot(role).abort();
        self.maybe_start_next_pending_boot_job();
    }

    pub(in crate::coordinator) fn start_replace(
        self: &Rc<Self>,
        disk: String,
        mode: ReplaceMode,
        reply: impl FnOnce(Result<JobHandle, String>) + 'static,
    ) {
        let is_reattach = matches!(mode, ReplaceMode::Reattach);
        let op = if is_reattach { "reattach" } else { "replace" };
        if let Err(e) = self.begin_online_mutation(op) {
            reply(Err(e));
            return;
        }
        let resolved = match self.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let role = resolved.2;
        if let Err(e) = self.claim_replace_slot(role) {
            reply(Err(e));
            return;
        }
        let (path, force, pre_verified) = match mode {
            ReplaceMode::Replace {
                path,
                force,
                pre_verified,
            } => (path, force, pre_verified.map(|v| *v)),
            ReplaceMode::Reattach => match self.dev_path(resolved.1).map(PathBuf::from) {
                Some(p) => (p, false, None),
                None => {
                    self.abort_replace_and_resume_boot_chain(role);
                    reply(Err(format!(
                        "member '{disk}' has no recorded device path (it was assembled absent); \
                         use `replace` with an explicit device"
                    )));
                    return;
                }
            },
        };
        self.spawn_replace_with_offloaded_prep(
            disk,
            resolved,
            path,
            force,
            is_reattach,
            pre_verified,
            reply,
        );
    }

    /// Persist `MemberState::Failed`, drop the failed member's config replica,
    /// and drain any remaining failed-disk inflight I/O before reusing its own
    /// backing device.
    async fn prepare_self_member_release(
        &self,
        disk: &str,
        dref: DiskRef,
        old_guid: Guid,
    ) -> Result<(), String> {
        self.ensure_member_failed_persisted(disk, old_guid).await?;
        if let Some(old_pu) = PayloadPartUuid::try_new(old_guid) {
            self.config.lock().await.remove_replica(old_pu);
        }
        self.drain_failed_disk_inflight(dref).await;
        Ok(())
    }

    /// Wait briefly for any in-flight IO on a newly failed member to release
    /// its cloned `UringDev` handle before reopening the device exclusively.
    pub(in crate::coordinator) async fn drain_failed_disk_inflight(&self, dref: DiskRef) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let inflight = self
                .core
                .disk_metrics()
                .into_iter()
                .find(|&(d, _)| d == dref)
                .map_or(0, |(_, m)| m.inflight);
            if inflight == 0 {
                break;
            }
            wake_doorbell(
                Arc::clone(&self.doorbell),
                smol::Timer::after(Duration::from_millis(5)),
            )
            .await;
        }
    }

    /// Offload blocking backing-device open + `flock` and spare preflight via
    /// `smol::unblock`, classify [`PreparedReplaceTarget`] strictly from the
    /// held fd's `(st_dev, st_ino)`, and drive [`ReplaceJob::run`] cleanly on
    /// the coordinator executor.
    #[allow(clippy::too_many_arguments)]
    fn spawn_replace_with_offloaded_prep(
        self: &Rc<Self>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        path: PathBuf,
        force: bool,
        is_reattach: bool,
        pre_verified: Option<PreparedReplaceTarget>,
        reply: impl FnOnce(Result<JobHandle, String>) + 'static,
    ) {
        let state = Rc::clone(self);
        self.spawn(async move {
            let prep: Result<(ReplaceJob, VerifiedTarget<ReadWrite>), String> = async {
                let (dref, old_guid, role) = resolved;
                check_member_failed_health(state.core.disk_health(dref), &disk)?;

                let (prepared, already_released) = if let Some(verified) = pre_verified {
                    (verified, false)
                } else {
                    let old_inode = state.dev_inode(old_guid);
                    let old_pu = PayloadPartUuid::try_new(old_guid);
                    let self_holds_old = (state.config.disk_replica_count() > 0
                        && old_pu.is_some_and(|pu| {
                            state
                                .config
                                .current()
                                .0
                                .member(pu)
                                .is_some_and(|m| m.meta_part_uuid.is_some())
                        }))
                        || state
                            .core
                            .disk_metrics()
                            .into_iter()
                            .find(|&(d, _)| d == dref)
                            .is_some_and(|(_, m)| m.inflight > 0);
                    let path_bg = path.clone();

                    let initial = state
                        .run_offload(move || -> Result<InitialReplaceOpen, String> {
                            match open_exclusive_backing::<ReadWrite>(&path_bg) {
                                Ok(backing) => classify_and_verify_exclusive(
                                    path_bg,
                                    backing,
                                    old_inode,
                                    role,
                                    force,
                                    is_reattach,
                                )
                                .map(InitialReplaceOpen::Ready),
                                Err(open_err) => {
                                    let is_contention = open_err.chain().any(|c| {
                                        c.downcast_ref::<BackingOpenError>()
                                            .is_some_and(BackingOpenError::is_lock_contention)
                                    });
                                    if is_contention
                                        && old_inode.is_some()
                                        && let Ok(inspect) = open_inspect_backing(&path_bg)
                                    {
                                        let target_inode = file_dev_inode(inspect.as_file());
                                        if target_inode == old_inode && self_holds_old {
                                            return Ok(InitialReplaceOpen::NeedsSelfRelease);
                                        }
                                        if is_reattach && target_inode != old_inode {
                                            return Err(format!(
                                                "reattach target {} changed identity (device/inode drift); \
                                                 refusing replacement",
                                                path_bg.display()
                                            ));
                                        }
                                    }
                                    Err(format!("{open_err:#}"))
                                }
                            }
                        })
                        .await
                        .map_err(|e| format!("offload spare preflight failed: {e}"))??;

                    match initial {
                        InitialReplaceOpen::Ready(prepared) => (prepared, false),
                        InitialReplaceOpen::NeedsSelfRelease => {
                            state
                                .prepare_self_member_release(&disk, dref, old_guid)
                                .await?;
                            let path_reopen = path.clone();
                            let reopened = state
                                .run_offload(move || -> Result<PreparedReplaceTarget, String> {
                                    let backing = open_exclusive_backing::<ReadWrite>(&path_reopen)
                                        .map_err(|e| format!("{e:#}"))?;
                                    classify_and_verify_exclusive(
                                        path_reopen,
                                        backing,
                                        old_inode,
                                        role,
                                        force,
                                        is_reattach,
                                    )
                                })
                                .await
                                .map_err(|e| format!("offload spare preflight failed: {e}"))??;
                            (reopened, true)
                        }
                    }
                };
                if !already_released && matches!(prepared, PreparedReplaceTarget::SelfMember(_)) {
                    state
                        .prepare_self_member_release(&disk, dref, old_guid)
                        .await?;
                }

                let (target, self_replace) = match prepared {
                    PreparedReplaceTarget::SelfMember(t) => (t, true),
                    PreparedReplaceTarget::Spare(t) => (t, false),
                };
                let job = ReplaceJob::new(
                    Rc::clone(&state),
                    ReplaceParams {
                        disk,
                        resolved,
                        spare_path_buf: path,
                        self_replace,
                        start_bytes: 0,
                        recompute_regions: Vec::new(),
                        expected_payload_uuid: None,
                        expected_meta_uuid: None,
                        target_intent_part_uuid: None,
                        resuming: false,
                    },
                )?;
                Ok((job, target))
            }
            .await;

            match prep {
                Ok((job, target)) => job.run(target, reply).await,
                Err(e) => {
                    state.abort_replace_and_resume_boot_chain(resolved.2);
                    reply(Err(e));
                }
            }
        });
    }

    pub(in crate::coordinator) fn start_resumed_rebuild(self: &Rc<Self>, plan: MatchedResumeSpare) {
        if self.boot.read_only || self.shutdown_flag.get() {
            return;
        }
        let role = plan.role;
        if let Err(msg) = self.claim_replace_slot(role) {
            log::warn!(
                "skipping boot resume replace for {}: {msg}",
                plan.member_label
            );
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let spare_path = plan.spare_path.clone();
            let open_res = state
                .run_offload(move || {
                    let backing = open_exclusive_backing::<ReadWrite>(&spare_path)
                        .map_err(|e| format!("{e:#}"))?;
                    VerifiedTarget::for_existing_member(spare_path, backing)
                        .map_err(|e| format!("{e:#}"))
                })
                .await
                .map_err(|e| format!("{e}"));
            let target = match open_res {
                Ok(Ok(v)) => v,
                Ok(Err(e)) | Err(e) => {
                    log::error!(
                        "could not open resumed replace spare {} for {}: {e}",
                        plan.spare_path.display(),
                        plan.member_label
                    );
                    state.abort_replace_and_resume_boot_chain(role);
                    return;
                }
            };
            let disk_name = plan.member_label.clone();
            let spare_display = plan.spare_path.clone();
            let cursor_bytes = plan.cursor_bytes;
            let job = match ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: plan.member_label,
                    resolved: (plan.dref, plan.old_guid, plan.role),
                    spare_path_buf: plan.spare_path,
                    self_replace: plan.self_replace,
                    start_bytes: cursor_bytes,
                    recompute_regions: plan.recompute_regions,
                    expected_payload_uuid: Some(plan.expected_payload_uuid),
                    expected_meta_uuid: plan.expected_meta_uuid,
                    target_intent_part_uuid: plan.new_intent_part_uuid,
                    resuming: true,
                },
            ) {
                Ok(j) => j,
                Err(e) => {
                    log::error!("could not initialize resumed replace for {disk_name}: {e}");
                    state.abort_replace_and_resume_boot_chain(role);
                    return;
                }
            };
            log::info!(
                "resuming checkpointed rebuild for {disk_name} from offset {cursor_bytes} onto {}",
                spare_display.display()
            );
            job.run(target, move |res| {
                if let Err(e) = res {
                    log::error!("resumed rebuild of {disk_name} failed to start: {e}");
                }
            })
            .await;
        });
    }
}
