//! Runtime disk-failure persistence, parity-epoch fencing, and failure
//! reconciliation on `ferraid-coord`.

use std::rc::Rc;

use ferraid_core::array::DiskHealth;
use ferraid_core::disk::CoreDiskError;
use ferraid_core::meta::{
    ArrayMeta, Guid, MemberRole, MemberRoleSpec, MemberState, PayloadPartUuid,
};
use ferraid_proto::status::{EventKind, FailureReason, Severity};

use super::{CoordState, Core};

/// Zero-sized unforgeable proof that every runtime-failed data member is
/// durably persisted as `MemberState::Failed` in `ConfigMirror` (or that zero
/// config replicas remain).
#[must_use]
pub(super) struct FailedDataPersistedProof(());

/// Zero-sized unforgeable proof that every runtime-failed `Ok | Syncing`
/// parity member is durably persisted as `MemberState::Failed` with
/// `parity_epoch += 1` in `ConfigMirror` (or that zero config replicas remain).
#[must_use]
#[derive(Clone, Copy)]
pub(super) struct FailedParityFencedProof(());

const _: () = assert!(
    std::mem::size_of::<FailedDataPersistedProof>() == 0
        && std::mem::size_of::<FailedParityFencedProof>() == 0
);

impl CoordState {
    /// Persist `MemberState::Failed` for `guids`, publish a fresh snapshot,
    /// and emit `EventKind::FailurePersisted` for every persisted member.
    ///
    /// When a `MemberState::Syncing` parity member transitions to `Failed`,
    /// its `parity_epoch` is incremented atomically in the same config commit
    /// and any stale `SyncParity` checkpoint entry in `checkpoints.state` is
    /// removed.
    ///
    /// When `only_if_active` is true, re-checks `Ok | Syncing` strictly UNDER
    /// `self.config.lock()` so concurrent flush barriers or housekeeping ticks
    /// wait for any in-flight commit and never issue redundant commits.
    pub(super) async fn persist_failed_members(
        &self,
        guids: Vec<Guid>,
        only_if_active: bool,
    ) -> Result<Option<(Vec<String>, u64)>, (Vec<String>, String)> {
        let matches_persistable =
            |s: MemberState| matches!(s, MemberState::Ok | MemberState::Syncing);
        if only_if_active {
            let (doc, _) = self.config.current();
            if !guids.iter().any(|g| {
                doc.members
                    .iter()
                    .any(|m| m.part_uuid.as_guid() == *g && matches_persistable(m.state))
            }) {
                return Ok(None);
            }
        }
        let (named, failed_syncing_pus, res) = {
            let mut guard = self.config.lock().await;
            let (doc, _) = self.config.current();
            let target: Vec<Guid> = if only_if_active {
                guids
                    .into_iter()
                    .filter(|g| {
                        doc.members
                            .iter()
                            .any(|m| m.part_uuid.as_guid() == *g && matches_persistable(m.state))
                    })
                    .collect()
            } else {
                guids
            };
            if target.is_empty() {
                return Ok(None);
            }
            let named: Vec<(String, Guid)> = doc
                .members
                .iter()
                .filter(|m| target.contains(&m.part_uuid.as_guid()))
                .map(|m| (m.label(), m.part_uuid.as_guid()))
                .collect();
            let failed_syncing_pus: Vec<(String, PayloadPartUuid)> = doc
                .members
                .iter()
                .filter(|m| {
                    m.state == MemberState::Syncing && target.contains(&m.part_uuid.as_guid())
                })
                .map(|m| (m.label(), m.part_uuid))
                .collect();
            let parity_pus: Vec<PayloadPartUuid> = doc
                .members
                .iter()
                .filter(|m| {
                    m.role() == MemberRole::Parity
                        && matches!(m.state, MemberState::Ok | MemberState::Syncing)
                        && target.contains(&m.part_uuid.as_guid())
                })
                .map(|m| m.part_uuid)
                .collect();
            if let Err(msg) = check_parity_epoch_overflow(&doc, &parity_pus) {
                return Err((named.into_iter().map(|(d, _)| d).collect(), msg));
            }
            let res = self
                .commit_config_locked(&mut guard, |m| {
                    if !parity_pus.is_empty() {
                        m.fail_parity_members_bumping_epoch(&parity_pus)
                            .expect("pre-checked parity_epoch overflow");
                    }
                    for g in &target {
                        if let Some(mm) =
                            m.members.iter_mut().find(|mm| mm.part_uuid.as_guid() == *g)
                        {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await;
            (named, failed_syncing_pus, res)
        };
        if res.is_ok() && !failed_syncing_pus.is_empty() {
            for (label, pu) in failed_syncing_pus {
                self.remove_checkpoint_offload(pu, &label).await;
            }
        }
        self.publish_snapshot();
        match res {
            Ok(seqno) => {
                for (disk, guid) in &named {
                    self.peek.emit_event(
                        Severity::Info,
                        EventKind::FailurePersisted {
                            disk: disk.clone(),
                            guid: Some(*guid),
                            seqno,
                        },
                    );
                }
                Ok(Some((named.into_iter().map(|(d, _)| d).collect(), seqno)))
            }
            Err(e) => Err((named.into_iter().map(|(d, _)| d).collect(), e)),
        }
    }

    /// Record `FailureReason::IoError` and emit `EventKind::DiskFailed` once
    /// for each runtime-failed member in `guids`.
    pub(super) fn record_runtime_disk_failures(&self, guids: &[Guid]) {
        if guids.is_empty() {
            return;
        }
        let disk_metrics = self.core.disk_metrics();
        for m in self.member_statuses() {
            if !guids.contains(&m.guid) || self.failure_reason(m.guid).is_some() {
                continue;
            }
            let err_str = disk_metrics
                .iter()
                .find(|&&(d, _)| d == m.dref)
                .and_then(|&(_, mm)| mm.last_error)
                .map(format_core_disk_error);
            self.set_failure_reason(m.guid, FailureReason::IoError);
            self.peek.emit_event(
                Severity::Error,
                EventKind::DiskFailed {
                    disk: m.label(),
                    guid: Some(m.guid),
                    reason: FailureReason::IoError,
                    error: err_str,
                },
            );
        }
    }

    /// Return member GUIDs of data disks that are `Failed`/`Absent` in
    /// `ArrayCore` while `self.config` still records `MemberState::Ok`.
    /// Zero-allocation in steady state (when all failures are persisted).
    pub(super) fn unpersisted_failed_data_guids(&self) -> Vec<Guid> {
        self.config.unpersisted_failed_data_guids(|idx| {
            matches!(
                self.core.data_health(idx),
                Some(DiskHealth::Failed | DiskHealth::Absent)
            )
        })
    }

    /// Shared persistence barrier for runtime/admin member failures:
    /// optionally records runtime failure events, attempts a locked
    /// `only_if_active` commit, returns `Err` when any config replica remains
    /// (`total_replica_count() > 0`), and logs-and-proceeds with zero replicas.
    async fn ensure_members_failed_persisted(
        &self,
        guids: Vec<Guid>,
        record_runtime: bool,
        kind_or_disk: &str,
    ) -> Result<(), String> {
        if guids.is_empty() {
            return Ok(());
        }
        if record_runtime {
            self.record_runtime_disk_failures(&guids);
        }
        match Box::pin(self.persist_failed_members(guids, true)).await {
            Ok(_) => Ok(()),
            Err((named, e)) => {
                let what = if record_runtime {
                    format!("{kind_or_disk} member(s) {named:?}")
                } else {
                    format!("state for '{kind_or_disk}'")
                };
                if self.config.total_replica_count() > 0 {
                    if record_runtime {
                        self.transitions.set_pending_failure_persist(true);
                    }
                    Err(format!("could not persist failed {what}: {e}"))
                } else {
                    log::warn!(
                        "could not persist failed {what} with zero remaining config replicas \
                         (proceeding): {e}"
                    );
                    Ok(())
                }
            }
        }
    }

    /// Non-committing check returning [`FailedDataPersistedProof`] iff every
    /// runtime-failed data member is already persisted in `ConfigMirror`
    /// (zero allocations and zero locks in steady state).
    pub(super) fn try_prove_failed_data_persisted(&self) -> Option<FailedDataPersistedProof> {
        self.unpersisted_failed_data_guids()
            .is_empty()
            .then_some(FailedDataPersistedProof(()))
    }

    /// Failed-parity persistence barrier for `ClearJob`'s `ParityTail`
    /// checkpoints: if any `Ok | Syncing` parity member is `Failed` or `Absent`
    /// in `ArrayCore` while `self.config` still records `Ok | Syncing`, persist
    /// `MemberState::Failed` + `parity_epoch += 1` to `ConfigMirror` BEFORE
    /// advancing a `ParityTail` checkpoint past `existing_cover`, so a power
    /// cut cannot let a stale unzeroed parity return `Ok` with a clean tail.
    pub(super) async fn ensure_failed_parity_persisted(
        &self,
    ) -> Result<FailedParityFencedProof, String> {
        let stale_guids: Vec<Guid> = {
            let (doc, _) = self.config.current();
            unpersisted_failed_parity_pus(&doc, &self.core)
                .into_iter()
                .map(PayloadPartUuid::as_guid)
                .collect()
        };
        self.ensure_members_failed_persisted(stale_guids, true, "parity")
            .await?;
        Ok(FailedParityFencedProof(()))
    }

    /// Failed-data persistence barrier for `VdevOp::Flush` and clean-shutdown
    /// `on_settle`: if any data vdev is `Failed` or `Absent` in `ArrayCore`
    /// while `self.config.current().0` still shows `MemberState::Ok`, flush
    /// `MemberState::Failed` to `ConfigMirror` BEFORE acknowledging the flush
    /// or clearing dirty bits via `core.settle()`, so a degraded write cannot
    /// be wiped if a stale failed disk returns after power loss or clean reboot.
    ///
    /// Zero allocations and zero locks once persisted (or while all data disks
    /// are healthy). Returns `Err` iff persistence fails while at least one
    /// config replica remains (`total_replica_count() > 0`).
    pub(super) async fn ensure_failed_data_persisted(
        &self,
    ) -> Result<FailedDataPersistedProof, String> {
        self.ensure_members_failed_persisted(self.unpersisted_failed_data_guids(), true, "data")
            .await?;
        Ok(FailedDataPersistedProof(()))
    }

    /// Ensure `guid` is durably marked `MemberState::Failed` before dropping
    /// its config replica or writing `checkpoints.state`.
    pub(super) async fn ensure_member_failed_persisted(
        &self,
        disk: &str,
        guid: Guid,
    ) -> Result<(), String> {
        self.ensure_members_failed_persisted(vec![guid], false, disk)
            .await
    }

    /// Reconcile runtime disk failures detected by `ArrayCore` into durable
    /// `ConfigMirror` `MemberState::Failed` entries.
    ///
    /// Gated behind `needs_failure_reconcile` (monotonic `ArrayCore`
    /// `health_transition_gen` or a pending retry from a failed `config.commit`)
    /// so healthy 1 s housekeeping ticks perform zero heap allocations while
    /// equal-count `fail -> replace -> fail` sequences can never alias.
    pub(super) fn reconcile_failed_members(self: &Rc<Self>) {
        let health_gen = self.core.health_transition_gen();
        if !self.transitions.needs_failure_reconcile(health_gen) {
            return;
        }
        if self.config.commit_in_flight() {
            return;
        }
        let stale_guids: Vec<Guid> = self
            .member_statuses()
            .into_iter()
            .filter(|m| {
                matches!(m.state, MemberState::Ok | MemberState::Syncing)
                    && self.core.disk_health(m.dref) == Some(DiskHealth::Failed)
            })
            .map(|m| m.guid)
            .collect();
        self.transitions.record_reconciled_health_gen(health_gen);
        if stale_guids.is_empty() {
            self.transitions.set_pending_failure_persist(false);
            return;
        }
        self.record_runtime_disk_failures(&stale_guids);
        self.transitions.set_pending_failure_persist(true);
        let state = Rc::clone(self);
        self.spawn(async move {
            match state.persist_failed_members(stale_guids, true).await {
                Ok(Some((named, seqno))) => {
                    state.transitions.set_pending_failure_persist(false);
                    log::warn!(
                        "persisted runtime failure of member(s) {named:?} to the config \
                         (seqno {seqno})"
                    );
                }
                Ok(None) => {
                    state.transitions.set_pending_failure_persist(false);
                }
                Err((named, e)) => {
                    state.transitions.set_pending_failure_persist(true);
                    log::warn!(
                        "could not persist runtime failure of member(s) {named:?}: {e} \
                         (retrying on the next tick)"
                    );
                }
            }
        });
    }
}

/// Pre-check `parity_epoch.checked_add(1)` overflow for every parity member in
/// `parity_pus` before entering a `ConfigMirror` mutation closure so
/// `ArrayMeta::fail_parity_members_bumping_epoch` cannot panic.
pub(super) fn check_parity_epoch_overflow(
    doc: &ArrayMeta,
    parity_pus: &[PayloadPartUuid],
) -> Result<(), String> {
    for m in &doc.members {
        if parity_pus.contains(&m.part_uuid)
            && let MemberRoleSpec::Parity { parity_epoch, .. } = m.role_spec
            && parity_epoch.checked_add(1).is_none()
        {
            return Err(format!("parity_epoch overflow fencing {}", m.label()));
        }
    }
    Ok(())
}

/// Return `PayloadPartUuid`s of `Ok | Syncing` parity members that are
/// `Failed` or `Absent` in `core` (not yet persisted as `MemberState::Failed`).
pub(super) fn unpersisted_failed_parity_pus(doc: &ArrayMeta, core: &Core) -> Vec<PayloadPartUuid> {
    doc.members_with_refs()
        .filter(|(m, dref)| {
            m.role() == MemberRole::Parity
                && matches!(m.state, MemberState::Ok | MemberState::Syncing)
                && matches!(
                    core.disk_health(*dref),
                    Some(DiskHealth::Failed | DiskHealth::Absent)
                )
        })
        .map(|(m, _)| m.part_uuid)
        .collect()
}

/// Verify that a replace/reattach target is currently `Failed` or `Absent`.
pub(super) fn check_member_failed_health(
    health: Option<DiskHealth>,
    disk: &str,
) -> Result<(), String> {
    if !matches!(health, Some(DiskHealth::Failed | DiskHealth::Absent)) {
        let health_label = health.map_or("unknown", |h| h.name());
        return Err(format!(
            "replace target '{disk}' is not failed (health: {health_label})"
        ));
    }
    Ok(())
}

/// Format a [`CoreDiskError`] for operator-facing events, attaching the OS
/// error string via safe [`std::io::Error::from_raw_os_error`] when an errno is
/// present.
pub(super) fn format_core_disk_error(ce: CoreDiskError) -> String {
    let Some(code) = ce.errno else {
        return ce.to_string();
    };
    let os_err = std::io::Error::from_raw_os_error(code);
    let base = ce.to_string();
    let suffix = format!(" (errno {code})");
    let prefix = base.strip_suffix(&suffix).unwrap_or(&base);
    format!("{prefix}: {os_err}")
}
