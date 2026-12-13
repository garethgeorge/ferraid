//! One in-flight disk replacement, from spare prep through the completing
//! config commit — the whole lifecycle lifted out of the coordinator's
//! `on_replace` handler into a self-contained [`ReplaceJob`] so the handler
//! shrinks to the guard/validation gate plus `spawn(job.run(done))`.
//!
//! ## Validation before durable side effects
//!
//! `on_replace` claims the single rebuild slot (`BackgroundJob::try_begin`)
//! and runs [`ReplaceJob::validate`] BEFORE the job is spawned: the target
//! member must be Failed and the spare must be geometrically large enough —
//! the same preconditions `ArrayCore::replace_disk` enforces. A replace that
//! would be rejected therefore never stamps the spare's anchor and never
//! commits a `ReplacementMeta` row (either would read as a crash-mid-rebuild
//! at the next assembly). The core's own checks remain the authoritative
//! backstop; if the swap still fails there (a transient, e.g. an in-flight
//! intent borrow on the dying disk), [`ReplaceJob::prep_and_swap`] rolls the
//! just-committed replacement row back, best-effort.
//!
//! One precondition needs an async device read rather than pure computation,
//! so it lives at the very top of [`ReplaceJob::prep_and_swap`] (still before
//! any durable write): [`ReplaceJob::check_spare_anchor`] refuses a spare that
//! already carries a foreign array's anchor — or another member's anchor of
//! this array — so a mis-typed `replace <pool> <member> /dev/wrong-disk` can
//! never silently destroy a disk that belongs to another pool. The lone
//! exception is `reattach`/self-replace, where the device carries THIS array's
//! anchor for the very member being rebuilt.
//!
//! ## Crash-safety narrative
//!
//! The replacement is bracketed by two mirrored-config commits, and the ORDER
//! of those commits against the core swap is the crash-safety contract:
//!
//! - We record the replacement in the config (a `ReplacementMeta` row) BEFORE
//!   the core swap, so a crash mid-rebuild is visible to the next assembly —
//!   the half-done replacement is on disk and the operator can re-run it.
//!   That commit also supersedes (removes) any previous replacement row for
//!   the same member, so a re-run after a failed rebuild never accumulates
//!   dangling rows.
//! - The completing config update — swap the spare's GUID into the member
//!   slot, set the member state back to `Ok`, and drop the replacement row —
//!   IS the atomic "rebuild done" commit. Until it lands the array still reads
//!   as mid-replacement; once it lands the spare is a full member and the old
//!   disk is gone. The spare is adopted into the mirror fan-out just BEFORE
//!   that commit (so the commit writes it) and its device-path entry is swapped
//!   only AFTER the commit succeeds.
//!
//! ## Acceptance semantics and the `BackgroundJob` protocol
//!
//! [`ReplaceJob::run`] sends its `done` reply exactly once, the instant the
//! swap is accepted (after prep + config record + `core.replace_disk`) and
//! BEFORE any rebuild step runs. It follows the [`BackgroundJob`] orderings:
//! "started" progress is published BEFORE the acceptance reply (a `Status`
//! poll racing the acceptance never sees health `Rebuilding` with no rebuild
//! op), and the outcome — success or failure, as a [`RebuildSummary`] — is
//! recorded via `finish` BEFORE the progress clears. A prep/record/swap
//! failure sends `Err`, releases the rebuild slot (`abort`), and the task
//! ends. A rebuild that fails mid-flight (the core self-marks a fatally
//! failed spare and drops the rebuild state) is caught, recorded, and logged
//! — the coordinator stays healthy and the operator can re-run replace with
//! a fresh device. The job runs under `CoordState::spawn`, so it is
//! inflight-counted and a clean `Shutdown` waits for it; all of its IO parks
//! on the coordinator's ring.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::mpsc;

use ferraid_common::array::{ArrayError, DiskHealth, OpKind, OpUnit, Progress, RebuildReport};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::meta::{Guid, MemberRole, MemberState, ReplacementMeta};
use ferraid_common::meta_region::{MetaGeometry, probe_anchor};

use ferraid_common::status::RebuildSummary;

use super::config::ConfigManager;
use super::jobs::BackgroundJob;
use super::{Core, Dev};
use crate::member_format::{
    data_geometry, format_parity_intent, parity_geometry, write_member_anchor,
};
use crate::uring_dev::UringDev;

/// One in-flight disk replacement. Bundles the `Rc` handles the lifecycle
/// touches (core, config, the rebuild job cell) with the per-replacement
/// identity and the ambient array facts needed to prep the spare, so the
/// steps read everything off `self` instead of threading a dozen arguments
/// around.
pub(crate) struct ReplaceJob {
    core: Rc<Core>,
    config: Rc<ConfigManager>,
    /// The rebuild `BackgroundJob`: `on_replace` claimed its running slot
    /// (`try_begin`) before constructing this job; [`Self::run`] publishes
    /// each step's typed [`Progress`] for `Status` and releases the slot via
    /// `finish`/`abort`.
    job: Rc<BackgroundJob<RebuildSummary>>,
    /// Coordinator shutdown flag observed between `rebuild_step` batches so
    /// clean `stop` exits promptly instead of blocking for the whole rebuild.
    shutdown_flag: Rc<Cell<bool>>,
    // Per-replacement state:
    /// The user's disk spec, kept for log messages and the outcome record.
    disk: String,
    dref: DiskRef,
    role: MemberRole,
    old_guid: Guid,
    spare_guid: Guid,
    dev: UringDev,
    spare_path: String,
    /// True when `dev` was opened against the failed member's own inode
    /// (`reattach` / self-replace), so `flock` is re-acquired right after
    /// `core.replace_disk` drops the old fd.
    self_replace: bool,
    // Ambient array facts:
    array_guid: Guid,
    iparams: IntentParams,
    region_size: u64,
    /// What the spare's member window must provide, in bytes — the core's
    /// `replace_disk` size requirement (data: the replaced member's usable
    /// length; parity: the parity cover).
    required_len: u64,
    /// The rebuild's granule total (for the pre-acceptance progress
    /// placeholder), mirroring how `replace_disk` computes it.
    total_granules: u64,
}

impl ReplaceJob {
    /// Build a job from the coordinator state and the freshly resolved/opened
    /// replacement inputs: `resolved` is exactly what `ConfigManager::resolve`
    /// returned for the failed member, `dev`/`spare_path` the opened spare, and
    /// `spare_guid` its freshly generated identity. Clones the `Rc` handles and
    /// copies the ambient facts (`array_guid`, `iparams`, `region_size` /
    /// `granule_size` via `core.layout()`, and the size the spare must serve)
    /// off the state.
    pub(crate) fn new(
        state: &super::CoordState,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        spare_guid: Guid,
        dev: UringDev,
        spare_path: String,
        self_replace: bool,
    ) -> Self {
        let (dref, old_guid, role) = resolved;
        let granule = state.core.layout().granule_size();
        let (required_len, total_granules) = match dref {
            DiskRef::Data(i) => {
                let len = state.vdev_sizes[i as usize];
                (len, len.div_ceil(granule))
            }
            DiskRef::Parity(_) => (state.parity_cover, state.parity_cover / granule),
        };
        Self {
            core: state.core.clone(),
            config: state.config.clone(),
            job: state.rebuild.clone(),
            shutdown_flag: state.shutdown_flag.clone(),
            disk,
            dref,
            role,
            old_guid,
            spare_guid,
            dev,
            spare_path,
            self_replace,
            array_guid: state.array_guid,
            iparams: state.iparams.clone(),
            region_size: state.core.layout().region_size(),
            required_len,
            total_granules,
        }
    }

    /// Pre-validate the swap against `ArrayCore::replace_disk`'s deterministic
    /// preconditions — target member Failed, spare geometry lays out, spare's
    /// member window at least [`Self::required_len`] — WITHOUT any side
    /// effect, so `on_replace` can reject before the job's durable prep steps
    /// (anchor stamp, `ReplacementMeta` commit) ever run. Pure computation;
    /// the core's own checks stay as the backstop for anything transient.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let health = self
            .core
            .health()
            .into_iter()
            .find(|&(d, _)| d == self.dref)
            .map(|(_, h)| h);
        // Failed (present but bad) or Absent (a degraded start's vanished disk)
        // are both replaceable; anything else is in service.
        if !matches!(health, Some(DiskHealth::Failed | DiskHealth::Absent)) {
            return Err(format!(
                "replace target '{}' is not failed (health: {health:?})",
                self.disk
            ));
        }
        // Mirror prep_and_swap's geometry: the member window the spare will
        // expose is its usable prefix below the tail metadata reserve.
        let usable = match self.role {
            MemberRole::Data => data_geometry(self.dev.len_bytes())
                .map_err(|e| format!("spare too small for the data tail reserve: {e}"))?
                .usable(),
            MemberRole::Parity => parity_geometry(self.dev.len_bytes(), self.region_size)
                .map_err(|e| format!("spare too small for the parity tail reserve: {e}"))?
                .usable(),
        };
        if usable < self.required_len {
            return Err(format!(
                "replacement device too small: {} usable bytes below the tail reserve, \
                 {} required",
                usable, self.required_len
            ));
        }
        Ok(())
    }

    /// Refuse a spare that already carries a member anchor, unless it is the
    /// one legitimate case: THIS array's anchor for the very member being
    /// replaced — i.e. `reattach` / self-replace, where the device genuinely
    /// still holds the old member's identity and re-stamping a fresh GUID over
    /// it is the intended operation.
    ///
    /// The rule (mirroring the offline `add`'s "already carries an anchor"
    /// refusal, but with the self-replace carve-out `add` never needs):
    ///
    /// - no anchor (blank / wiped / foreign-torn page) → allow;
    /// - a DIFFERENT array's anchor → refuse (would destroy another pool's
    ///   member);
    /// - THIS array's anchor but for a DIFFERENT member's disk GUID → refuse
    ///   (would destroy another live member of this same pool);
    /// - THIS array's anchor for the member being replaced/reattached
    ///   (`disk_guid == old_guid`) → allow (the reattach happy path).
    ///
    /// One async device read on the coordinator's ring, before any durable
    /// side effect, so a rejection leaves the spare byte-for-byte untouched.
    async fn check_spare_anchor(&self) -> Result<(), String> {
        let anchor = probe_anchor(&self.dev)
            .await
            .map_err(|e| format!("probe replacement device anchor: {e}"))?;
        let Some(a) = anchor else {
            return Ok(()); // blank/foreign-torn: nothing to protect.
        };
        if a.array_guid == self.array_guid && a.disk_guid == self.old_guid {
            return Ok(()); // reattach / self-replace of this very member.
        }
        // Also allow retrying a replacement onto the same spare already
        // recorded in `replacements` for `self.old_guid` (e.g. after an
        // interrupted or failed attempt).
        if a.array_guid == self.array_guid {
            let (doc, _) = self.config.current();
            if doc
                .replacements
                .iter()
                .any(|r| r.old == self.old_guid && r.new == a.disk_guid)
            {
                return Ok(());
            }
        }
        let whose = if a.array_guid == self.array_guid {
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

    /// Prepare the spare and swap it in for the failed member:
    ///
    /// 1. Lay out the spare's tail geometry (data: the fixed reserve;
    ///    parity: sized for the array's region size) and, for parity, format a
    ///    fresh ALL-DIRTY intent log there ([`format_parity_intent`] — the old
    ///    log died with the old disk; all-dirty keeps the new disk
    ///    recovery-suspect until settle/dwell clearing certifies it. The
    ///    invariant is stated in the [`crate::member_format`] module doc).
    /// 2. Write the spare's identity anchor (write-once).
    /// 3. Durably record the in-flight replacement in the mirrored config
    ///    (see the module doc for why this happens BEFORE the core swap),
    ///    superseding any leftover row from a previous failed attempt on the
    ///    same member.
    /// 4. Swap the spare into the core (`replace_disk`), which starts the
    ///    rebuild state machine. If the core still rejects (a transient the
    ///    pre-validation could not see), roll the replacement row back so no
    ///    phantom survives to the next assembly.
    ///
    /// Returns the spare's geometry (needed to adopt it into the mirror on
    /// rebuild completion).
    async fn prep_and_swap(&self) -> Result<MetaGeometry, String> {
        // Refuse to overwrite a disk that already belongs to a pool BEFORE any
        // durable write. `validate` only checks target-health + spare size, so
        // without this a `replace <pool> <member> /dev/wrong-disk` pointed at
        // ANOTHER pool's member (or another live member of THIS pool) would
        // silently stamp our anchor over it and destroy it — the offline `add`
        // verb already refuses any anchored disk, and this closes the online
        // hole. See [`Self::check_spare_anchor`] for the reattach/self-replace
        // exception.
        self.check_spare_anchor().await?;
        // Re-check core preconditions right before writing any durable metadata
        // to the spare or config.
        self.validate()?;
        let (geom, member_dev, intent): (MetaGeometry, Dev, Option<IntentLog<Dev>>) =
            match self.role {
                MemberRole::Data => {
                    let geom = data_geometry(self.dev.len_bytes())
                        .map_err(|e| format!("spare too small for the data tail reserve: {e}"))?;
                    // Clamp the exposed data window to the member's logical
                    // vdev size (`self.required_len`): a larger spare keeps
                    // its tail config slots at `geom` while the vdev size and
                    // `parity_cover` stay invariant.
                    let wdev = WindowedDev::new(self.dev.clone(), 0, self.required_len)
                        .map_err(|e| e.to_string())?;
                    (geom, wdev, None)
                }
                MemberRole::Parity => {
                    let geom = parity_geometry(self.dev.len_bytes(), self.region_size)
                        .map_err(|e| e.to_string())?;
                    let window = geom
                        .intent_window(self.dev.clone())
                        .map_err(|e| e.to_string())?;
                    let log = format_parity_intent(window, &self.iparams)
                        .await
                        .map_err(|e| format!("format spare intent log: {e}"))?;
                    let pdev = geom
                        .parity_data(self.dev.clone())
                        .map_err(|e| e.to_string())?;
                    (geom, pdev, Some(log))
                }
            };
        write_member_anchor(
            &self.dev,
            &geom,
            self.array_guid,
            self.spare_guid,
            self.role,
        )
        .await
        .map_err(|e| format!("write spare anchor: {e}"))?;

        // The old disk is dead (core-failed); config commits must not depend on
        // it. (If it was admin-failed it is already out of the fan-out set.)
        self.config.drop_from_fanout(self.old_guid);
        self.config
            .commit(|m| {
                // Supersede any row a previous failed attempt on this member
                // left behind: at most one in-flight replacement per member,
                // so the completing commit's retain-by-new can never strand
                // a stale row.
                m.replacements.retain(|r| r.old != self.old_guid);
                m.replacements.push(ReplacementMeta {
                    old: self.old_guid,
                    new: self.spare_guid,
                    role: self.role,
                });
            })
            .await?;

        if let Err(e) = self.core.replace_disk(self.dref, member_dev, intent) {
            // The swap never went live, so the just-committed row would read
            // as a crash-mid-rebuild phantom at the next assembly: roll it
            // back (best-effort — on a commit failure the row stays and the
            // next assembly reports it, which is at least honest).
            if let Err(re) = self
                .config
                .commit(|m| m.replacements.retain(|r| r.new != self.spare_guid))
                .await
            {
                log::error!(
                    "replace of {} rejected by the core AND the record rollback failed: {re} \
                     (a stale replacement record remains; the next assembly will report it)",
                    self.disk
                );
            }
            return Err(e.to_string());
        }
        if self.self_replace
            && let Err(e) = self.dev.try_lock_exclusive(&self.spare_path)
        {
            log::warn!(
                "could not re-acquire exclusive lock on reattached device {}: {e}",
                self.spare_path
            );
        }
        Ok(geom)
    }

    /// Background rebuild driver: step until the rebuild reports done (or
    /// `shutdown_flag` is observed between steps), publishing each step's
    /// typed progress and live read-error count for `Status`.
    async fn drive_rebuild(&self) -> RebuildRunOutcome {
        let mut last: Option<RebuildReport> = None;
        loop {
            if self.shutdown_flag.get() {
                return RebuildRunOutcome::Interrupted(last);
            }
            match self.core.rebuild_step(16).await {
                Ok(r) => {
                    self.job
                        .publish_counters(r.progress, None, Some(r.read_errors));
                    let done = r.progress.done;
                    last = Some(r);
                    if done {
                        return RebuildRunOutcome::Done(last.expect("just set"));
                    }
                }
                Err(e) => return RebuildRunOutcome::Failed(last, e),
            }
        }
    }

    /// Run the whole replacement: prep + swap (replying `Ok` on acceptance,
    /// `Err` on failure — before any rebuild step), then drive the rebuild, then
    /// the completing config commit. See the module doc for the ordering
    /// contract and acceptance semantics.
    pub(crate) async fn run(self, done: mpsc::Sender<Result<(), String>>) {
        let geom = match self.prep_and_swap().await {
            Err(e) => {
                // Release the rebuild slot `on_replace` claimed; `abort` (not
                // `finish`) so a previous rebuild's recorded outcome survives
                // the rejection.
                self.job.abort();
                let _ = done.send(Err(e));
                return;
            }
            Ok(geom) => {
                // The swap is live: publish "started" progress BEFORE the
                // acceptance reply (the BackgroundJob protocol), so a Status
                // poll racing the acceptance never sees health `Rebuilding`
                // with no rebuild op. No await between `replace_disk` and
                // here, so no snapshot can observe the gap either.
                self.job.publish(Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 0,
                    total: self.total_granules,
                    done: false,
                });
                let _ = done.send(Ok(()));
                geom
            }
        };
        let outcome = self.drive_rebuild().await;
        let zero_report = || RebuildReport {
            target: self.dref,
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Granules,
                cursor: 0,
                total: self.total_granules,
                done: false,
            },
            read_errors: 0,
        };
        // Consume the owned pieces the completion arms need (`dev` is moved
        // into the fan-out; `spare_path` into the dev-path map on success).
        let ReplaceJob {
            config,
            job,
            disk,
            role,
            old_guid,
            spare_guid,
            dev,
            spare_path,
            ..
        } = self;
        let dev_path = spare_path.clone();
        let spare_inode = dev.dev_inode();
        let (report, error) = match outcome {
            RebuildRunOutcome::Done(report) => {
                // The completing config update IS the atomic "rebuild done"
                // commit: swap the spare into the member slot (keep the name),
                // update `mm.geom` for parity spares (data spares preserve
                // their logical vdev usable geometry `mm.geom`), drop the
                // replacement record, and adopt the spare into the mirror
                // fan-out.
                config.add_to_fanout(spare_guid, dev, geom);
                let commit = config
                    .commit(|m| {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == old_guid) {
                            mm.guid = spare_guid;
                            mm.state = MemberState::Ok;
                            if role == MemberRole::Parity {
                                mm.tail_geom = Some(geom);
                            }
                        }
                        m.replacements.retain(|r| r.new != spare_guid);
                    })
                    .await;
                let err = match commit {
                    Ok(seqno) => {
                        config.replace_dev_path(old_guid, spare_guid, spare_path, spare_inode);
                        log::info!("rebuild of {disk} complete (config seqno {seqno})");
                        None
                    }
                    Err(e) => {
                        log::error!(
                            "rebuild of {disk} complete but the config commit failed: {e} (the \
                             replacement record remains; the next assembly will report it)"
                        );
                        Some(format!(
                            "rebuild completed but the config commit failed: {e}"
                        ))
                    }
                };
                (report, err)
            }
            RebuildRunOutcome::Interrupted(last) => {
                log::info!(
                    "rebuild of {disk} interrupted by shutdown; re-run replace on next start"
                );
                (
                    last.unwrap_or_else(zero_report),
                    Some("rebuild interrupted by shutdown".into()),
                )
            }
            RebuildRunOutcome::Failed(last, e) => {
                // The core self-marked a fatally failed spare and dropped the
                // rebuild state; the replacement record stays in the config
                // (the next assembly reports it) and the operator re-runs
                // replace with a fresh device. The coordinator stays healthy.
                log::error!(
                    "rebuild of {disk} failed: {e} (run replace again with a fresh device)"
                );
                (last.unwrap_or_else(zero_report), Some(e.to_string()))
            }
        };
        // Record the outcome and release the slot; `finish` stores the
        // outcome BEFORE clearing progress, so "rebuild progress gone"
        // implies "outcome visible" to Status.
        job.finish(Some(RebuildSummary {
            disk,
            dev_path,
            report,
            duration_ms: job.elapsed_ms(),
            error,
        }));
    }
}

enum RebuildRunOutcome {
    Done(RebuildReport),
    Interrupted(Option<RebuildReport>),
    Failed(Option<RebuildReport>, ArrayError),
}
