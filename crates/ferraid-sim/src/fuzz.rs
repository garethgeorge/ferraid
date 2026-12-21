//! The fault-injection fuzz harness (M9).
//!
//! One `fuzz_one(seed, cfg)` call runs a full array lifetime: random
//! geometry, then a sequence of adversarial phases —
//!
//! - **workload**: concurrent unique-lane writes + flushes, then settle; a
//!   seeded ~25% sub-branch also runs a full scrub concurrently with the
//!   writers (must find nothing to repair — see [`workload_phase`])
//! - **crash**: cut power to every device (torn per-sector loss) at a
//!   random executor step mid-workload, reopen, recover, then check the
//!   block-contract oracle: committed lanes read back exactly; uncommitted
//!   lanes are per-sector either old or new; recovery closes every write
//!   hole (full parity codeword audit)
//! - **corrupt**: silent bit flips on a random PARITY disk, then a scrub
//!   that must detect the inconsistency and rewrite parity from data
//!   (UNRAID-style: data disks are trusted, there is no attribution)
//! - **fail**: kill a disk mid-life, verify degraded reads against the
//!   shadow, replace and rebuild to completion
//! - **fault**: arm a device fault (transient/fatal `ErrIo`, the lying
//!   `DropWrite` cache, or `DelaySteps` reordering) on one member, then run
//!   the crash workload so the same block-contract oracle judges the
//!   result (see [`fault_phase`]/[`crash_workload`])
//! - **degraded crash**: fail one member, keep guest IO running degraded
//!   (plus, for a data victim, degraded READS of the failed vdev racing the
//!   surviving writers at shared stripe offsets), power-cut mid-window,
//!   reopen, RE-FAIL the member BEFORE recovery, audit on the survivors,
//!   then replace + rebuild (see [`degraded_crash_phase`])
//!
//! Every phase boundary re-verifies the full array against the shadow
//! model, and the run ends with a settle + total audit. Determinism: a
//! failing seed reproduces bit-identically.
//!
//! NOTE: oracle re-baselined three times; pre-refactor repro seeds are not
//! comparable. First the blocksum removal (the blocksum store and its
//! "ssd-sums" device are gone), then the M2 per-disk intent refactor: the
//! write-intent log moved from a dedicated "ssd-intent" SimDev into the tail
//! metadata window of EACH parity disk (one log per parity disk), so the
//! same seed explores a different schedule and workload than pre-M2 runs.
//! A power cut now tears a parity disk's data and its own intent log
//! together — exactly the production failure mode. Third, adding the fault
//! phase widened the phase draw from `0..4` to `0..5`, shifting every
//! subsequent draw — expected and accepted (repro seeds are re-baselined per
//! harness change). The workload phase's concurrent-scrub sub-branch draws
//! from its own substream (`wl-scrub-{epoch}`), so it perturbs no existing
//! draw sequence — but runs where it fires schedule extra scrub tasks, so
//! those seeds explore a different interleaving than pre-branch runs.
//! Fourth: adding the degraded-crash phase widened the phase draw from
//! `0..5` to `0..6` — the same accepted re-baseline. The new phase draws
//! everything else from its own fresh substreams (`degraded-crash-{n}`,
//! `dg-spare-{n}`), never from `phase_rng`, so the phase-selection stream
//! itself is perturbed only by the widened range.
//!
//! Lanes are written at most once per epoch (an epoch ends at every settle
//! or recovery), which keeps the post-crash legal-state set per lane to
//! {baseline, payload} per sector; after recovery the harness *adopts*
//! whichever legal outcome materialized into the shadow and moves on.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth, ExternalIntentErrorPolicy};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, device_len_required,
};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberState,
    PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use rand::Rng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::dev::MarkovFaultModel;
use crate::exec::yield_now;
use crate::testkit::{
    self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimIntentMode, SimRig,
};
use crate::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

/// Unified fuzzing profile tier (`F1`).
///
/// Every tier enables the full adversarial surface (`adversarial`, `chaos`,
/// `shapes`, `external_intent`, `epoch_fencing`, `reentrant_wakers`) by
/// default; tiers vary only depth (`phases`, `lanes_per_epoch`) and iteration
/// budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FuzzProfile {
    /// Fast smoke profile for host tests and quick local checks.
    Smoke,
    /// Default thorough profile (`just fuzz-all`, canaries, CI).
    #[default]
    Standard,
    /// Deep soak profile (`just fuzz-deep`).
    Deep,
}

impl FuzzProfile {
    pub const ALL: [Self; 3] = [Self::Smoke, Self::Standard, Self::Deep];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Standard => "standard",
            Self::Deep => "deep",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "smoke" => Some(Self::Smoke),
            "standard" => Some(Self::Standard),
            "deep" => Some(Self::Deep),
            _ => None,
        }
    }
}

impl std::fmt::Display for FuzzProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for FuzzProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
            .ok_or_else(|| format!("unknown fuzz profile '{s}' (expected smoke|standard|deep)"))
    }
}

#[derive(Debug, Clone)]
pub struct FuzzConfig {
    /// Profile tier used to construct this config (emitted in [`Failure`] repro output).
    pub profile: Option<FuzzProfile>,
    pub phases: u32,
    pub lanes_per_epoch: u32,
    /// Crash phases sample larger step cuts and more of them.
    pub adversarial: bool,
    /// Chaos mode: enables combined adversarial `chaos_phase` (transient fault
    /// storms, reordered power cuts, phantom/misdirected writes, straggler +
    /// Markov storms, and chained cascades), `topology_phase`, extreme array
    /// shapes, and increases `clear_idle` / multi-victim sampling frequency.
    pub chaos: bool,
    /// Extreme array shapes (`N=1`, wide `N=10..=12` with multi-page intent
    /// bitmaps, `P=3`, extreme ragged skew `>=8..16x`, sub-region tiny disks),
    /// mixed `atomic_unit ∈ {512, 4096}`, and offline `topology_phase`.
    pub shapes: bool,
    /// Exercise `IntentLocation::External` (both `DegradeIntent` and
    /// `FailClosed`) and `DiskTarget::Intent` fault injection (`F10`).
    pub external_intent: bool,
    /// Exercise stale-parity replug / epoch-fencing scenarios (`F10`).
    pub epoch_fencing: bool,
    /// Enable randomized bounded inline re-entrant waking on `SimExecutor` (`F3`).
    pub reentrant_wakers: bool,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self::from_profile(FuzzProfile::Standard)
    }
}

impl FuzzConfig {
    /// Build a [`FuzzConfig`] from a unified [`FuzzProfile`] tier (`F1`).
    ///
    /// All profiles (including the default [`FuzzProfile::Standard`]) enable
    /// `adversarial`, `chaos`, `shapes`, `external_intent`, `epoch_fencing`,
    /// and `reentrant_wakers`.
    pub fn from_profile(profile: FuzzProfile) -> Self {
        let (phases, lanes_per_epoch) = match profile {
            FuzzProfile::Smoke => (6, 12),
            FuzzProfile::Standard => (12, 20),
            FuzzProfile::Deep => (18, 28),
        };
        Self {
            profile: Some(profile),
            phases,
            lanes_per_epoch,
            adversarial: true,
            chaos: true,
            shapes: true,
            external_intent: true,
            epoch_fencing: true,
            reentrant_wakers: true,
        }
    }

    pub fn adversarial() -> Self {
        Self {
            profile: None,
            phases: 14,
            lanes_per_epoch: 24,
            adversarial: true,
            chaos: false,
            shapes: false,
            external_intent: false,
            epoch_fencing: false,
            reentrant_wakers: true,
        }
    }

    pub fn chaos() -> Self {
        Self::from_profile(FuzzProfile::Standard)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub suite: &'static str,
    pub profile: Option<FuzzProfile>,
    pub seed: u64,
    pub context: String,
}

impl Failure {
    pub fn new(
        suite: &'static str,
        profile: Option<FuzzProfile>,
        seed: u64,
        context: impl Into<String>,
    ) -> Self {
        Self {
            suite,
            profile,
            seed,
            context: context.into(),
        }
    }

    pub fn array(seed: u64, profile: Option<FuzzProfile>, context: impl Into<String>) -> Self {
        Self::new("array", profile, seed, context)
    }

    pub fn config_2pc(seed: u64, profile: Option<FuzzProfile>, context: impl Into<String>) -> Self {
        Self::new("config-2pc", profile, seed, context)
    }

    pub fn parsers(seed: u64, profile: Option<FuzzProfile>, context: impl Into<String>) -> Self {
        Self::new("parsers", profile, seed, context)
    }

    pub fn parity(seed: u64, profile: Option<FuzzProfile>, context: impl Into<String>) -> Self {
        Self::new("parity", profile, seed, context)
    }

    pub fn with_profile(mut self, profile: Option<FuzzProfile>) -> Self {
        self.profile = profile;
        self
    }

    /// Copy-pasteable `ferraid-fuzz` CLI invocation reproducing this failure.
    pub fn repro_command(&self) -> String {
        match self.profile {
            Some(p) => format!(
                "ferraid-fuzz --suite {} --profile {} --seed {:#x} --iters 1",
                self.suite, p, self.seed
            ),
            None => format!(
                "ferraid-fuzz --suite {} --seed {:#x} --iters 1",
                self.suite, self.seed
            ),
        }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "fuzz failure (repro: {}): {}",
            self.repro_command(),
            self.context
        )
    }
}

impl std::error::Error for Failure {}

#[derive(Debug, Default, Clone, Copy)]
pub struct FuzzSummary {
    pub phases: u32,
    pub crashes: u32,
    pub corruptions: u32,
    pub fail_rebuilds: u32,
    pub workloads: u32,
    pub faults: u32,
    // --- fault/oracle liveness counters (G7) ---
    /// Times a transient-EIO fault actually fired on the victim disk.
    pub transient_eio_fires: u64,
    /// Times a fatal-EIO fault actually fired.
    pub fatal_eio_fires: u64,
    /// Times a `DropWrite` (lying cache) fault actually fired.
    pub drop_write_fires: u64,
    /// Times a `DelaySteps` fault actually fired.
    pub delay_fires: u64,
    /// Crash workloads that demoted the committed-set oracle (DropWrite phases).
    pub demote_committed: u32,
    /// Crash workloads whose committed set was non-empty (the exact-read-back
    /// half of the oracle actually judged something).
    pub committed_nonempty: u32,
    /// Crash workloads where the power cut landed while writer ops were still
    /// in flight (a genuine mid-flight crash, not a post-quiesce one).
    pub cut_in_flight: u32,
    /// Workload phases that ran a full scrub concurrently with the writer
    /// lanes (the seeded ~25% sub-branch) to completion.
    pub workload_scrubs: u32,
    /// Degraded-window crash phases run (member failed, IO continuing on the
    /// survivors, then a power cut; re-failed before recovery on reopen).
    pub degraded_crashes: u32,
    /// Degraded reads of a failed DATA member issued — and shadow-verified —
    /// concurrently with the surviving writers inside degraded_crash phases
    /// (reconstruct-under-the-stripe-lock racing live RMW).
    pub degraded_reads_raced: u64,
    /// `clear_idle` invocations that completed cleanly across crash,
    /// degraded-crash, fail/rebuild, and chaos phases.
    pub clear_idle_runs: u64,
    /// Dirty regions actually cleared by `clear_idle` (proves dwell elapsed
    /// and dirty bits cleared before cuts — underpins `canary-clear-idle-no-flush`).
    pub clear_idle_cleared: u64,
    /// `clear_idle` invocations run with `dwell == 0`.
    pub clear_idle_zero_dwell: u64,
    /// Degraded-crash phases marking at least one data victim `Absent`
    /// (corrupting the stand-in before recovery to force reconstruction).
    pub absent_degraded_crashes: u32,
    /// Degraded-crash phases with `2..=P` simultaneous victims on `P >= 2`.
    pub multi_victim_degraded_crashes: u32,
    /// Present-`Failed` data victims armed with a fatal read EIO during
    /// degraded recovery (proves fallback to reconstruction).
    pub failed_data_eio_recoveries: u32,
    /// Beyond-tolerance (`> P` missing) scratch recovery checks completed with
    /// `unrecoverable_granules > 0` without wedging.
    pub beyond_tolerance_recoveries: u32,
    /// Combined chaos phases run (`FuzzConfig::chaos()`).
    pub chaos_phases: u32,
    // --- SimDev v2 physics & extreme shape liveness counters ---
    /// Times `FaultAction::PhantomWrite` actually fired.
    pub phantom_write_fires: u64,
    /// Times `FaultAction::MisdirectedWrite` actually fired.
    pub misdirected_write_fires: u64,
    /// Adversarial `power_cut_reordered` chaos scenarios completed.
    pub reordered_cache_cuts: u32,
    /// Phantom/misdirected blast-radius scrub verification scenarios completed.
    pub phantom_misdirected_scrubs: u32,
    /// `MarkovFaultModel` transient error storm runs completed.
    pub markov_storms: u32,
    /// Asymmetric extreme straggler (`DelaySteps(40..=100)`) runs completed.
    pub extreme_straggler_runs: u32,
    /// Concurrent overlapping wide-lane runs completed.
    pub overlapping_lane_runs: u32,
    /// Multi-step chained failure cascades completed.
    pub chained_cascades: u32,
    /// Offline dynamic topology mutation phases run.
    pub topology_phases: u32,
    /// Topology `add_data_disk` mutations completed.
    pub topo_add_data: u32,
    /// Topology `add_data_disk` mutations that raised `pcover`.
    pub topo_pcover_grew: u32,
    /// Topology `remove_data_disk` mutations completed.
    pub topo_remove_data: u32,
    /// Topology `remove_parity_disk` mutations (with resync + degraded read) completed.
    pub topo_remove_parity: u32,
    /// Topology `add_parity_disk` mutations completed.
    pub topo_add_parity: u32,
    /// Topology `replace_with_larger_spare` (clamped window) mutations completed.
    pub topo_larger_spare: u32,
    /// Runs configured with mixed `{512, 4096}` `atomic_unit` members.
    pub shape_mixed_au: u32,
    /// Runs configured with `N = 1` (`P = 1..=2`).
    pub shape_single_data: u32,
    /// Runs configured with wide `N = 10..=12` and multi-page intent bitmaps.
    pub shape_wide_multipage: u32,
    /// Runs configured with `P = 3` (`GF(2^8)` `P+Q+R` parity boundary).
    pub shape_triple_parity: u32,
    /// Runs configured with extreme ragged aspect skew (`max_len / min_len >= 8x`).
    pub shape_extreme_ragged: u32,
    /// Runs configured with sub-region (1–2 granule) tiny disks.
    pub shape_tiny_subregion: u32,
    // --- verify, cooperative cancel, and checkpointed rebuild resume counters ---
    /// Read-only `verify_step` sweeps completed (clean concurrent and post-corruption).
    pub verify_runs: u32,
    /// Read-only `verify_step` sweeps after silent parity corruption confirming
    /// `mismatched_granules > 0` and zero writes to any disk.
    pub verify_corrupt_runs: u32,
    /// Cooperative mid-sweep cancellations (`cancel_verify`, `cancel_scrub`,
    /// `cancel_rebuild`) verified free of `RangeLockTable` stripe-lock leaks.
    pub cancelled_jobs: u32,
    /// Mid-sweep `cancel_verify` runs alongside active writers.
    pub cancel_verify_runs: u32,
    /// Mid-sweep `cancel_scrub` runs alongside active writers.
    pub cancel_scrub_runs: u32,
    /// Mid-sweep `cancel_rebuild` runs alongside active writers.
    pub cancel_rebuild_runs: u32,
    /// Multi-crash `cursor_granule` checkpointed rebuild resumes (`replace_disk_at_cursor`).
    pub multi_crash_checkpoint_resumes: u32,
    /// Inline re-entrant task polls executed by `SimExecutor` during the run (`F3`).
    pub reentrant_polls: u64,
    // --- F10 coverage counters ---
    /// `IntentLocation::External` + `DiskTarget::Intent` fault checks run
    /// (both `DegradeIntent` and `FailClosed`; transient + fatal EIO).
    pub external_intent_faults: u32,
    /// Stale-parity replug / epoch-fencing checks run (`fence_absent_parity_for_rw_degraded`
    /// + `IntentParams::matches_expected`).
    pub stale_parity_epoch_checks: u32,
    /// Multi-reboot beyond-tolerance dirty-bit audits run (`P0-1`).
    pub multi_reboot_dirty_audits: u32,
    /// Fault phases injecting `OpKind::Flush` `ErrIo` (transient or fatal).
    pub flush_eio_faults: u32,
    /// Faults injected during `recover()` (transient retry + dirty preservation).
    pub recover_fault_runs: u32,
    /// Sub-granule / 512B-aligned `verify_shadow` reads executed.
    pub unaligned_verify_runs: u32,
    /// Single-byte silent parity corruptions verified by `verify_step` + `scrub`.
    pub one_byte_corruptions: u32,
    /// Simultaneous multi-parity (`2..=P`) silent corruptions verified by `scrub`.
    pub multi_parity_corruptions: u32,
    /// `scrub` vs `verify`/`cancel_scrub` races exercised.
    pub scrub_cancel_races: u32,
}

impl std::ops::AddAssign for FuzzSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.phases += rhs.phases;
        self.crashes += rhs.crashes;
        self.corruptions += rhs.corruptions;
        self.fail_rebuilds += rhs.fail_rebuilds;
        self.workloads += rhs.workloads;
        self.faults += rhs.faults;
        self.transient_eio_fires += rhs.transient_eio_fires;
        self.fatal_eio_fires += rhs.fatal_eio_fires;
        self.drop_write_fires += rhs.drop_write_fires;
        self.delay_fires += rhs.delay_fires;
        self.demote_committed += rhs.demote_committed;
        self.committed_nonempty += rhs.committed_nonempty;
        self.cut_in_flight += rhs.cut_in_flight;
        self.workload_scrubs += rhs.workload_scrubs;
        self.degraded_crashes += rhs.degraded_crashes;
        self.degraded_reads_raced += rhs.degraded_reads_raced;
        self.clear_idle_runs += rhs.clear_idle_runs;
        self.clear_idle_cleared += rhs.clear_idle_cleared;
        self.clear_idle_zero_dwell += rhs.clear_idle_zero_dwell;
        self.absent_degraded_crashes += rhs.absent_degraded_crashes;
        self.multi_victim_degraded_crashes += rhs.multi_victim_degraded_crashes;
        self.failed_data_eio_recoveries += rhs.failed_data_eio_recoveries;
        self.beyond_tolerance_recoveries += rhs.beyond_tolerance_recoveries;
        self.chaos_phases += rhs.chaos_phases;
        self.phantom_write_fires += rhs.phantom_write_fires;
        self.misdirected_write_fires += rhs.misdirected_write_fires;
        self.reordered_cache_cuts += rhs.reordered_cache_cuts;
        self.phantom_misdirected_scrubs += rhs.phantom_misdirected_scrubs;
        self.markov_storms += rhs.markov_storms;
        self.extreme_straggler_runs += rhs.extreme_straggler_runs;
        self.overlapping_lane_runs += rhs.overlapping_lane_runs;
        self.chained_cascades += rhs.chained_cascades;
        self.topology_phases += rhs.topology_phases;
        self.topo_add_data += rhs.topo_add_data;
        self.topo_pcover_grew += rhs.topo_pcover_grew;
        self.topo_remove_data += rhs.topo_remove_data;
        self.topo_remove_parity += rhs.topo_remove_parity;
        self.topo_add_parity += rhs.topo_add_parity;
        self.topo_larger_spare += rhs.topo_larger_spare;
        self.shape_mixed_au += rhs.shape_mixed_au;
        self.shape_single_data += rhs.shape_single_data;
        self.shape_wide_multipage += rhs.shape_wide_multipage;
        self.shape_triple_parity += rhs.shape_triple_parity;
        self.shape_extreme_ragged += rhs.shape_extreme_ragged;
        self.shape_tiny_subregion += rhs.shape_tiny_subregion;
        self.verify_runs += rhs.verify_runs;
        self.verify_corrupt_runs += rhs.verify_corrupt_runs;
        self.cancelled_jobs += rhs.cancelled_jobs;
        self.cancel_verify_runs += rhs.cancel_verify_runs;
        self.cancel_scrub_runs += rhs.cancel_scrub_runs;
        self.cancel_rebuild_runs += rhs.cancel_rebuild_runs;
        self.multi_crash_checkpoint_resumes += rhs.multi_crash_checkpoint_resumes;
        self.reentrant_polls += rhs.reentrant_polls;
        self.external_intent_faults += rhs.external_intent_faults;
        self.stale_parity_epoch_checks += rhs.stale_parity_epoch_checks;
        self.multi_reboot_dirty_audits += rhs.multi_reboot_dirty_audits;
        self.flush_eio_faults += rhs.flush_eio_faults;
        self.recover_fault_runs += rhs.recover_fault_runs;
        self.unaligned_verify_runs += rhs.unaligned_verify_runs;
        self.one_byte_corruptions += rhs.one_byte_corruptions;
        self.multi_parity_corruptions += rhs.multi_parity_corruptions;
        self.scrub_cancel_races += rhs.scrub_cancel_races;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShapeKind {
    Baseline,
    SingleData,
    WideMultiPage,
    TripleParity,
    ExtremeRagged,
    TinySubRegion,
}

#[derive(Clone)]
struct Geometry {
    data_lens: Vec<u64>,
    n_parity: u32,
    granule: u64,
    region: u64,
    data_au: Vec<u32>,
    parity_au: Vec<u32>,
    intent_regions_override: Option<u64>,
    shape_kind: ShapeKind,
}

impl Geometry {
    fn is_baseline_512(&self) -> bool {
        self.intent_regions_override.is_none()
            && self.data_au.iter().all(|&a| a == 512)
            && self.parity_au.iter().all(|&a| a == 512)
    }

    fn intent_region_count(&self, pcover: u64) -> u64 {
        let min_rc = pcover.div_ceil(self.region);
        self.intent_regions_override
            .map_or(min_rc, |ov| ov.max(min_rc))
    }

    fn parity_dev_len(&self, pcover: u64) -> u64 {
        testkit::parity_dev_len(pcover, self.region)
    }

    fn intent_dev_len(&self, pcover: u64) -> u64 {
        device_len_required(self.intent_region_count(pcover))
    }

    async fn create_intent(
        &self,
        dev: &SimDev,
        pcover: u64,
        all_dirty: bool,
    ) -> Result<IntentLog<SimDev>, String> {
        let rc = self.intent_region_count(pcover);
        let mut parity_uuid = FUZZ_UUID;
        parity_uuid[15] ^= 0x5A;
        let log = IntentLog::create(
            dev.clone(),
            IntentParams::new(FUZZ_UUID, parity_uuid, self.region, rc),
        )
        .await
        .map_err(|e| format!("intent create: {e}"))?;
        if all_dirty {
            log.mark_dirty(0..rc)
                .await
                .map_err(|e| format!("mark all dirty: {e}"))?;
        }
        Ok(log)
    }

    async fn open_or_recreate_intent(
        &self,
        dev: &SimDev,
        pcover: u64,
    ) -> Result<IntentLog<SimDev>, String> {
        match IntentLog::open(dev.clone()).await {
            Ok(log) => Ok(log),
            Err(IntentError::NoValidHeader) => self.create_intent(dev, pcover, true).await,
            Err(e) => Err(format!("intent open: {e}")),
        }
    }
}

fn aligned_ragged_tail(granule: u64, align: u64, rng: &mut ChaCha8Rng) -> u64 {
    let steps = granule / align;
    if steps > 1 && rng.random_bool(0.4) {
        rng.random_range(1..steps) * align
    } else {
        granule
    }
}

fn pick_geometry(seed: u64, cfg: &FuzzConfig) -> Geometry {
    if !cfg.shapes {
        let mut rng = substream(seed, "geometry");
        let granule = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
        let n_data = rng.random_range(2..=4usize);
        // P up to 3: the RS codec is proptested to 3 but P=3 never reached
        // `ArrayCore` before this — now it composes through every phase.
        let n_parity = rng.random_range(1..=3u32);
        // Region size = granule * {4,8,16} (all powers of two, so `region` stays a
        // power-of-two multiple of `granule`, as `ArrayLayout` requires). Varying
        // it slides the intent region boundaries so wide lanes (see `plan_lanes`)
        // sometimes straddle a region edge.
        let region_mult = *[4u64, 8, 16].choose(&mut rng).unwrap();
        // Occasionally make ONE data disk much deeper than its peers: its granule
        // count drives `pcover`, so the array gains several intent regions (>= 4-8
        // when paired with a smaller region multiplier) and the shallow peers are
        // deeply zero-extended for parity — exercising the region state machine and
        // the zero-extension read path far past their own lengths.
        let deep = rng.random_bool(0.25);
        let deep_idx = if deep {
            rng.random_range(0..n_data)
        } else {
            usize::MAX
        };
        let data_lens = (0..n_data)
            .map(|i| {
                let gc = if i == deep_idx {
                    rng.random_range(16..=40u64)
                } else {
                    rng.random_range(3..=6u64)
                };
                // Sometimes a ragged tail (512-aligned) for zero-extension.
                let tail: u64 = if rng.random_bool(0.4) {
                    rng.random_range(1..=(granule / 512 - 1)) * 512
                } else {
                    granule
                };
                (gc - 1) * granule + tail
            })
            .collect();
        return Geometry {
            data_lens,
            n_parity,
            granule,
            region: granule * region_mult,
            data_au: vec![512; n_data],
            parity_au: vec![512; n_parity as usize],
            intent_regions_override: None,
            shape_kind: ShapeKind::Baseline,
        };
    }

    // Extreme shapes + mixed `atomic_unit` mode (strictly new substream label).
    let mut rng = substream(seed, "shape-geometry");
    let shape_kind = if cfg.chaos {
        match rng.random_range(0..7u32) {
            0 => ShapeKind::SingleData,
            1 => ShapeKind::WideMultiPage,
            2 => ShapeKind::TripleParity,
            3 => ShapeKind::ExtremeRagged,
            4 => ShapeKind::TinySubRegion,
            _ => ShapeKind::Baseline,
        }
    } else {
        match rng.random_range(0..5u32) {
            0 => ShapeKind::SingleData,
            1 => ShapeKind::WideMultiPage,
            2 => ShapeKind::TripleParity,
            3 => ShapeKind::ExtremeRagged,
            _ => ShapeKind::TinySubRegion,
        }
    };

    let (n_data, n_parity, granule, region_mult, intent_regions_override) = match shape_kind {
        ShapeKind::SingleData => {
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[2u64, 4, 8].choose(&mut rng).unwrap();
            (1usize, rng.random_range(1..=2u32), g, rm, None)
        }
        ShapeKind::WideMultiPage => {
            let nd = rng.random_range(10..=12usize);
            let np = rng.random_range(1..=3u32);
            let rm = *[2u64, 4].choose(&mut rng).unwrap();
            (nd, np, 8 * 1024u64, rm, Some(REGIONS_PER_PAGE + 64))
        }
        ShapeKind::TripleParity => {
            // N >= 4 guarantees 1..=3 victims AND 4 beyond-tolerance victims
            // leave >= 1 healthy data disk + >= 1 writable parity disk.
            let nd = rng.random_range(4..=6usize);
            let rm = *[2u64, 4].choose(&mut rng).unwrap();
            (nd, 3u32, 8 * 1024u64, rm, None)
        }
        ShapeKind::ExtremeRagged => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let rm = *[4u64, 8].choose(&mut rng).unwrap();
            (nd, np, 8 * 1024u64, rm, None)
        }
        ShapeKind::TinySubRegion => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[4u64, 8, 16].choose(&mut rng).unwrap();
            (nd, np, g, rm, None)
        }
        ShapeKind::Baseline => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[4u64, 8, 16].choose(&mut rng).unwrap();
            (nd, np, g, rm, None)
        }
    };

    // Mixed `atomic_unit ∈ {512, 4096}`: 512e data + 4Kn parity, 4Kn data +
    // 512e parity, per-disk heterogeneous, or homogeneous.
    let (data_au, parity_au) = match rng.random_range(0..10u32) {
        0..=3 => (vec![512u32; n_data], vec![4096u32; n_parity as usize]),
        4..=7 => (vec![4096u32; n_data], vec![512u32; n_parity as usize]),
        8 => {
            let mut dau: Vec<u32> = (0..n_data)
                .map(|_| if rng.random_bool(0.5) { 4096 } else { 512 })
                .collect();
            let mut pau: Vec<u32> = (0..n_parity)
                .map(|_| if rng.random_bool(0.5) { 4096 } else { 512 })
                .collect();
            // Ensure at least one 512 and one 4096 exist across the array.
            if dau.iter().chain(&pau).all(|&a| a == 512) {
                pau[0] = 4096;
            } else if dau.iter().chain(&pau).all(|&a| a == 4096) {
                dau[0] = 512;
            }
            (dau, pau)
        }
        _ => {
            let au = if rng.random_bool(0.5) {
                4096u32
            } else {
                512u32
            };
            (vec![au; n_data], vec![au; n_parity as usize])
        }
    };

    // Under immutable pool `io_align` (Option 3A), every vdev enforces
    // `pool_au = max(all data_au, all parity_au)`.
    let max_par_au = data_au
        .iter()
        .chain(&parity_au)
        .copied()
        .max()
        .unwrap_or(512);
    let data_lens: Vec<u64> = match shape_kind {
        ShapeKind::SingleData => {
            let align = max_par_au as u64;
            let gc = rng.random_range(3..=8u64);
            vec![(gc - 1) * granule + aligned_ragged_tail(granule, align, &mut rng)]
        }
        ShapeKind::WideMultiPage => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(2..=4u64);
                (gc - 1) * granule + aligned_ragged_tail(granule, align, &mut rng)
            })
            .collect(),
        ShapeKind::TripleParity => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(3..=5u64);
                (gc - 1) * granule + aligned_ragged_tail(granule, align, &mut rng)
            })
            .collect(),
        ShapeKind::ExtremeRagged => {
            let shallow_idx = rng.random_range(0..n_data);
            let deep_idx = (shallow_idx + rng.random_range(1..n_data)) % n_data;
            (0..n_data)
                .map(|i| {
                    let align = max_par_au as u64;
                    if i == shallow_idx {
                        granule
                    } else if i == deep_idx {
                        // Guarantees max_len / min_len ∈ [9, 16] (>= 8..16x).
                        rng.random_range(9..=16u64) * granule
                    } else {
                        let gc = rng.random_range(2..=4u64);
                        (gc - 1) * granule + aligned_ragged_tail(granule, align, &mut rng)
                    }
                })
                .collect()
        }
        ShapeKind::TinySubRegion => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(1..=2u64);
                if gc == 1 {
                    granule
                } else {
                    granule + aligned_ragged_tail(granule, align, &mut rng)
                }
            })
            .collect(),
        ShapeKind::Baseline => {
            let deep = rng.random_bool(0.25);
            let deep_idx = if deep {
                rng.random_range(0..n_data)
            } else {
                usize::MAX
            };
            (0..n_data)
                .map(|i| {
                    let align = max_par_au as u64;
                    let gc = if i == deep_idx {
                        rng.random_range(12..=24u64)
                    } else {
                        rng.random_range(3..=6u64)
                    };
                    (gc - 1) * granule + aligned_ragged_tail(granule, align, &mut rng)
                })
                .collect()
        }
    };

    Geometry {
        data_lens,
        n_parity,
        granule,
        region: granule * region_mult,
        data_au,
        parity_au,
        intent_regions_override,
        shape_kind,
    }
}

async fn build_rig(seed: u64, geo: &Geometry) -> Result<SimRig, String> {
    if geo.is_baseline_512() {
        return SimRig::build(seed, &geo.data_lens, geo.n_parity, rig_params(geo)).await;
    }
    let n_data = geo.data_lens.len() as u32;
    let layout = ArrayLayout::new(geo.granule, geo.region, n_data, geo.n_parity)
        .map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.granule);
    let data: Vec<SimDev> = geo
        .data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            SimDev::with_atomic_unit(l, geo.data_au[i], substream(seed, &format!("data{i}")))
        })
        .collect();
    let plen = geo.parity_dev_len(pc);
    let parity: Vec<SimDev> = (0..geo.n_parity as usize)
        .map(|j| {
            SimDev::with_atomic_unit(
                plen,
                geo.parity_au[j],
                substream(seed, &format!("parity{j}")),
            )
        })
        .collect();
    let ilen = geo.intent_dev_len(pc);
    let intent_devs: Vec<SimDev> = (0..geo.n_parity as usize)
        .map(|j| SimDev::new(ilen, substream(seed, &format!("intent{j}"))))
        .collect();

    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.create_intent(dev, pc, false).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

async fn reopen_rig(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
) -> Result<SimRig, String> {
    if geo.is_baseline_512()
        && data
            .iter()
            .zip(&geo.data_lens)
            .all(|(d, &len)| d.len_bytes() == len)
    {
        return SimRig::reopen(
            data,
            parity,
            intent_devs,
            &geo.data_lens,
            geo.n_parity,
            rig_params(geo),
        )
        .await;
    }
    let n_data = geo.data_lens.len() as u32;
    let layout = ArrayLayout::new(geo.granule, geo.region, n_data, geo.n_parity)
        .map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.granule);
    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.open_or_recreate_intent(dev, pc).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

async fn reopen_rig_with_absent(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
    absent_data: &[usize],
    failed_parity: &[usize],
) -> Result<SimRig, String> {
    let params = rig_params(geo);
    let data_specs: Vec<DataSlotSpec> = data
        .iter()
        .zip(&geo.data_lens)
        .enumerate()
        .map(|(i, (d, &len))| {
            if absent_data.contains(&i) {
                DataSlotSpec::absent(len, geo.data_au[i])
            } else {
                DataSlotSpec::healthy_clamped(d.clone(), len)
            }
        })
        .collect();
    let parity_specs: Vec<ParitySlotSpec> = parity
        .iter()
        .zip(&intent_devs)
        .enumerate()
        .map(|(j, (pdev, idev))| {
            if failed_parity.contains(&j) {
                ParitySlotSpec::failed(pdev.len_bytes(), pdev.io_align())
            } else {
                ParitySlotSpec::healthy(pdev.clone(), idev.clone(), IntentInitMode::OpenOrRecreate)
                    .with_intent_regions(geo.intent_regions_override)
            }
        })
        .collect();
    let core = testkit::assemble_sim_core(params, data_specs, parity_specs, None).await?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

async fn reopen_rig_degraded(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
    failed_parity: &[usize],
) -> Result<SimRig, String> {
    reopen_rig_with_absent(geo, data, parity, intent_devs, &[], failed_parity).await
}

async fn reopen_rig_all_dirty(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
) -> Result<SimRig, String> {
    let n_data = geo.data_lens.len() as u32;
    let layout = ArrayLayout::new(geo.granule, geo.region, n_data, geo.n_parity)
        .map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.granule);
    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.create_intent(dev, pc, true).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble all-dirty: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

const FUZZ_UUID: [u8; 16] = [0xFA; 16];

/// Rig knobs for the fuzz geometry: parity members are the usable prefix of
/// each disk (data members are zero-based full windows), and each parity
/// disk's tail metadata window carries its own intent log.
fn rig_params(geo: &Geometry) -> RigParams {
    RigParams::new(geo.granule, geo.region, FUZZ_UUID)
}

struct Harness {
    seed: u64,
    geo: Geometry,
    exe: SimExecutor,
    rig: SimRig,
    shadow: Vec<Vec<u8>>,
    epoch: u64,
    summary: FuzzSummary,
}

macro_rules! ensure {
    ($h:expr, $cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err(Failure {
            suite: "array",
            profile: None, seed: $h.seed, context: format!($($arg)*) });
        }
    };
}

impl Harness {
    fn granules(&self, len: u64) -> u64 {
        len.div_ceil(self.geo.granule)
    }

    fn pcover(&self) -> u64 {
        let max = self.geo.data_lens.iter().copied().max().unwrap();
        self.granules(max) * self.geo.granule
    }

    fn drive<T: 'static>(
        &mut self,
        fut: impl std::future::Future<Output = T> + 'static,
        what: &str,
    ) -> Result<T, Failure> {
        testkit::try_drive(&mut self.exe, fut).map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: self.seed,
            context: format!("{what}: executor stalled/budget ({out:?})"),
        })
    }

    /// Full read-back of every vdev through the core vs the shadow.
    fn verify_shadow(&mut self, what: &str) -> Result<(), Failure> {
        let core = self.rig.core.clone();
        let lens = self.geo.data_lens.clone();
        let shadow = self.shadow.clone();
        let granule = self.geo.granule;
        self.drive(
            async move { testkit::verify_all(&core, &lens, &shadow, granule).await },
            what,
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: self.seed,
            context: format!("{what}: {context}"),
        })
    }

    /// Parity codeword audit on durable snapshots. Call only when settled.
    /// Audits parity bytes [0, pcover) only: the parity-data window is based
    /// at 0, and everything above `usable()` is the tail metadata window
    /// (the intent log), which is not parity.
    fn audit_durable(&mut self, what: &str) -> Result<(), Failure> {
        testkit::check_parity(
            &self.rig.data,
            &self.rig.parity,
            &self.geo.data_lens,
            self.geo.n_parity,
            self.geo.granule,
            None,
        )
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed: self.seed,
            context: format!("{what}: write hole — {e}"),
        })
    }
}

/// Per-epoch write plan: unique (vdev, lane) targets.
struct Lane {
    vdev: usize,
    off: u64,
    payload: Vec<u8>,
}

fn plan_lanes(
    seed: u64,
    epoch: u64,
    geo: &Geometry,
    core: &ArrayCore<SimDev>,
    count: u32,
) -> Vec<Lane> {
    let mut rng = substream(seed, &format!("lanes-{epoch}"));
    // Baseline sub-granule lane (the historical size), and a "wide" lane that
    // deliberately spans 1.5-2.5 granules so a seeded fraction (~1/3) of writes
    // cross a granule boundary — exercising multi-granule stripe locking,
    // multi-granule RMW and one-call multi-region `mark_regions_dirty` (and,
    // with a larger region multiplier, occasionally a region boundary too).
    let small = 4096u64.min(geo.granule / 2);
    // Walk each disk left-to-right, choosing a size per slot and advancing the
    // cursor by exactly that size, so lanes stay DISJOINT (the oracle's
    // per-lane read-back / adopt logic requires non-overlap). Sizes and offsets
    // are aligned to each vdev's `core.vdev_io_align(v)`.
    let mut slots: Vec<(usize, u64, u64)> = Vec::new();
    for (v, &vlen) in geo.data_lens.iter().enumerate() {
        let align = core.vdev_io_align(v).unwrap_or(512) as u64;
        let small_v = small.max(align).min(geo.granule);
        let mut off = 0;
        while off + small_v <= vlen {
            let mut size = if rng.random_bool(1.0 / 3.0) {
                // 1.5-2.5 granules, aligned to `vdev_io_align(v)`; always >= 2 granules of span.
                let lo = geo.granule * 3 / 2;
                let hi = geo.granule * 5 / 2;
                ((rng.random_range(lo..=hi) / align) * align).max(small_v)
            } else {
                small_v
            };
            // A wide lane that overruns the disk tail falls back to `small_v`
            // (which always fits — the loop guard guarantees it).
            if off + size > vlen {
                size = small_v;
            }
            slots.push((v, off, size));
            off += size;
        }
    }
    slots.shuffle(&mut rng);
    slots
        .into_iter()
        .take(count as usize)
        .enumerate()
        .map(|(k, (vdev, off, size))| {
            let mut prng = substream(seed, &format!("pay-{epoch}-{k}"));
            let payload: Vec<u8> = (0..size as usize).map(|_| prng.random()).collect();
            Lane { vdev, off, payload }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ev {
    Acked { lane: usize },
    FlushIssued { vdev: usize, fid: usize },
    FlushDone { fid: usize },
}

fn committed(events: &[Ev], lanes: &[Lane]) -> Vec<usize> {
    let mut out = Vec::new();
    for (idx, ev) in events.iter().enumerate() {
        if let Ev::FlushIssued { vdev, fid } = *ev
            && events[idx..].contains(&Ev::FlushDone { fid })
        {
            for prior in &events[..idx] {
                if let Ev::Acked { lane } = *prior
                    && lanes[lane].vdev == vdev
                    && !out.contains(&lane)
                {
                    out.push(lane);
                }
            }
        }
    }
    out
}

pub fn fuzz_one(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    fuzz_one_inner(seed, cfg).map_err(|f| f.with_profile(cfg.profile))
}

/// Assert that the default array fuzzer ([`FuzzProfile::Standard`]) catches
/// the named canary bug within `max_seeds` deterministic seeds.
pub fn assert_array_fuzzer_catches_canary(name: &str, max_seeds: u64) {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    for k in 0..max_seeds {
        let seed = 0xCA4A_0000 + k;
        if let Err(f) = fuzz_one(seed, &cfg) {
            eprintln!("canary '{name}' caught on seed {seed:#x} (iter {k}): {f}");
            return;
        }
    }
    panic!("default array fuzzer (Standard) failed to catch canary '{name}' in {max_seeds} seeds");
}

fn fuzz_one_inner(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    let geo = pick_geometry(seed, cfg);
    let mut exe = SimExecutor::from_seed(seed);
    exe.set_reentrant(cfg.reentrant_wakers);

    let rig = {
        let g = geo.clone();
        let slot: Rc<RefCell<Option<Result<SimRig, String>>>> = Rc::new(RefCell::new(None));
        let s2 = slot.clone();
        exe.spawn(async move {
            *s2.borrow_mut() = Some(build_rig(seed, &g).await);
        });
        exe.run_until_stalled();
        let taken = slot.borrow_mut().take();
        taken
            .expect("rig future completed")
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?
    };

    let shadow = geo
        .data_lens
        .iter()
        .map(|&l| vec![0u8; l as usize])
        .collect();
    let mut summary = FuzzSummary::default();
    let has_512 = geo.data_au.contains(&512) || geo.parity_au.contains(&512);
    let has_4k = geo.data_au.contains(&4096) || geo.parity_au.contains(&4096);
    if has_512 && has_4k {
        summary.shape_mixed_au += 1;
    }
    match geo.shape_kind {
        ShapeKind::SingleData => summary.shape_single_data += 1,
        ShapeKind::WideMultiPage => summary.shape_wide_multipage += 1,
        ShapeKind::TripleParity => summary.shape_triple_parity += 1,
        ShapeKind::ExtremeRagged => summary.shape_extreme_ragged += 1,
        ShapeKind::TinySubRegion => summary.shape_tiny_subregion += 1,
        ShapeKind::Baseline => {}
    }

    let mut h = Harness {
        seed,
        geo,
        exe,
        rig,
        shadow,
        epoch: 0,
        summary,
    };

    let mut phase_rng = substream(seed, "phases");
    let phase_arms = if cfg.chaos {
        11u32
    } else if cfg.shapes {
        8u32
    } else {
        6u32
    };
    for phase in 0..cfg.phases {
        h.summary.phases = phase + 1;
        match phase_rng.random_range(0..phase_arms) {
            0 => workload_phase(&mut h, cfg)?,
            1 => crash_phase(&mut h, cfg, &mut phase_rng)?,
            2 => corrupt_phase(&mut h, &mut phase_rng)?,
            3 => fail_rebuild_phase(&mut h, cfg, &mut phase_rng)?,
            4 => fault_phase(&mut h, cfg, &mut phase_rng)?,
            5 => degraded_crash_phase(&mut h, cfg)?,
            arm if cfg.chaos && (6..=8).contains(&arm) => chaos_phase(&mut h, cfg)?,
            _ => topology_phase(&mut h, cfg)?,
        }
        h.verify_shadow(&format!("phase {phase} read-back"))?;
    }

    // Final settle + total audit.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "final settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("final audit")?;

    // F10: Unaligned / sub-granule verify_shadow check when any vdev is 512B-aligned.
    unaligned_verify_shadow(&mut h)?;

    // F10: External intent (`IntentLocation::External`) + `DiskTarget::Intent`
    // fault resilience (transient & fatal EIO across both policies — catches
    // `canary-offarray-fail-parity-on-intent-eio`).
    if cfg.external_intent {
        external_intent_fault_phase(&mut h)?;
    }

    // F10: Stale-parity replug / epoch fencing (`fence_absent_parity_for_rw_degraded`
    // + `IntentParams::matches_expected` — catches `canary-stale-parity-epoch`).
    if cfg.epoch_fencing {
        stale_parity_epoch_phase(&mut h)?;
    }

    // F10: Faults injected during `recover()` (transient EIO retry + dirty retention).
    let mut extra_rng = substream(seed, "f10-extras");
    if extra_rng.random_bool(0.65) {
        recover_fault_phase(&mut h, &mut extra_rng)?;
    }

    // F10 / P0-1: Guarantee frequent multi-reboot beyond-tolerance dirty audits
    // even when random phase picks skipped `degraded_crash_phase`.
    if h.summary.multi_reboot_dirty_audits == 0 && extra_rng.random_bool(0.75) {
        beyond_tolerance_scratch_check(&mut h)?;
    }

    h.summary.reentrant_polls = h.exe.reentrant_poll_count();
    Ok(h.summary)
}

/// F10: Verify sub-granule 512-byte offset/length reads against `h.shadow`
/// whenever a vdev supports 512-byte alignment and is at least 1024 bytes.
fn unaligned_verify_shadow(h: &mut Harness) -> Result<(), Failure> {
    let mut checked = false;
    let mut urng = substream(h.seed, "unaligned-verify");
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        let align = h.rig.core.vdev_io_align(v).unwrap_or(4096) as u64;
        if align >= h.geo.granule || vlen < align * 2 {
            continue;
        }
        let max_slots = vlen / align;
        let slot = urng.random_range(1..max_slots);
        let max_len_slots = (max_slots - slot).clamp(1, 3);
        let len_slots = urng.random_range(1..=max_len_slots);
        let off = slot * align;
        let len = (len_slots * align) as usize;
        let expected = h.shadow[v][off as usize..off as usize + len].to_vec();
        let core = h.rig.core.clone();
        let got = h
            .drive(
                async move {
                    let mut buf = AlignedBuf::new(len);
                    core.read(v, off, &mut buf)
                        .await
                        .map_err(|e| format!("unaligned read vdev {v} off {off} len {len}: {e}"))?;
                    Ok::<_, String>(buf.as_slice().to_vec())
                },
                "unaligned verify_shadow",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
        ensure!(
            h,
            got == expected,
            "unaligned verify_shadow mismatch vdev {v} off {off} len {len}"
        );
        checked = true;
    }
    if checked {
        h.summary.unaligned_verify_runs += 1;
    }
    Ok(())
}

/// F10: Exercise `IntentLocation::External` + `DiskTarget::Intent` fault
/// injection across both `DegradeIntent` and `FailClosed` policies and both
/// transient and fatal `ErrIo`. Asserts that a healthy parity disk is NEVER
/// falsely failed by an external intent error (catches
/// `canary-offarray-fail-parity-on-intent-eio`), that fatal errors latch
/// `intent_degraded`, and that transient errors do NOT latch `intent_degraded`
/// (`P2-C2`).
fn external_intent_fault_phase(h: &mut Harness) -> Result<(), Failure> {
    let mut erng = substream(h.seed, "ext-intent-fault");
    let scratch_seed = h.seed ^ 0x0FFA_117E_0000_0001;
    for policy in [
        ExternalIntentErrorPolicy::DegradeIntent,
        ExternalIntentErrorPolicy::FailClosed,
    ] {
        let mut exe = SimExecutor::from_seed(scratch_seed);
        let data_lens = h.geo.data_lens.clone();
        let g = h.geo.clone();
        let params = rig_params(&g);
        let pcover = testkit::pcover(&data_lens, g.granule);
        let data_specs: Vec<DataSlotSpec> = data_lens
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                DataSlotSpec::healthy(SimDev::with_atomic_unit(
                    len,
                    g.data_au[i],
                    substream(scratch_seed, &format!("ext-d{i}")),
                ))
            })
            .collect();
        let mut intent_devs = Vec::with_capacity(g.n_parity as usize);
        let mut parity_specs = Vec::with_capacity(g.n_parity as usize);
        for j in 0..g.n_parity as usize {
            let pdev = SimDev::with_atomic_unit(
                g.parity_dev_len(pcover),
                g.parity_au[j],
                substream(scratch_seed, &format!("ext-p{j}")),
            );
            let idev = SimDev::new(
                g.intent_dev_len(pcover),
                substream(scratch_seed, &format!("ext-i{j}")),
            );
            intent_devs.push(idev.clone());
            parity_specs.push(
                ParitySlotSpec::healthy_with_mode(
                    pdev,
                    idev,
                    IntentInitMode::CreateClean,
                    SimIntentMode::External(policy),
                )
                .with_intent_regions(g.intent_regions_override),
            );
        }
        let core = testkit::try_drive(&mut exe, async move {
            testkit::assemble_sim_core(params, data_specs, parity_specs, None).await
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("external-intent assemble stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;

        let align = core.vdev_io_align(0).unwrap_or(512) as usize;
        let len = align.min(data_lens[0] as usize);
        let mut buf = AlignedBuf::new(len);
        for b in buf.as_mut_slice() {
            *b = erng.random();
        }

        // Step 1: Transient EIO on external intent[0] must NOT latch intent_degraded
        // and must NOT fail Parity(0).
        intent_devs[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: true });
        {
            let c = core.clone();
            let b = buf.as_slice().to_vec();
            let _ = testkit::try_drive(&mut exe, async move {
                let mut ab = AlignedBuf::new(b.len());
                ab.as_mut_slice().copy_from_slice(&b);
                c.write(0, 0, &ab).await
            })
            .map_err(|out| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("external-intent transient write stalled ({out:?})"),
            })?;
        }
        intent_devs[0].clear_faults();
        ensure!(
            h,
            !core.parity_intent_degraded(0),
            "transient external intent EIO latched intent_degraded under {policy:?}"
        );
        let p0_health = core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0))
            .map(|(_, hl)| hl);
        ensure!(
            h,
            p0_health == Some(DiskHealth::Healthy),
            "transient external intent EIO changed Parity(0) health to {p0_health:?} under {policy:?}"
        );

        // Step 2: Fatal EIO on external intent[0] must latch intent_degraded
        // WITHOUT failing the healthy Parity(0) disk!
        intent_devs[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        {
            let c = core.clone();
            let b = buf.as_slice().to_vec();
            let _ = testkit::try_drive(&mut exe, async move {
                let mut ab = AlignedBuf::new(b.len());
                ab.as_mut_slice().copy_from_slice(&b);
                c.write(0, 0, &ab).await
            })
            .map_err(|out| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("external-intent fatal write stalled ({out:?})"),
            })?;
        }
        intent_devs[0].clear_faults();
        let p0_health = core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0))
            .map(|(_, hl)| hl);
        ensure!(
            h,
            p0_health == Some(DiskHealth::Healthy),
            "fatal external intent EIO falsely failed Parity(0) ({p0_health:?}) under {policy:?}"
        );
        ensure!(
            h,
            core.parity_intent_degraded(0),
            "fatal external intent EIO did not latch intent_degraded under {policy:?}"
        );
    }
    h.summary.external_intent_faults += 1;
    Ok(())
}

/// F10: Exercise stale-parity replug / epoch fencing: create an intent log at
/// `parity_epoch = E`, fence the absent parity member via
/// `ArrayMeta::fence_absent_parity_for_rw_degraded`, assert `parity_epoch`
/// incremented, and assert the reopened stale intent log is rejected by
/// `IntentParams::matches_expected` (catches `canary-stale-parity-epoch`).
fn stale_parity_epoch_phase(h: &mut Harness) -> Result<(), Failure> {
    let mut erng = substream(h.seed, "stale-parity-epoch");
    let start_epoch: u64 = erng.random_range(0..=100);
    let make_uuid = |tag: u8, idx: u8| {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1] = idx;
        b[2..10].copy_from_slice(&h.seed.to_le_bytes());
        Guid(b)
    };
    let pool_guid = PoolGuid::try_new(make_uuid(0xAA, 0)).expect("non-zero pool guid");
    let p0_uuid = PayloadPartUuid::try_new(make_uuid(0xE0, 0)).expect("non-zero parity uuid");
    let mut members = Vec::with_capacity(h.geo.data_lens.len() + 1);
    for (i, &len) in h.geo.data_lens.iter().enumerate() {
        members.push(MemberMeta::new_data(
            PayloadPartUuid::try_new(make_uuid(0xD0, i as u8)).expect("non-zero data uuid"),
            DataSlot::new(i as u8).expect("valid slot"),
            MemberState::Ok,
            len.max(512),
            None,
        ));
    }
    let p0_idx = members.len();
    members.push(MemberMeta::new_parity(
        p0_uuid,
        ParityKind::P,
        MemberState::Ok,
        h.geo.parity_dev_len(h.pcover()).max(512),
        start_epoch,
        None,
        None,
    ));
    let mut meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: pool_guid,
        array_name: PoolName::new(format!("ep-{}", h.seed)).expect("valid pool name"),
        granule_size: h.geo.granule,
        region_size: h.geo.region,
        io_align: h.geo.data_au.iter().copied().max().unwrap_or(512),
        expected_host_replicas: 1,
        members,
        lineage: vec![],
    };

    let rc = h.geo.intent_region_count(h.pcover());
    let idev = SimDev::new(
        device_len_required(rc),
        substream(h.seed, "stale-epoch-intent"),
    );
    let old_params =
        IntentParams::new(*pool_guid.as_bytes(), *p0_uuid.as_bytes(), h.geo.region, rc)
            .with_epoch(start_epoch);
    let mut exe = SimExecutor::from_seed(h.seed ^ 0xE90C_4F00);
    {
        let d = idev.clone();
        let p = old_params.clone();
        testkit::try_drive(&mut exe, async move { IntentLog::create(d, p).await })
            .map_err(|out| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("stale-parity-epoch create stalled ({out:?})"),
            })?
            .map_err(|e| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("stale-parity-epoch create failed: {e}"),
            })?;
    }

    // Fence absent P0 before degraded R/W.
    let fenced = meta
        .fence_absent_parity_for_rw_degraded(&[p0_uuid])
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("fence_absent_parity_for_rw_degraded failed: {e}"),
        })?;
    ensure!(
        h,
        fenced == vec![p0_uuid] && meta.members[p0_idx].state == MemberState::Failed,
        "expected P0 fenced Ok->Failed, got fenced={fenced:?} state={:?}",
        meta.members[p0_idx].state
    );
    let new_epoch = meta.members[p0_idx].parity_epoch();
    ensure!(
        h,
        new_epoch > start_epoch,
        "stale parity epoch was not incremented on fence: start={start_epoch}, after={new_epoch}"
    );

    // Reopen stale intent log and assert epoch mismatch rejects replug.
    let expected_params =
        IntentParams::new(*pool_guid.as_bytes(), *p0_uuid.as_bytes(), h.geo.region, rc)
            .with_epoch(new_epoch);
    let opened = {
        let d = idev;
        testkit::try_drive(&mut exe, async move { IntentLog::open(d).await })
            .map_err(|out| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("stale-parity-epoch open stalled ({out:?})"),
            })?
            .map_err(|e| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("stale-parity-epoch open failed: {e}"),
            })?
    };
    ensure!(
        h,
        !opened.params().matches_expected(&expected_params),
        "stale parity intent log (epoch={}) erroneously matched expected epoch={new_epoch}",
        opened.params().parity_epoch()
    );
    h.summary.stale_parity_epoch_checks += 1;
    Ok(())
}

/// F10: Inject a transient `ErrIo` during `recover()`, verify `recover()`
/// propagates the error without clearing dirty bits, then clear the fault and
/// confirm a second `recover()` completes cleanly with consistent parity.
fn recover_fault_phase(h: &mut Harness, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    let idx = h.summary.recover_fault_runs + 1;
    let scratch_seed = h.seed ^ (idx as u64).wrapping_mul(0xC0FF_EE42_0000_0001);
    let mut exe = SimExecutor::from_seed(scratch_seed);
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move { build_rig(scratch_seed, &g).await })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("recover-fault build stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    let align = rig.core.vdev_io_align(0).unwrap_or(512) as usize;
    let len = align.min(h.geo.data_lens[0] as usize);
    let mut pay = vec![0u8; len];
    for b in &mut pay {
        *b = rng.random();
    }
    {
        let core = rig.core.clone();
        let p = pay.clone();
        testkit::try_drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(p.len());
            buf.as_mut_slice().copy_from_slice(&p);
            core.write(0, 0, &buf).await.map_err(|e| e.to_string())?;
            core.flush(0).await.map_err(|e| e.to_string())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("recover-fault write stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }
    testkit::power_cut_all(&rig);
    let (data, parity, intents) = (rig.data.clone(), rig.parity.clone(), rig.intents.clone());
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move {
        reopen_rig(&g, data, parity, intents).await
    })
    .map_err(|out| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context: format!("recover-fault reopen stalled ({out:?})"),
    })?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;

    // Inject transient EIO during recover() on a data or parity disk.
    let fault_parity = rng.random_bool(0.5);
    let target_dev = if fault_parity {
        &rig.parity[0]
    } else {
        &rig.data[0]
    };
    let fault_op = if fault_parity {
        OpKind::Write
    } else {
        OpKind::Read
    };
    target_dev.set_fault_all(fault_op, FaultAction::ErrIo { transient: true });
    let rec_err = {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move { core.recover().await }).map_err(|out| {
            Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("recover-fault recover1 stalled ({out:?})"),
            }
        })?
    };
    target_dev.clear_faults();
    ensure!(
        h,
        rec_err.is_err(),
        "recover() succeeded despite sticky transient {fault_op:?} EIO on {}",
        if fault_parity { "parity[0]" } else { "data[0]" }
    );
    ensure!(
        h,
        !rig.core.dirty_region_union().is_empty(),
        "failed recover() cleared dirty regions"
    );

    // Retry recover() cleanly — must succeed and restore full consistency.
    {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move {
            let r = core.recover().await.map_err(|e| e.to_string())?;
            if r.unrecoverable_granules != 0 {
                return Err(format!("recover retry had unrecoverable: {r:?}"));
            }
            core.settle().await.map_err(|e| e.to_string())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("recover-fault retry stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }
    testkit::check_parity(
        &rig.data,
        &rig.parity,
        &h.geo.data_lens,
        h.geo.n_parity,
        h.geo.granule,
        None,
    )
    .map_err(|e| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context: format!("recover-fault post-retry parity audit: {e}"),
    })?;
    h.summary.recover_fault_runs += 1;
    Ok(())
}

/// Shared async task completion slot used by concurrent fuzz scenarios.
type TaskSlot<T> = Rc<RefCell<Option<Result<T, String>>>>;

/// Helper: read `dev_writes` for `target` from `ArrayCore::disk_metrics()`.
fn disk_dev_writes(core: &ArrayCore<SimDev>, target: DiskRef) -> u64 {
    core.disk_metrics()
        .into_iter()
        .find(|(d, _)| *d == target)
        .map(|(_, m)| m.dev_writes)
        .unwrap_or(0)
}

/// Probe `RangeLockTable` liveness at specific granule indices right after a
/// cooperative mid-sweep cancel (`cancel_verify` / `cancel_scrub` /
/// `cancel_rebuild`): writes to a healthy covering vdev (or issues a locked
/// degraded read on `exclude_vdev` when no other disk covers that granule, e.g.
/// `N = 1` or a ragged deep disk). Any leaked stripe lock stalls `h.drive`.
fn probe_granule_locks(
    h: &mut Harness,
    granules: &[u64],
    exclude_vdev: Option<usize>,
    rng: &mut ChaCha8Rng,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let total_granules = h.rig.core.parity_cover().div_ceil(h.geo.granule);
    let mut seen: Vec<u64> = Vec::with_capacity(granules.len());
    for &g_idx in granules {
        if g_idx >= total_granules || seen.contains(&g_idx) {
            continue;
        }
        seen.push(g_idx);
        let off = g_idx * h.geo.granule;
        let healthy_v = (0..h.geo.data_lens.len()).find(|&v| {
            exclude_vdev != Some(v)
                && h.geo.data_lens[v] > off
                && h.rig.core.data_health(v) == Some(DiskHealth::Healthy)
        });
        if let Some(v) = healthy_v {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let len = align.min(h.geo.data_lens[v] - off) as usize;
            let pay: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            let core = h.rig.core.clone();
            let p = pay.clone();
            h.drive(
                async move {
                    let mut buf = AlignedBuf::new(p.len());
                    buf.as_mut_slice().copy_from_slice(&p);
                    core.write(v, off, &buf).await.map_err(|e| e.to_string())
                },
                what,
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
            h.shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
        } else if let Some(v) = exclude_vdev
            && h.geo.data_lens[v] > off
        {
            // Degraded read acquires `self.locks.lock(g_idx..g_idx + 1)` too.
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let len = align.min(h.geo.data_lens[v] - off) as usize;
            let expected = h.shadow[v][off as usize..off as usize + len].to_vec();
            let core = h.rig.core.clone();
            let got = h
                .drive(
                    async move {
                        let mut buf = AlignedBuf::new(len);
                        core.read(v, off, &mut buf)
                            .await
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>(buf.as_slice().to_vec())
                    },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            ensure!(
                h,
                got == expected,
                "{what}: degraded lock-probe read of vdev {v} granule {g_idx} mismatched shadow"
            );
        }
    }
    Ok(())
}

/// Plain writes + flushes, then settle (commits everything). A seeded ~25%
/// of these phases additionally run a full scrub CONCURRENTLY with the
/// writer lanes (the scrub-vs-live-RMW stripe-lock interaction). On the
/// remaining phases, a dedicated substream (`wl-verify-cancel-{epoch}`)
/// additionally exercises concurrent read-only `verify_step` (asserting
/// `mismatched_granules == 0`) and mid-sweep cooperative `cancel_verify` /
/// `cancel_scrub` alongside active disjoint-lane writers with lock-leak
/// probes at the exact cancelled granules.
///
/// Why the existing oracles stay valid with the scrub/verify in the mix: every
/// phase exits through a settle (or scrub-done flush) + `audit_durable`, so
/// a workload phase always *starts* with the live view a consistent codeword
/// everywhere, and each `ArrayCore::write` preserves live consistency under
/// its stripe lock. `scrub_step` and `verify_step` inspect each granule under
/// that same lock, so they can only ever observe a consistent live codeword —
/// `scrub_step` repairs nothing and `verify_step` reports zero mismatches,
/// leaving the shadow, the durable data images, and `audit_durable`'s
/// expectations untouched. Cooperative `cancel_verify` / `cancel_scrub` resets
/// the cursor cleanly so no stale cursor leaks into later phases.
///
/// Determinism note: the sub-branch draws come from dedicated substreams
/// (`wl-scrub-{epoch}` and `wl-verify-cancel-{epoch}`), NOT `phase_rng`, so
/// every existing consumer's draw sequence is unperturbed.
fn workload_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.workloads += 1;
    h.epoch += 1;
    let lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    let concurrent_scrub = {
        let mut rng = substream(h.seed, &format!("wl-scrub-{}", h.epoch));
        rng.random_bool(0.25)
    };
    let core = h.rig.core.clone();
    let payloads: Vec<(usize, u64, Vec<u8>)> = lanes
        .iter()
        .map(|l| (l.vdev, l.off, l.payload.clone()))
        .collect();

    if concurrent_scrub {
        // Writers and a scrub-to-completion task run concurrently; the
        // settle happens only after BOTH finish (settle requires quiescence).
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let wres = wres.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                for (vdev, off, pay) in &payloads {
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(*vdev, *off, &buf).await {
                        out = Err(format!("write: {e}"));
                        break;
                    }
                }
                *wres.borrow_mut() = Some(out);
            });
        }
        let sres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let sres = sres.clone();
            h.exe.spawn(async move {
                let out = loop {
                    match core.scrub_step(4).await {
                        Ok(r) if r.progress.done => break Ok(r.repaired_parity),
                        Ok(_) => {}
                        Err(e) => break Err(format!("concurrent scrub: {e}")),
                    }
                };
                *sres.borrow_mut() = Some(out);
            });
        }
        let (w2, s2) = (wres.clone(), sres.clone());
        let out = h.exe.run_until(
            move || w2.borrow().is_some() && s2.borrow().is_some(),
            10_000_000,
        );
        if !matches!(out, RunOutcome::PredicateMet) {
            return Err(Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("workload+scrub phase: executor stalled/budget ({out:?})"),
            });
        }
        let werr = wres.borrow_mut().take().unwrap();
        let repaired = sres.borrow_mut().take().unwrap();
        werr.map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        let repaired = repaired.map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        ensure!(
            h,
            repaired == 0,
            "concurrent scrub repaired {repaired} granules in a consistent \
             array (live write hole under the stripe lock)"
        );
        h.summary.workload_scrubs += 1;
        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| format!("settle: {e}")) },
            "workload+scrub settle",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        for l in &lanes {
            h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                .copy_from_slice(&l.payload);
        }
        return h.audit_durable("workload settle audit");
    }

    let mut vrng = substream(h.seed, &format!("wl-verify-cancel-{}", h.epoch));
    let trigger_prob = if cfg.adversarial { 0.85 } else { 0.35 };
    if vrng.random_bool(trigger_prob) {
        let total_granules = h.rig.core.parity_cover().div_ceil(h.geo.granule);
        let mode = if total_granules >= 2 {
            vrng.random_range(0..3u32)
        } else {
            0
        };
        let payloads = Rc::new(payloads);
        let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
            let core = core.clone();
            let payloads = payloads.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < payloads.len() {
                    let (vdev, off, ref pay) = payloads[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(vdev, off, &buf).await {
                        out = Err(format!("concurrent writer {t}: {e}"));
                        break;
                    }
                    k += 2;
                }
                *slot.borrow_mut() = Some(out);
            });
        }

        match mode {
            0 => {
                // Concurrent clean `verify_step` racing active disjoint-lane writers.
                let batch = vrng.random_range(1..=4u64);
                let vres: TaskSlot<(u64, u64, u64)> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let vres = vres.clone();
                    h.exe.spawn(async move {
                        let out = loop {
                            match core.verify_step(batch).await {
                                Ok(r) if r.progress.done => {
                                    if r.aborted {
                                        break Err("completed verify reported aborted=true".into());
                                    }
                                    break Ok((
                                        r.clean_granules,
                                        r.mismatched_granules,
                                        r.progress.total,
                                    ));
                                }
                                Ok(_) => yield_now().await,
                                Err(e) => break Err(format!("concurrent verify: {e}")),
                            }
                        };
                        *vres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, v2) = (wres0.clone(), wres1.clone(), vres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && v2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "workload+verify phase: executor stalled/budget ({out:?})"
                );
                wres0
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                wres1
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                let (clean, mismatched, total) =
                    vres.borrow_mut()
                        .take()
                        .unwrap()
                        .map_err(|context| Failure {
                            suite: "array",
                            profile: None,
                            seed: h.seed,
                            context,
                        })?;
                ensure!(
                    h,
                    mismatched == 0 && clean == total,
                    "concurrent clean verify saw mismatched={mismatched}, clean={clean}, total={total}"
                );
                ensure!(
                    h,
                    h.rig.core.verify_report().is_none(),
                    "completed verify left verify_report() populated"
                );
                h.summary.verify_runs += 1;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
            }
            1 => {
                // Cooperative mid-sweep `cancel_verify` between step batches alongside writers.
                let b1 = vrng.random_range(1..=(total_granules / 2).max(1));
                let second_step = vrng.random_bool(0.5);
                let pre_cancel_yield = vrng.random_bool(0.5);
                let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let cres = cres.clone();
                    h.exe.spawn(async move {
                        let out = async {
                            let r1 = core
                                .verify_step(b1)
                                .await
                                .map_err(|e| format!("cancel_verify step1: {e}"))?;
                            if r1.progress.done || r1.aborted || r1.mismatched_granules != 0 {
                                return Err(format!("unexpected verify step1 report: {r1:?}"));
                            }
                            let mut expected_cursor = r1.progress.cursor;
                            if second_step && expected_cursor + 1 < total_granules {
                                yield_now().await;
                                let r2 = core
                                    .verify_step(1)
                                    .await
                                    .map_err(|e| format!("cancel_verify step2: {e}"))?;
                                if r2.progress.done || r2.aborted || r2.mismatched_granules != 0 {
                                    return Err(format!("unexpected verify step2 report: {r2:?}"));
                                }
                                expected_cursor = r2.progress.cursor;
                            }
                            if pre_cancel_yield {
                                yield_now().await;
                            }
                            let cancelled = core
                                .cancel_verify()
                                .ok_or_else(|| "cancel_verify returned None".to_string())?;
                            if !cancelled.aborted
                                || cancelled.progress.done
                                || cancelled.progress.cursor != expected_cursor
                                || cancelled.mismatched_granules != 0
                            {
                                return Err(format!("bad cancel_verify report: {cancelled:?}"));
                            }
                            if core.verify_report().is_some() || core.cancel_verify().is_some() {
                                return Err("verify state lingered after cancel_verify".into());
                            }
                            Ok::<u64, String>(cancelled.progress.cursor)
                        }
                        .await;
                        *cres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, c2) = (wres0.clone(), wres1.clone(), cres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && c2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "workload+cancel_verify phase: executor stalled/budget ({out:?})"
                );
                wres0
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                wres1
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                let cursor = cres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
                probe_granule_locks(
                    h,
                    &[cursor.saturating_sub(1), cursor],
                    None,
                    &mut vrng,
                    "post-cancel_verify lock probe",
                )?;
                h.summary.cancelled_jobs += 1;
                h.summary.cancel_verify_runs += 1;
            }
            _ => {
                // Cooperative mid-sweep `cancel_scrub` between step batches alongside writers.
                let b1 = vrng.random_range(1..=(total_granules / 2).max(1));
                let second_step = vrng.random_bool(0.5);
                let pre_cancel_yield = vrng.random_bool(0.5);
                let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
                {
                    let core = core.clone();
                    let cres = cres.clone();
                    h.exe.spawn(async move {
                        let out = async {
                            let r1 = core
                                .scrub_step(b1)
                                .await
                                .map_err(|e| format!("cancel_scrub step1: {e}"))?;
                            if r1.progress.done || r1.aborted || r1.repaired_parity != 0 {
                                return Err(format!("unexpected scrub step1 report: {r1:?}"));
                            }
                            let mut expected_cursor = r1.progress.cursor;
                            if second_step && expected_cursor + 1 < total_granules {
                                yield_now().await;
                                let r2 = core
                                    .scrub_step(1)
                                    .await
                                    .map_err(|e| format!("cancel_scrub step2: {e}"))?;
                                if r2.progress.done || r2.aborted || r2.repaired_parity != 0 {
                                    return Err(format!("unexpected scrub step2 report: {r2:?}"));
                                }
                                expected_cursor = r2.progress.cursor;
                            }
                            if pre_cancel_yield {
                                yield_now().await;
                            }
                            let cancelled = core
                                .cancel_scrub()
                                .ok_or_else(|| "cancel_scrub returned None".to_string())?;
                            if !cancelled.aborted
                                || cancelled.progress.done
                                || cancelled.progress.cursor != expected_cursor
                                || cancelled.repaired_parity != 0
                            {
                                return Err(format!("bad cancel_scrub report: {cancelled:?}"));
                            }
                            if core.scrub_report().is_some() || core.cancel_scrub().is_some() {
                                return Err("scrub state lingered after cancel_scrub".into());
                            }
                            // F10: scrub vs verify mutual-exclusion / independent restart race.
                            let v_part = core
                                .verify_step(1)
                                .await
                                .map_err(|e| format!("post-cancel_scrub verify_step: {e}"))?;
                            if let Some(vc) = core.cancel_verify()
                                && !vc.aborted
                            {
                                return Err(format!("bad post-cancel_scrub verify cancel: {vc:?}"));
                            }
                            if v_part.aborted {
                                return Err(format!("unexpected aborted verify_step: {v_part:?}"));
                            }
                            Ok::<u64, String>(cancelled.progress.cursor)
                        }
                        .await;
                        *cres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, c2) = (wres0.clone(), wres1.clone(), cres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && c2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "workload+cancel_scrub phase: executor stalled/budget ({out:?})"
                );
                wres0
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                wres1
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                let cursor = cres
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                for l in &lanes {
                    h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                        .copy_from_slice(&l.payload);
                }
                probe_granule_locks(
                    h,
                    &[cursor.saturating_sub(1), cursor],
                    None,
                    &mut vrng,
                    "post-cancel_scrub lock probe",
                )?;
                h.summary.cancelled_jobs += 1;
                h.summary.cancel_scrub_runs += 1;
                h.summary.scrub_cancel_races += 1;
            }
        }

        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| format!("settle: {e}")) },
            "workload+verify/cancel settle",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        return h.audit_durable("workload settle audit");
    }

    let res = h.drive(
        async move {
            for (vdev, off, pay) in &payloads {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(pay);
                core.write(*vdev, *off, &buf)
                    .await
                    .map_err(|e| format!("write: {e}"))?;
            }
            core.settle().await.map_err(|e| format!("settle: {e}"))
        },
        "workload phase",
    )?;
    res.map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;
    for l in &lanes {
        h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
            .copy_from_slice(&l.payload);
    }
    h.audit_durable("workload settle audit")
}

/// A fault armed on one member's underlying `SimDev` for the duration of a
/// faulted crash workload.
struct FaultSpec {
    /// Which underlying SimDev to arm: a data disk or a parity disk.
    disk: DiskRef,
    /// Op class the fault targets.
    op: OpKind,
    action: FaultAction,
    /// When set, the committed-set (exact read-back) half of the crash oracle
    /// is dropped — only per-sector `{baseline, payload}` legality is asserted.
    /// Required for `DropWrite`: a lying write cache legally reverts an
    /// acked-and-"flushed" sector to its baseline, so the flush watermark no
    /// longer implies durability and the committed oracle would false-positive.
    demote_committed: bool,
}

impl FaultSpec {
    fn simdev<'a>(&self, rig: &'a SimRig) -> &'a SimDev {
        match self.disk {
            DiskRef::Data(i) => &rig.data[i as usize],
            DiskRef::Parity(j) => &rig.parity[j as usize],
        }
    }
}

/// Liveness tallies for a concurrent `clear_idle` background task.
#[derive(Clone, Default)]
struct ClearIdleCounters {
    runs: Rc<Cell<u64>>,
    cleared: Rc<Cell<u64>>,
    zero_dwell: Rc<Cell<u64>>,
    /// First error observed by `clear_idle` (`(is_expected_io_err, message)`).
    first_err: Rc<RefCell<Option<(bool, String)>>>,
}

impl ClearIdleCounters {
    fn fold_into(&self, sum: &mut FuzzSummary) {
        sum.clear_idle_runs += self.runs.get();
        sum.clear_idle_cleared += self.cleared.get();
        sum.clear_idle_zero_dwell += self.zero_dwell.get();
    }

    /// Fold counters and fail the phase on ANY `clear_idle` error (`F12`).
    fn fold_into_checked(&self, h: &mut Harness, what: &str) -> Result<(), Failure> {
        self.fold_into(&mut h.summary);
        if let Some((_, msg)) = self.first_err.borrow_mut().take() {
            return Err(Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("{what}: clear_idle failed: {msg}"),
            });
        }
        Ok(())
    }

    /// Fold counters, tolerating only expected transient/faulted IO errors
    /// when a device fault is actively armed; any other error fails (`F12`).
    fn fold_into_allowing_io_err(&self, h: &mut Harness, what: &str) -> Result<(), Failure> {
        self.fold_into(&mut h.summary);
        if let Some((is_io, msg)) = self.first_err.borrow_mut().take()
            && !is_io
        {
            return Err(Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("{what}: clear_idle unexpected error: {msg}"),
            });
        }
        Ok(())
    }
}

/// Spawn a cooperative `clear_idle` task that yields between rounds and
/// advances logical ticks past `dwell` (exercising both `dwell == 0` and
/// `dwell > 0`) so dirty regions actually clear before power cuts.
/// Errors are recorded in `counters.first_err` rather than swallowed (`F12`).
fn spawn_clear_idle_task(
    exe: &mut SimExecutor,
    core: Rc<ArrayCore<SimDev>>,
    mut ci_rng: ChaCha8Rng,
    counters: ClearIdleCounters,
) {
    let use_zero = ci_rng.random_bool(0.35);
    let dwell: u64 = if use_zero { 0 } else { 100 };
    exe.spawn(async move {
        let mut tick = 0u64;
        for _ in 0..8 {
            let pause = ci_rng.random_range(2..=12u32);
            for _ in 0..pause {
                yield_now().await;
            }
            tick += if dwell == 0 { 10 } else { dwell };
            match core.clear_idle(tick, dwell).await {
                Ok(n) => {
                    counters.runs.set(counters.runs.get() + 1);
                    counters.cleared.set(counters.cleared.get() + n);
                    if dwell == 0 {
                        counters.zero_dwell.set(counters.zero_dwell.get() + 1);
                    }
                }
                Err(e) => {
                    let is_io = matches!(
                        e,
                        ArrayError::Dev(_) | ArrayError::Intent(IntentError::Dev(_))
                    );
                    let mut slot = counters.first_err.borrow_mut();
                    if slot.is_none() {
                        *slot = Some((is_io, e.to_string()));
                    }
                    break;
                }
            }
        }
    });
}

/// Concurrent writes cut short by a power cut at a random step, then
/// recovery + the block-contract oracle.
fn crash_phase(h: &mut Harness, cfg: &FuzzConfig, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.crashes += 1;
    crash_workload(h, cfg, rng, None)
}

/// The shared crash body: optionally arm a device fault, run two concurrent
/// writer tasks (flush every third write), power-cut every device at a random
/// step, reopen, recover, and judge with the block-contract oracle. Both
/// `crash_phase` (no fault) and `fault_phase` (a fault) route through here so
/// there is a single crash oracle.
///
/// Why a fault is always *resolved by a crash + recovery* rather than a clean
/// settle: after a mid-stripe write error the covered region is still durably
/// marked dirty (the mark precedes every data/parity write), so recovery
/// recomputes it — exactly the machinery a normal power cut relies on. A clean
/// settle, by contrast, would flush the partial write durable and clear the
/// intent bit assuming RMW kept parity consistent, which a failed parity write
/// violates; steering every fault through recovery keeps the phase inside the
/// well-defined `{dirty region ⇒ recomputed}` regime.
///
/// Oracle soundness per fault, given the fault is cleared before recovery so
/// the recovery/read paths are clean:
/// - **Transient `ErrIo`** (disk not failed): an errored op is never `Acked`,
///   so it is excluded from the committed set and only the per-sector
///   `{baseline, payload}` rule applies to it. The one partial that survives a
///   single op is "data acked, parity not" — a parity-data write that fails
///   after the data write on an already-dirty region (the intent mark was
///   skipped because the region was marked by an earlier write this epoch).
///   That region is dirty, so recovery recomputes parity from the data,
///   closing the codeword; the data sector reads back payload-or-baseline.
/// - **Fatal `ErrIo`** (member self-fails via `ManagedDisk`): guarded so at
///   least one writable parity always survives (a parity victim is only chosen
///   when `n_parity >= 2`), so every written region is still marked dirty and
///   recovery — which recomputes *all* parity disks for each dirty region —
///   self-heals the failed member's stale parity on reopen. Reopen rebuilds a
///   fresh `ArrayCore`, so the in-memory Failed state is reset and the array
///   composes into later phases healthy, exactly like `crash_phase`.
/// - **`DropWrite`**: `demote_committed` drops the exact-read-back assertion;
///   the write-hole audit stays full strength. A dropped data sector reverts
///   to baseline on the cut, its region is dirty, recovery recomputes parity
///   from the baseline data — consistent codeword, per-sector-legal read-back.
/// - **`DelaySteps`**: never errors; pure schedule/reorder pressure, so the
///   full committed oracle stays valid.
fn crash_workload(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
    fault: Option<FaultSpec>,
) -> Result<(), Failure> {
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Arm the fault before any writer runs (sticky: it persists across the
    // whole workload; cleared below before reopen). Snapshot the victim disk's
    // fault-fire tallies first so we can measure how many times THIS phase's
    // fault actually fired (the counters are monotonic across phases).
    let fires_before = fault.as_ref().map(|f| f.simdev(&h.rig).fault_fires());
    if let Some(f) = &fault {
        f.simdev(&h.rig).set_fault_all(f.op, f.action);
    }

    // Two writer tasks split the lanes; flush every third write.
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }

    // Interleave concurrent `clear_idle` (both `dwell == 0` and `dwell > 0`)
    // from a dedicated substream (`clear-idle-{epoch}`), leaving existing
    // substreams unperturbed. Skipped ONLY when:
    // - `DropWrite` is armed (a lying write cache breaks the flush durability
    //   contract that `clear_idle` depends on); or
    // - `Fatal ErrIo` is armed on a parity disk (`fault_phase` resurrects that
    //   self-failed parity member on reopen relying on a surviving parity's
    //   dirty bits staying set; proper failed-parity `clear_idle` with re-fail
    //   + replace is exercised by `degraded_crash_phase` and `chaos_phase`).
    let clear_idle_allowed = !matches!(
        &fault,
        Some(FaultSpec {
            action: FaultAction::DropWrite,
            ..
        }) | Some(FaultSpec {
            disk: DiskRef::Parity(_),
            action: FaultAction::ErrIo { transient: false },
            ..
        })
    );
    let ci_counters = ClearIdleCounters::default();
    if clear_idle_allowed {
        let mut ci_rng = substream(h.seed, &format!("clear-idle-{}", h.epoch));
        let prob = if cfg.chaos { 0.85 } else { 0.55 };
        if ci_rng.random_bool(prob) {
            spawn_clear_idle_task(&mut h.exe, h.rig.core.clone(), ci_rng, ci_counters.clone());
        }
    }

    let max_cut = if cfg.adversarial { 4000 } else { 1500 };
    let cut = rng.random_range(1..max_cut);
    // `BudgetExceeded` means the executor still had runnable writer work when
    // the budget ran out — i.e. the cut lands mid-flight. `Stalled` means the
    // workload had already quiesced before the cut (every future self-wakes, so
    // a stall can only mean all writers finished).
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    if fault.is_some() {
        ci_counters.fold_into_allowing_io_err(h, "fault_phase")?;
    } else {
        ci_counters.fold_into_checked(h, "crash_phase")?;
    }
    let events: Vec<Ev> = events.borrow().clone();

    // Fold in how many times this phase's fault actually fired.
    if let (Some(f), Some(before)) = (&fault, fires_before) {
        let after = f.simdev(&h.rig).fault_fires();
        match f.action {
            FaultAction::ErrIo { transient: true } => {
                h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
            }
            FaultAction::ErrIo { transient: false } => {
                h.summary.fatal_eio_fires += after.fatal_eio - before.fatal_eio;
            }
            FaultAction::DropWrite => {
                h.summary.drop_write_fires += after.drop_write - before.drop_write;
            }
            FaultAction::DelaySteps(_) => {
                h.summary.delay_fires += after.delay - before.delay;
            }
            FaultAction::PhantomWrite => {
                h.summary.phantom_write_fires += after.phantom_write - before.phantom_write;
            }
            FaultAction::MisdirectedWrite { .. } => {
                h.summary.misdirected_write_fires +=
                    after.misdirected_write - before.misdirected_write;
            }
            FaultAction::SilentCorruptRead => {}
        }
    }

    // Clear the fault before reopen: the fault plan lives in the SimDev State
    // (it survives the power cut), so a sticky fault left armed would poison
    // recovery IO and the post-recovery oracle reads.
    let demote_committed = fault.as_ref().is_some_and(|f| f.demote_committed);
    if let Some(f) = &fault {
        f.simdev(&h.rig).clear_faults();
    }

    // The intent log lives ON each parity disk, so this tears parity data
    // and its own log together — the real production failure mode.
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reassemble + recover.
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "crash reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    // Oracle: committed lanes exact (unless demoted); all lanes legal
    // per-sector; adopt.
    if demote_committed {
        h.summary.demote_committed += 1;
    }
    let committed_set = if demote_committed {
        Vec::new()
    } else {
        committed(&events, &lanes)
    };
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("post-recovery read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "post-recovery reads",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "committed lane {k} lost (vdev {}, off {})",
                l.vdev,
                l.off
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "lane {k} sector {s} holds a third value"
                );
            }
        }
        // Adopt the materialized outcome.
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    // Recovery must have closed every write hole.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-crash settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("post-recovery audit")
}

/// Fault-injection phase: deterministically pick a member and a fault from a
/// weighted set, arm it on that member's underlying `SimDev`, then run the
/// shared crash workload so the existing block-contract oracle judges the
/// result. All choices draw ONLY from the seeded `phases` substream (the same
/// stream `crash_phase`/`fail_rebuild_phase` draw their cut/victim from) — no
/// wall clock, no OS entropy.
///
/// Weighted fault set:
/// | fault | weight | why |
/// |---|---|---|
/// | transient `ErrIo` (read or write) | 3 | request-level EIO that never fails the disk; errored ops are excluded from the committed set |
/// | fatal `ErrIo` (read or write) | 2 | drives `ManagedDisk` self-failing + degraded operation + recovery self-heal |
/// | `DropWrite` (data disk, write) | 2 | the lying write cache: write→flush→crash→recover, resolved by per-sector legality |
/// | `DelaySteps` (read/write/flush) | 3 | pure latency / reordering schedule pressure |
///
/// The full per-fault oracle reasoning lives on [`crash_workload`]. Two victim
/// guards live here:
/// - **fatal `ErrIo`** never targets the *sole* parity: failing it would leave
///   later writes unmarked (zero writable parity), which the reopen path cannot
///   recover. A parity victim is chosen only when `n_parity >= 2`; otherwise it
///   is redirected to a data disk.
/// - **`DropWrite`** only targets a data disk: a parity disk also hosts that
///   disk's intent log, and a lying cache there would drop the *dirty-bit*
///   write itself — defeating recovery's work list. That is a lie on the
///   journal's own medium, which no journaling scheme can defend, so blaming
///   the core would be a false positive.
fn fault_phase(h: &mut Harness, cfg: &FuzzConfig, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.faults += 1;
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();

    // Weighted fault-kind pick (total weight 12).
    let kind = rng.random_range(0..12u32);
    // Victim member index over [data.. , ..parity].
    let mut vi = rng.random_range(0..n_data + n_par);
    let rw = |rng: &mut ChaCha8Rng| {
        if rng.random_bool(0.5) {
            OpKind::Read
        } else {
            OpKind::Write
        }
    };

    let (op, action, demote_committed) = match kind {
        0..=2 => (rw(rng), FaultAction::ErrIo { transient: true }, false),
        3..=4 => {
            // Fatal: guard against failing the only parity.
            if vi >= n_data && n_par < 2 {
                vi = rng.random_range(0..n_data);
            }
            (rw(rng), FaultAction::ErrIo { transient: false }, false)
        }
        5..=6 => {
            // Lying write cache: data disk only (see the doc comment).
            vi = rng.random_range(0..n_data);
            (OpKind::Write, FaultAction::DropWrite, true)
        }
        7..=8 => {
            // F10: OpKind::Flush ErrIo (transient or fatal; guard single parity on fatal).
            let transient = rng.random_bool(0.6);
            if !transient && vi >= n_data && n_par < 2 {
                vi = rng.random_range(0..n_data);
            }
            h.summary.flush_eio_faults += 1;
            (OpKind::Flush, FaultAction::ErrIo { transient }, false)
        }
        _ => {
            let op = match rng.random_range(0..3u32) {
                0 => OpKind::Read,
                1 => OpKind::Write,
                _ => OpKind::Flush,
            };
            (
                op,
                FaultAction::DelaySteps(rng.random_range(1..=4u32)),
                false,
            )
        }
    };

    let disk = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };
    let spec = FaultSpec {
        disk,
        op,
        action,
        demote_committed,
    };
    crash_workload(h, cfg, rng, Some(spec))
}

/// Silent PARITY corruption then a scrub that must restore consistency.
///
/// Data-disk corruption is no longer a recoverable event: with no content
/// hashes scrub cannot attribute a mismatch, trusts data, and rewrites
/// parity to match whatever the data disks hold (see the trust model in
/// `ArrayCore`). Only parity corruption is a repairable fault, so that is
/// the only arm this phase exercises.
fn corrupt_phase(h: &mut Harness, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.corruptions += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-corrupt settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;

    // Pick a range of PARITY DATA on one parity disk: offsets stay within
    // [0, pcover), which the parity-data window maps at base 0 — never the
    // tail metadata window (intent-log damage is a different fault, and
    // corrupting it here would invalidate the scrub assertions below).
    // After the settle above the codeword is consistent at every granule
    // position, so flipping bits is guaranteed to differ from the
    // recomputed parity.
    let j = rng.random_range(0..h.rig.parity.len());
    let dev = &h.rig.parity[j];
    let pc = h.rig.core.parity_cover();
    let granule = rng.random_range(0..pc.div_ceil(h.geo.granule));
    let gstart = granule * h.geo.granule;
    let span = (pc - gstart).min(h.geo.granule);
    let mut crng = substream(h.seed, &format!("corrupt-{}", h.summary.corruptions));
    // F10: Exercise 1-byte silent parity corruptions alongside multi-byte flips.
    let len = if crng.random_bool(0.35) {
        h.summary.one_byte_corruptions += 1;
        1u64
    } else {
        rng.random_range(64.min(span)..=span.min(2048))
    };
    let off = gstart + rng.random_range(0..=(span - len));
    dev.corrupt_durable(off, len, &mut crng);
    // F10: When P >= 2, periodically corrupt 2..=P parity disks simultaneously.
    if h.rig.parity.len() >= 2 && crng.random_bool(0.4) {
        let extra = crng.random_range(1..h.rig.parity.len());
        for step in 1..=extra {
            let j2 = (j + step) % h.rig.parity.len();
            h.rig.parity[j2].corrupt_durable(off, len, &mut crng);
        }
        h.summary.multi_parity_corruptions += 1;
    }

    // Read-only `verify_step` check right after silent parity corruption (from
    // dedicated substream `corrupt-verify-{n}`): must detect the corrupted
    // granule (`mismatched_granules == 1`) while performing ZERO writes or
    // flushes to any data or parity disk.
    {
        let mut vrng = substream(h.seed, &format!("corrupt-verify-{}", h.summary.corruptions));
        let total_granules = pc.div_ceil(h.geo.granule);
        let stats_before = h.rig.core.stats();
        let data_snap_before: Vec<Vec<u8>> =
            h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let parity_snap_before: Vec<Vec<u8>> =
            h.rig.parity.iter().map(|p| p.durable_snapshot()).collect();
        for (i, d) in h.rig.data.iter().enumerate() {
            ensure!(
                h,
                d.volatile_sector_count() == 0,
                "pre-verify data[{i}] had non-empty volatile cache after settle"
            );
        }
        for (p_idx, p) in h.rig.parity.iter().enumerate() {
            ensure!(
                h,
                p.volatile_sector_count() == 0,
                "pre-verify parity[{p_idx}] had non-empty volatile cache after settle"
            );
        }

        // Occasionally cancel a corrupted verify mid-sweep and restart cleanly.
        if total_granules >= 2 && vrng.random_bool(0.35) {
            let b1 = vrng.random_range(1..total_granules);
            let core = h.rig.core.clone();
            let part = h
                .drive(
                    async move { core.verify_step(b1).await.map_err(|e| e.to_string()) },
                    "corrupt verify partial before cancel",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context,
                })?;
            ensure!(
                h,
                !part.progress.done && !part.aborted && part.progress.cursor == b1,
                "unexpected partial verify report before cancel: {part:?}"
            );
            let cancelled = h.rig.core.cancel_verify();
            ensure!(
                h,
                cancelled
                    .as_ref()
                    .is_some_and(|r| r.aborted && !r.progress.done && r.progress.cursor == b1),
                "cancel_verify on corrupted array returned unexpected report: {cancelled:?}"
            );
            ensure!(
                h,
                h.rig.core.verify_report().is_none() && h.rig.core.cancel_verify().is_none(),
                "verify state lingered after cancel_verify"
            );
            h.summary.cancelled_jobs += 1;
            h.summary.cancel_verify_runs += 1;
        }

        let batch = vrng.random_range(1..=4u64);
        let core = h.rig.core.clone();
        let vrep = h
            .drive(
                async move {
                    loop {
                        let r = core.verify_step(batch).await.map_err(|e| e.to_string())?;
                        if r.progress.done {
                            return Ok::<_, String>(r);
                        }
                    }
                },
                "corrupt read-only verify",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
        ensure!(
            h,
            vrep.progress.done
                && !vrep.aborted
                && vrep.mismatched_granules == 1
                && vrep.mismatches.items == vec![granule]
                && vrep.clean_granules + vrep.mismatched_granules == vrep.progress.total,
            "corrupt verify report mismatch (expected granule {granule}): {vrep:?}"
        );
        ensure!(
            h,
            h.rig.core.verify_report().is_none(),
            "completed corrupt verify left verify_report() populated"
        );

        let stats_after = h.rig.core.stats();
        ensure!(
            h,
            stats_after.dev_writes == stats_before.dev_writes
                && stats_after.dev_write_bytes == stats_before.dev_write_bytes
                && stats_after.dev_flushes == stats_before.dev_flushes
                && stats_after.intent_writes == stats_before.intent_writes
                && stats_after.intent_flushes == stats_before.intent_flushes,
            "verify_step performed disk/intent write or flush IO! before={stats_before:?} after={stats_after:?}"
        );
        for (i, (d, before)) in h.rig.data.iter().zip(&data_snap_before).enumerate() {
            ensure!(
                h,
                d.volatile_sector_count() == 0 && d.durable_snapshot() == *before,
                "verify_step mutated data[{i}]"
            );
        }
        for (p_idx, (p, before)) in h.rig.parity.iter().zip(&parity_snap_before).enumerate() {
            ensure!(
                h,
                p.volatile_sector_count() == 0 && p.durable_snapshot() == *before,
                "verify_step mutated parity[{p_idx}]"
            );
        }
        h.summary.verify_runs += 1;
        h.summary.verify_corrupt_runs += 1;

        // Half the time when multiple granules exist, ALSO race `verify_step`
        // against active disjoint-lane writers on non-corrupted granules,
        // confirming `mismatched_granules == 1` and that the corrupted parity
        // granule stays byte-identical (zero repair writes by `verify_step`).
        if total_granules >= 2 && vrng.random_bool(0.5) {
            let mut candidates: Vec<(usize, u64, usize)> = Vec::new();
            let data_lens = h.geo.data_lens.clone();
            for (v, vlen) in data_lens.into_iter().enumerate() {
                let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
                for g_idx in 0..vlen.div_ceil(h.geo.granule) {
                    if g_idx == granule {
                        continue;
                    }
                    let lo = g_idx * h.geo.granule;
                    let len = align.min(vlen - lo) as usize;
                    candidates.push((v, lo, len));
                }
            }
            candidates.shuffle(&mut vrng);
            let race_lanes: Vec<(usize, u64, Vec<u8>)> = candidates
                .into_iter()
                .take(4)
                .map(|(v, lo, len)| {
                    let pay: Vec<u8> = (0..len).map(|_| vrng.random()).collect();
                    (v, lo, pay)
                })
                .collect();
            if !race_lanes.is_empty() {
                let corrupt_slice_before =
                    parity_snap_before[j][gstart as usize..(gstart + span) as usize].to_vec();
                let race_lanes = Rc::new(race_lanes);
                let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
                let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
                for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
                    let core = h.rig.core.clone();
                    let rl = race_lanes.clone();
                    h.exe.spawn(async move {
                        let mut out = Ok(());
                        let mut k = t;
                        while k < rl.len() {
                            let (v, lo, ref pay) = rl[k];
                            let mut buf = AlignedBuf::new(pay.len());
                            buf.as_mut_slice().copy_from_slice(pay);
                            if let Err(e) = core.write(v, lo, &buf).await {
                                out = Err(format!("corrupt-verify race writer {t}: {e}"));
                                break;
                            }
                            k += 2;
                        }
                        *slot.borrow_mut() = Some(out);
                    });
                }
                let race_batch = vrng.random_range(1..=3u64);
                let vres: TaskSlot<(u64, Vec<u64>)> = Rc::new(RefCell::new(None));
                {
                    let core = h.rig.core.clone();
                    let vres = vres.clone();
                    h.exe.spawn(async move {
                        let out = loop {
                            match core.verify_step(race_batch).await {
                                Ok(r) if r.progress.done => {
                                    break Ok((r.mismatched_granules, r.mismatches.items));
                                }
                                Ok(_) => yield_now().await,
                                Err(e) => break Err(format!("corrupt race verify: {e}")),
                            }
                        };
                        *vres.borrow_mut() = Some(out);
                    });
                }
                let (w0, w1, v2) = (wres0.clone(), wres1.clone(), vres.clone());
                let out = h.exe.run_until(
                    move || w0.borrow().is_some() && w1.borrow().is_some() && v2.borrow().is_some(),
                    10_000_000,
                );
                ensure!(
                    h,
                    matches!(out, RunOutcome::PredicateMet),
                    "corrupt+verify+writers race stalled/budget ({out:?})"
                );
                wres0
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                wres1
                    .borrow_mut()
                    .take()
                    .unwrap()
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                let (mismatched, items) =
                    vres.borrow_mut()
                        .take()
                        .unwrap()
                        .map_err(|context| Failure {
                            suite: "array",
                            profile: None,
                            seed: h.seed,
                            context,
                        })?;
                ensure!(
                    h,
                    mismatched == 1 && items == vec![granule],
                    "corrupt+writers racing verify missed granule {granule}: mismatched={mismatched} items={items:?}"
                );
                for (v, lo, pay) in race_lanes.iter() {
                    h.shadow[*v][*lo as usize..*lo as usize + pay.len()].copy_from_slice(pay);
                }
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.settle().await.map_err(|e| e.to_string()) },
                    "post-corrupt-verify-race settle",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context,
                })?;
                let corrupt_slice_after = h.rig.parity[j].durable_snapshot()
                    [gstart as usize..(gstart + span) as usize]
                    .to_vec();
                ensure!(
                    h,
                    corrupt_slice_after == corrupt_slice_before,
                    "racing verify_step modified corrupted parity[{j}] granule {granule}"
                );
                h.summary.verify_runs += 1;
                h.summary.verify_corrupt_runs += 1;
            }
        }
    }

    // Data disks must come through the scrub byte-identical.
    let data_before: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let core = h.rig.core.clone();
    let report = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(16).await.map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "scrub",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    // Deterministic (not a soft check): the array was settled-consistent
    // before the bit flips, so the corrupted granule mismatches and scrub
    // must have rewritten it.
    ensure!(
        h,
        report.repaired_parity >= 1,
        "parity corruption not repaired by scrub: {report:?}"
    );

    // Post-scrub the durable codeword must be green again, and the data
    // disks untouched (scrub only ever writes parity).
    h.audit_durable("post-scrub audit")?;
    let data_after: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    ensure!(
        h,
        data_before == data_after,
        "scrub modified a data disk (must only rewrite parity)"
    );
    Ok(())
}

/// Cooperative mid-sweep `cancel_rebuild` alongside active writers (or
/// degraded reads when `N == 1` and the sole data disk is rebuilding).
/// Verifies `cancel_rebuild` resets target health back to `Failed` without
/// double-counting `disks_failed`, frees `RangeLockTable` stripe locks at the
/// cancelled granules, and allows subsequent writers + `settle()` to complete.
fn cancel_rebuild_with_writers(
    h: &mut Harness,
    target: DiskRef,
    spare_len: u64,
    spare_au: u32,
    total_granules: u64,
    rb_rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let failed_before = h.rig.core.stats().disks_failed;
    let spare = SimDev::with_atomic_unit(
        spare_len,
        spare_au,
        substream(
            seed,
            &format!("fr-cancel-spare-{}", h.summary.fail_rebuilds),
        ),
    );
    match target {
        DiskRef::Data(_) => {
            h.rig
                .core
                .replace_disk(target, spare.clone(), None)
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context: format!("cancel-rebuild replace: {e}"),
                })?;
        }
        DiskRef::Parity(_) => {
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(
                    seed,
                    &format!("fr-cancel-spare-int-{}", h.summary.fail_rebuilds),
                ),
            );
            let log = h
                .drive(
                    async move { g.create_intent(&sp_int, pcover, true).await },
                    "cancel-rebuild spare intent",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            h.rig
                .core
                .replace_disk(target, spare.clone(), Some(log))
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context: format!("cancel-rebuild replace: {e}"),
                })?;
        }
    }

    let exclude_vdev = match target {
        DiskRef::Data(i) => Some(i as usize),
        DiskRef::Parity(_) => None,
    };
    let mut candidates: Vec<(usize, u64, usize)> = Vec::new();
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        if exclude_vdev == Some(v) {
            continue;
        }
        let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
        for g_idx in 0..vlen.div_ceil(h.geo.granule) {
            let lo = g_idx * h.geo.granule;
            let len = align.min(vlen - lo) as usize;
            candidates.push((v, lo, len));
        }
    }
    candidates.shuffle(rb_rng);
    let active_lanes: Vec<(usize, u64, Vec<u8>)> = candidates
        .into_iter()
        .take(6)
        .map(|(v, lo, len)| {
            let pay: Vec<u8> = (0..len).map(|_| rb_rng.random()).collect();
            (v, lo, pay)
        })
        .collect();

    let wres0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    let wres1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    let active_lanes = Rc::new(active_lanes);
    if !active_lanes.is_empty() {
        for (t, slot) in [(0usize, wres0.clone()), (1usize, wres1.clone())] {
            let core = h.rig.core.clone();
            let al = active_lanes.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < al.len() {
                    let (v, lo, ref pay) = al[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(v, lo, &buf).await {
                        out = Err(format!("cancel-rebuild writer {t}: {e}"));
                        break;
                    }
                    k += 2;
                }
                *slot.borrow_mut() = Some(out);
            });
        }
    } else if let DiskRef::Data(i) = target {
        // N = 1 rebuilding Data(0): race degraded reads instead of writes.
        let v = i as usize;
        let vlen = h.geo.data_lens[v];
        let granule = h.geo.granule;
        let sh = h.shadow[v].clone();
        let core = h.rig.core.clone();
        let slot = wres0.clone();
        h.exe.spawn(async move {
            let mut out = Ok(());
            for g_idx in 0..total_granules.min(4) {
                let off = g_idx * granule;
                let len = granule.min(vlen - off) as usize;
                let mut buf = AlignedBuf::new(len);
                match core.read(v, off, &mut buf).await {
                    Ok(()) if buf.as_slice() == &sh[off as usize..off as usize + len] => {}
                    Ok(()) => {
                        out = Err(format!("cancel-rebuild degraded read mismatch at {off}"));
                        break;
                    }
                    Err(e) => {
                        out = Err(format!("cancel-rebuild degraded read: {e}"));
                        break;
                    }
                }
            }
            *slot.borrow_mut() = Some(out);
        });
        *wres1.borrow_mut() = Some(Ok(()));
    } else {
        *wres0.borrow_mut() = Some(Ok(()));
        *wres1.borrow_mut() = Some(Ok(()));
    }

    let b1 = rb_rng.random_range(1..=(total_granules / 2).max(1));
    let second_step = rb_rng.random_bool(0.5);
    let pre_cancel_yield = rb_rng.random_bool(0.5);
    let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let cres = cres.clone();
        h.exe.spawn(async move {
            let out = async {
                let r1 = core
                    .rebuild_step(b1)
                    .await
                    .map_err(|e| format!("cancel_rebuild step1: {e}"))?;
                if r1.progress.done || r1.target != target || r1.progress.cursor != b1 {
                    return Err(format!("unexpected rebuild step1 report: {r1:?}"));
                }
                let mut expected_cursor = r1.progress.cursor;
                if second_step && expected_cursor + 1 < total_granules {
                    yield_now().await;
                    let r2 = core
                        .rebuild_step(1)
                        .await
                        .map_err(|e| format!("cancel_rebuild step2: {e}"))?;
                    if r2.progress.done || r2.target != target {
                        return Err(format!("unexpected rebuild step2 report: {r2:?}"));
                    }
                    expected_cursor = r2.progress.cursor;
                }
                if pre_cancel_yield {
                    yield_now().await;
                }
                let cancelled = core
                    .cancel_rebuild()
                    .ok_or_else(|| "cancel_rebuild returned None".to_string())?;
                if cancelled.target != target
                    || cancelled.progress.done
                    || cancelled.progress.cursor != expected_cursor
                {
                    return Err(format!("bad cancel_rebuild report: {cancelled:?}"));
                }
                if core.rebuild_report().is_some() || core.cancel_rebuild().is_some() {
                    return Err("rebuild state lingered after cancel_rebuild".into());
                }
                Ok::<u64, String>(cancelled.progress.cursor)
            }
            .await;
            *cres.borrow_mut() = Some(out);
        });
    }

    let (w0, w1, c2) = (wres0.clone(), wres1.clone(), cres.clone());
    let out = h.exe.run_until(
        move || w0.borrow().is_some() && w1.borrow().is_some() && c2.borrow().is_some(),
        10_000_000,
    );
    ensure!(
        h,
        matches!(out, RunOutcome::PredicateMet),
        "cancel_rebuild+writers stalled/budget ({out:?})"
    );
    wres0
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    wres1
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    let cursor = cres
        .borrow_mut()
        .take()
        .unwrap()
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    ensure!(
        h,
        h.rig.core.health().contains(&(target, DiskHealth::Failed)),
        "cancel_rebuild did not return {target:?} to Failed"
    );
    ensure!(
        h,
        h.rig.core.stats().disks_failed == failed_before,
        "cancel_rebuild inflated disks_failed (before={failed_before}, after={})",
        h.rig.core.stats().disks_failed
    );

    for (v, lo, pay) in active_lanes.iter() {
        h.shadow[*v][*lo as usize..*lo as usize + pay.len()].copy_from_slice(pay);
    }
    probe_granule_locks(
        h,
        &[cursor.saturating_sub(1), cursor],
        exclude_vdev,
        rb_rng,
        "post-cancel_rebuild lock probe",
    )?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-cancel_rebuild settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.verify_shadow("post-cancel_rebuild shadow")?;
    h.summary.cancelled_jobs += 1;
    h.summary.cancel_rebuild_runs += 1;
    Ok(())
}

/// Issue one aligned live write + flush on a surviving data disk (if any)
/// during a checkpointed rebuild leg so `recover()` on reopen exercises
/// non-trivial dirty recovery alongside `cursor_granule` resume.
fn live_flushed_write_surviving(
    h: &mut Harness,
    target: DiskRef,
    rng: &mut ChaCha8Rng,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let exclude = match target {
        DiskRef::Data(i) => Some(i as usize),
        DiskRef::Parity(_) => None,
    };
    let eligible: Vec<usize> = (0..h.geo.data_lens.len())
        .filter(|&v| exclude != Some(v))
        .collect();
    let Some(&v) = eligible.choose(rng) else {
        return Ok(());
    };
    let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
    let n_slots = h.geo.data_lens[v] / align;
    let off = rng.random_range(0..n_slots) * align;
    let pay: Vec<u8> = (0..align as usize).map(|_| rng.random()).collect();
    let core = h.rig.core.clone();
    let p = pay.clone();
    h.drive(
        async move {
            let mut buf = AlignedBuf::new(p.len());
            buf.as_mut_slice().copy_from_slice(&p);
            core.write(v, off, &buf).await.map_err(|e| e.to_string())?;
            core.flush(v).await.map_err(|e| e.to_string())
        },
        what,
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
    Ok(())
}

/// Reopen after a mid-rebuild power cut, run `recover()`, verify out-of-bounds
/// `start_granule` rejection (when `check_oob` is set), and resume rebuilding
/// `target` onto `spare` from `cursor` via `replace_disk_at_cursor`.
fn reopen_recover_resume_at_cursor(
    h: &mut Harness,
    target: DiskRef,
    spare: &SimDev,
    cursor: u64,
    total: u64,
    check_oob: bool,
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    match target {
        DiskRef::Data(i) => {
            let rig = h
                .drive(
                    async move { reopen_rig(&g, data, parity, intents).await },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            h.rig = rig;
            h.rig.core.mark_absent(target);
            let core = h.rig.core.clone();
            let rec = h
                .drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            ensure!(
                h,
                rec.unrecoverable_granules == 0,
                "{what}: degraded recovery reported unrecoverable granules: {rec:?}"
            );
            ensure!(
                h,
                spare.volatile_sector_count() == 0,
                "{what}: Absent data spare was written during recovery"
            );
            let win_len = h.geo.data_lens[i as usize];
            if check_oob {
                let bad_win = spare.slice(0, win_len).map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context: format!("{what} oob slice: {e}"),
                })?;
                let err = h
                    .rig
                    .core
                    .replace_disk_at_cursor(target, bad_win, None, total + 1);
                ensure!(
                    h,
                    matches!(err, Err(ArrayError::Geometry(_)))
                        && h.rig.core.health().contains(&(target, DiskHealth::Absent)),
                    "{what}: out-of-bounds start_granule was not cleanly rejected: {err:?}"
                );
            }
            let win = spare.slice(0, win_len).map_err(|e| Failure {
                suite: "array",
                profile: None,
                seed,
                context: format!("{what} resume slice: {e}"),
            })?;
            h.rig
                .core
                .replace_disk_at_cursor(target, win, None, cursor)
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context: format!("{what} replace_disk_at_cursor({cursor}): {e}"),
                })?;
        }
        DiskRef::Parity(j) => {
            let fp = vec![j as usize];
            let rig = h
                .drive(
                    async move { reopen_rig_degraded(&g, data, parity, intents, &fp).await },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            h.rig = rig;
            let core = h.rig.core.clone();
            let rec = h
                .drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            ensure!(
                h,
                rec.unrecoverable_granules == 0,
                "{what}: parity-degraded recovery reported unrecoverable granules: {rec:?}"
            );
            ensure!(
                h,
                spare.volatile_sector_count() == 0,
                "{what}: Failed parity spare was written during recovery"
            );
            if check_oob {
                let err = h
                    .rig
                    .core
                    .replace_disk_at_cursor(target, spare.clone(), None, total + 1);
                ensure!(
                    h,
                    matches!(err, Err(ArrayError::Geometry(_)))
                        && h.rig.core.health().contains(&(target, DiskHealth::Failed)),
                    "{what}: out-of-bounds parity start_granule was not cleanly rejected: {err:?}"
                );
            }
            // Format fresh all-dirty intent log on standalone intent device;
            // parity disk [0..pcover) retains flushed granules 0..cursor.
            let (g2, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = h.rig.intents[j as usize].clone();
            let ilog = h
                .drive(
                    async move { g2.create_intent(&sp_int, pcover, true).await },
                    what,
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
            h.rig
                .core
                .replace_disk_at_cursor(target, spare.clone(), Some(ilog), cursor)
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context: format!("{what} parity replace_disk_at_cursor({cursor}): {e}"),
                })?;
        }
    }
    let snap = h.rig.core.rebuild_report();
    ensure!(
        h,
        snap.is_some_and(|r| {
            r.target == target
                && r.progress.cursor == cursor
                && r.progress.total == total
                && !r.progress.done
        }),
        "{what}: unexpected rebuild_report after resume at cursor {cursor}: {snap:?}"
    );
    Ok(())
}

/// Multi-crash `cursor_granule` checkpointed rebuild resume
/// (`replace_disk_at_cursor`):
/// 1. Leg 1: rebuild partial batch (`cursor_1 > 0 && !done`), flush spare +
///    record `cursor_1`, optionally write an unflushed granule past `cursor_1`,
///    then **power cut #1** -> reopen -> recover -> `replace_disk_at_cursor(..., cursor_1)`.
/// 2. Leg 2: rebuild more batches (`cursor_2 > cursor_1 && !done`), flush spare
///    and record `cursor_2`, optionally write an unflushed granule past `cursor_2`,
///    then **power cut #2** -> reopen -> recover -> `replace_disk_at_cursor(..., cursor_2)`.
/// 3. Leg 3: finish rebuild to completion (verifying exact remaining write count
///    `total - cursor_2`), settle, `verify_shadow`, and `audit_durable`.
fn multi_crash_checkpoint_rebuild(
    h: &mut Harness,
    cfg: &FuzzConfig,
    target: DiskRef,
    cursor_1_already: Option<u64>,
    ckpt_rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let total = match target {
        DiskRef::Data(i) => h.granules(h.geo.data_lens[i as usize]),
        DiskRef::Parity(_) => h.granules(h.rig.core.parity_cover()),
    };
    let spare = match target {
        DiskRef::Data(i) => h.rig.data[i as usize].clone(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].clone(),
    };

    // --- Leg 1: 0 .. cursor_1 ---
    let cursor_1 = if let Some(c1) = cursor_1_already {
        c1
    } else {
        let max_s1 = (total / 2).max(1).min(total - 2);
        let step1 = ckpt_rng.random_range(1..=max_s1);
        let core = h.rig.core.clone();
        let rep1 = h
            .drive(
                async move { core.rebuild_step(step1).await.map_err(|e| e.to_string()) },
                "ckpt rebuild leg1",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        ensure!(
            h,
            rep1.progress.cursor == step1 && rep1.progress.cursor > 0 && !rep1.progress.done,
            "ckpt rebuild leg1 unexpected report: {rep1:?}"
        );
        rep1.progress.cursor
    };

    if ckpt_rng.random_bool(0.75) {
        live_flushed_write_surviving(h, target, ckpt_rng, "ckpt rebuild leg1 live write")?;
    }
    {
        let sp = spare.clone();
        h.drive(
            async move { sp.flush().await.map_err(|e| e.to_string()) },
            "ckpt rebuild leg1 spare flush",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    ensure!(
        h,
        spare.volatile_sector_count() == 0,
        "ckpt rebuild leg1 spare volatile cache non-empty after flush"
    );

    // Optional unflushed granule past cursor_1 to test torn writes past checkpoint.
    if cursor_1 + 1 < total && ckpt_rng.random_bool(0.75) {
        let core = h.rig.core.clone();
        let extra = h
            .drive(
                async move { core.rebuild_step(1).await.map_err(|e| e.to_string()) },
                "ckpt rebuild leg1 unflushed step",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        ensure!(
            h,
            !extra.progress.done,
            "ckpt rebuild leg1 unflushed step unexpectedly completed: {extra:?}"
        );
    }

    // --- Power Cut #1 -> Reopen #1 -> Recover #1 -> Resume at cursor_1 ---
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();
    reopen_recover_resume_at_cursor(h, target, &spare, cursor_1, total, true, "ckpt crash1")?;

    // --- Leg 2: cursor_1 .. cursor_2 ---
    let rem1 = total - cursor_1;
    let step2 = ckpt_rng.random_range(1..=(rem1 - 1));
    let cursor_2 = {
        let core = h.rig.core.clone();
        let rep2 = h
            .drive(
                async move { core.rebuild_step(step2).await.map_err(|e| e.to_string()) },
                "ckpt rebuild leg2",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        ensure!(
            h,
            rep2.progress.cursor == cursor_1 + step2
                && rep2.progress.cursor > cursor_1
                && !rep2.progress.done,
            "ckpt rebuild leg2 unexpected report (cursor_1={cursor_1}, step2={step2}): {rep2:?}"
        );
        rep2.progress.cursor
    };

    if ckpt_rng.random_bool(0.75) {
        live_flushed_write_surviving(h, target, ckpt_rng, "ckpt rebuild leg2 live write")?;
    }
    {
        let sp = spare.clone();
        h.drive(
            async move { sp.flush().await.map_err(|e| e.to_string()) },
            "ckpt rebuild leg2 spare flush",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    ensure!(
        h,
        spare.volatile_sector_count() == 0,
        "ckpt rebuild leg2 spare volatile cache non-empty after flush"
    );

    if cursor_2 + 1 < total && ckpt_rng.random_bool(0.75) {
        let core = h.rig.core.clone();
        let extra2 = h
            .drive(
                async move { core.rebuild_step(1).await.map_err(|e| e.to_string()) },
                "ckpt rebuild leg2 unflushed step",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        ensure!(
            h,
            !extra2.progress.done,
            "ckpt rebuild leg2 unflushed step unexpectedly completed: {extra2:?}"
        );
    }

    // --- Power Cut #2 -> Reopen #2 -> Recover #2 -> Resume at cursor_2 ---
    if cfg.chaos && ckpt_rng.random_bool(0.5) {
        for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
            d.power_cut_reordered(ckpt_rng);
        }
    } else {
        testkit::power_cut_all(&h.rig);
    }
    h.exe.clear_tasks();
    reopen_recover_resume_at_cursor(h, target, &spare, cursor_2, total, false, "ckpt crash2")?;

    // --- Leg 3: cursor_2 .. total to completion ---
    let writes_before = disk_dev_writes(&h.rig.core, target);
    let batch3 = ckpt_rng.random_range(1..=4u64);

    // For a Data target with surviving peers, race a live writer concurrently
    // with the final resume leg; `Data(i)` rejects guest writes while
    // rebuilding, so its `dev_writes` delta is still strictly `total - cursor_2`.
    let race_lane: Option<(usize, u64, Vec<u8>)> = if let DiskRef::Data(di) = target {
        let surv: Vec<usize> = (0..h.geo.data_lens.len())
            .filter(|&v| v != di as usize)
            .collect();
        surv.choose(ckpt_rng).map(|&v| {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let n_slots = h.geo.data_lens[v] / align;
            let off = ckpt_rng.random_range(0..n_slots) * align;
            let pay: Vec<u8> = (0..align as usize).map(|_| ckpt_rng.random()).collect();
            (v, off, pay)
        })
    } else {
        None
    };

    if let Some((rv, roff, rpay)) = race_lane {
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = h.rig.core.clone();
            let wres = wres.clone();
            let p = rpay.clone();
            h.exe.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = core
                    .write(rv, roff, &buf)
                    .await
                    .map_err(|e| format!("ckpt leg3 writer: {e}"));
                *wres.borrow_mut() = Some(out);
            });
        }
        let rres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = h.rig.core.clone();
            let rres = rres.clone();
            h.exe.spawn(async move {
                let out = loop {
                    match core.rebuild_step(batch3).await {
                        Ok(p) if p.progress.done => break Ok(()),
                        Ok(_) => yield_now().await,
                        Err(e) => break Err(format!("ckpt leg3 rebuild: {e}")),
                    }
                };
                *rres.borrow_mut() = Some(out);
            });
        }
        let (w2, r2) = (wres.clone(), rres.clone());
        let out = h.exe.run_until(
            move || w2.borrow().is_some() && r2.borrow().is_some(),
            10_000_000,
        );
        ensure!(
            h,
            matches!(out, RunOutcome::PredicateMet),
            "ckpt rebuild leg3+writer stalled/budget ({out:?})"
        );
        wres.borrow_mut()
            .take()
            .unwrap()
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        rres.borrow_mut()
            .take()
            .unwrap()
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        h.shadow[rv][roff as usize..roff as usize + rpay.len()].copy_from_slice(&rpay);
    } else {
        let core = h.rig.core.clone();
        h.drive(
            async move {
                loop {
                    let p = core.rebuild_step(batch3).await.map_err(|e| e.to_string())?;
                    if p.progress.done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "ckpt rebuild leg3",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }

    let writes_after = disk_dev_writes(&h.rig.core, target);
    ensure!(
        h,
        writes_after - writes_before == total - cursor_2,
        "ckpt leg3 wrote {} granules instead of remaining {} (cursor_2={cursor_2}, total={total})",
        writes_after - writes_before,
        total - cursor_2
    );
    ensure!(
        h,
        h.rig.core.health().contains(&(target, DiskHealth::Healthy))
            && h.rig.core.rebuild_report().is_none(),
        "ckpt rebuild did not promote {target:?} to Healthy cleanly"
    );

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "ckpt rebuild final settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.verify_shadow("ckpt rebuild final read-back")?;
    h.audit_durable("ckpt rebuild final audit")?;
    h.summary.multi_crash_checkpoint_resumes += 1;
    Ok(())
}

/// Kill a disk, verify degraded reads, replace and rebuild.
fn fail_rebuild_phase(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.fail_rebuilds += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-fail settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;

    let n = h.rig.data.len();
    let victim = rng.random_range(0..n + h.rig.parity.len());
    let (target, spare_len, spare_au) = if victim < n {
        (
            DiskRef::Data(victim as u32),
            h.geo.data_lens[victim],
            h.geo.data_au[victim],
        )
    } else {
        // A parity spare is a parity-shaped disk: usable prefix >= pcover
        // plus its own tail metadata window.
        let pj = victim - n;
        (
            DiskRef::Parity(pj as u32),
            h.geo.parity_dev_len(h.pcover()),
            h.geo.parity_au[pj],
        )
    };
    match target {
        DiskRef::Data(i) => h.rig.data[i as usize].kill(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].kill(),
    }
    h.rig.core.fail_disk(target);

    // Degraded correctness before the rebuild.
    h.verify_shadow("degraded read-back")?;

    let mut rb_rng = substream(
        h.seed,
        &format!("fr-cancel-ckpt-{}", h.summary.fail_rebuilds),
    );
    let target_total_granules = match target {
        DiskRef::Data(i) => h.granules(h.geo.data_lens[i as usize]),
        DiskRef::Parity(_) => h.granules(h.rig.core.parity_cover()),
    };

    // Periodically exercise cooperative mid-sweep `cancel_rebuild` alongside
    // active writers before installing the final spare (leaves `target` back
    // in `Failed` so the full replace + rebuild flow below runs unchanged).
    let cancel_prob = if cfg.adversarial { 0.45 } else { 0.25 };
    if target_total_granules >= 2 && rb_rng.random_bool(cancel_prob) {
        cancel_rebuild_with_writers(
            h,
            target,
            spare_len,
            spare_au,
            target_total_granules,
            &mut rb_rng,
        )?;
    }

    let spare = SimDev::with_atomic_unit(
        spare_len,
        spare_au,
        substream(h.seed, &format!("spare-{}", h.summary.fail_rebuilds)),
    );
    match target {
        DiskRef::Data(i) => {
            h.rig
                .core
                .replace_disk(target, spare.clone(), None)
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context: format!("replace: {e}"),
                })?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            // Parity spare: fresh ALL-DIRTY standalone intent log.
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(h.seed, &format!("spare-intent-{}", h.summary.fail_rebuilds)),
            );
            let sp_int_c = sp_int.clone();
            let log = h
                .drive(
                    async move { g.create_intent(&sp_int_c, pcover, true).await },
                    "spare intent",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context,
                })?;
            h.rig
                .core
                .replace_disk(target, spare.clone(), Some(log))
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context: format!("replace: {e}"),
                })?;
            h.rig.parity[j as usize] = spare;
            h.rig.intents[j as usize] = sp_int;
        }
    }

    // For a parity spare, interleave `clear_idle` mid-rebuild (from a fresh
    // substream `fr-clear-idle-{n}`) and occasionally cut power mid-rebuild to
    // verify `clear_idle` never clears a rebuilding parity spare's un-rebuilt
    // regions (#8.1B). When the single-cut arm does not fire and at least 2
    // granules remain, optionally run the 2-crash `replace_disk_at_cursor`
    // checkpoint resume flow.
    if matches!(target, DiskRef::Parity(_)) {
        let mut fr_rng = substream(
            h.seed,
            &format!("fr-clear-idle-{}", h.summary.fail_rebuilds),
        );
        let step_n = if target_total_granules >= 3 {
            4u64.min(target_total_granules - 2)
        } else {
            1
        };
        let core = h.rig.core.clone();
        let first = h
            .drive(
                async move { core.rebuild_step(step_n).await.map_err(|e| e.to_string()) },
                "parity rebuild first step",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
        if !first.progress.done {
            let ci_prob = if cfg.chaos { 0.9 } else { 0.55 };
            if fr_rng.random_bool(ci_prob) {
                let dwell = if fr_rng.random_bool(0.35) { 0 } else { 1000 };
                let core = h.rig.core.clone();
                let cleared = h
                    .drive(
                        async move {
                            core.clear_idle(2000, dwell)
                                .await
                                .map_err(|e| e.to_string())
                        },
                        "mid-parity-rebuild clear_idle",
                    )?
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                h.summary.clear_idle_runs += 1;
                h.summary.clear_idle_cleared += cleared;
                if dwell == 0 {
                    h.summary.clear_idle_zero_dwell += 1;
                }
            }
            let crash_prob = if cfg.chaos { 0.5 } else { 0.3 };
            if fr_rng.random_bool(crash_prob) {
                testkit::power_cut_all(&h.rig);
                h.exe.clear_tasks();
                let (data, parity, intents) = (
                    h.rig.data.clone(),
                    h.rig.parity.clone(),
                    h.rig.intents.clone(),
                );
                let g = h.geo.clone();
                let seed = h.seed;
                let rig = h
                    .drive(
                        async move { reopen_rig(&g, data, parity, intents).await },
                        "mid-rebuild reopen",
                    )?
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed,
                        context,
                    })?;
                h.rig = rig;
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.recover().await.map_err(|e| e.to_string()) },
                    "mid-rebuild recover",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
                let core = h.rig.core.clone();
                h.drive(
                    async move { core.settle().await.map_err(|e| e.to_string()) },
                    "mid-rebuild post-recover settle",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed,
                    context,
                })?;
                return h.audit_durable("mid-parity-rebuild crash recovery audit");
            }
            let ckpt_prob = if cfg.adversarial { 0.70 } else { 0.35 };
            if target_total_granules >= 3
                && first.progress.cursor + 1 < target_total_granules
                && rb_rng.random_bool(ckpt_prob)
            {
                return multi_crash_checkpoint_rebuild(
                    h,
                    cfg,
                    target,
                    Some(first.progress.cursor),
                    &mut rb_rng,
                );
            }
        }
    } else {
        let ckpt_prob = if cfg.adversarial { 0.65 } else { 0.35 };
        if target_total_granules >= 3 && rb_rng.random_bool(ckpt_prob) {
            return multi_crash_checkpoint_rebuild(h, cfg, target, None, &mut rb_rng);
        }
    }

    let core = h.rig.core.clone();
    if core.rebuild_report().is_some() {
        h.drive(
            async move {
                loop {
                    let p = core.rebuild_step(8).await.map_err(|e| e.to_string())?;
                    if p.progress.done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "rebuild",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-rebuild settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;
    h.audit_durable("post-rebuild audit")
}

/// DEGRADED-window crash exploration: fail one member, keep the guest IO
/// running degraded, then cut power mid-window — the state every other
/// phase only ever verified quiescently.
///
/// Flow: settle (drains every volatile cache — the untouched-victim oracle
/// below depends on it), administratively fail one seeded member via
/// `fail_disk`. The underlying SimDev deliberately stays ALIVE: a buggy
/// write to a Failed member must LAND so the byte-exact oracle can see it
/// (a dead device would mask the bug with an error), reopen must be able to
/// read a parity victim's intent log (production attaches held-failed
/// parity members at boot), and `recover()` must be able to read a data
/// victim's frozen bytes (see below).
///
/// The crash workload then runs on the SURVIVING vdevs only — a DATA
/// victim's vdev rejects guest writes at the health gate (EIO), so its
/// lanes are excluded from the plan and the committed-set oracle. For a
/// DATA victim a concurrent reader additionally issues degraded reads of
/// the failed vdev at the same granule positions the surviving writers hit:
/// reconstruct-under-the-stripe-lock racing live RMW on shared parity
/// stripes. That race is decidable, not merely legal: the victim's content
/// is frozen (its writes are rejected) and both reconstruction and RMW run
/// under the stripe lock, so a reconstructing read can only observe a
/// consistent live codeword — every degraded read must equal the victim's
/// shadow EXACTLY, regardless of concurrent writes to other vdevs.
///
/// Power cut at a seeded step, reopen, then RE-FAIL the same member BEFORE
/// `recover()`: reopen builds a fresh core (RAM health resets to Healthy),
/// but in production the config's `state: failed` persists across restart
/// and boot re-applies it before recovery. For a PARITY victim this mirrors
/// production exactly (`coordinator/boot.rs`: failed states applied, then
/// recovery completes on the survivors, never trusting or writing the
/// failed member). For a DATA victim the restart leg is AHEAD of what
/// production allows today — boot refuses to start with a failed data
/// member ("replace the failed data disk first"), precisely because
/// `recover()` must read every data disk. At the core level that contract
/// is satisfied here: the victim is failed-but-readable, recovery reads its
/// frozen bytes directly (the data-codeword path is health-agnostic by
/// design) and recomputes consistent parity from ground truth. The sim pins
/// that core-level behavior now, so a future degraded-start daemon inherits
/// it already verified.
///
/// Oracles after recovery:
/// - committed-set exactness + per-sector `{baseline, payload}` legality
///   for the surviving writers (the standard crash oracle — flushes touch
///   only writable members, so the block contract is unchanged);
/// - shadow-exact reads while STILL degraded (`verify_shadow`: a data
///   victim's vdev is served by reconstruction, post-recovery);
/// - survivor-restricted parity audit (`check_parity` with the live filter
///   — a failed parity member's bytes prove nothing);
/// - the victim byte-identical to its at-failure durable snapshot with an
///   empty volatile cache, checked BOTH just before the cut and at the end:
///   nothing — guest writes, intent marks, recovery, settle — may ever
///   write a Failed member. The settle-then-fail ordering makes the pre-cut
///   check complete: any volatile sector on the victim is already a
///   violation, so torn-on-cut writes cannot hide.
///
/// The phase always exits through replace + rebuild-to-completion + a full
/// parity audit: every other phase assumes all-healthy entry (scrub gates
/// on it; `workload_phase` documents it), so leaving the member Failed
/// would break phase composition.
///
/// Determinism: all intra-phase draws come from fresh substreams
/// (`degraded-crash-{n}`, `dg-spare-{n}`), never `phase_rng` — the phase
/// SELECTION stream is perturbed only by the widened `0..6` draw range
/// (the accepted seed re-baseline; see the module NOTE).
/// One member degraded during `degraded_crash_phase` or `chaos_phase`.
#[derive(Clone, Copy)]
struct Victim {
    disk: DiskRef,
    /// `true` => `mark_absent` (vanished disk; stand-in corrupted before recovery).
    absent: bool,
    /// `true` => present-`Failed` data disk armed with fatal read EIO right
    /// before `recover()` (forces fallback reconstruction — #8.6).
    bad_sector_on_recover: bool,
}

fn victim_simdev(rig: &SimRig, disk: DiskRef) -> SimDev {
    match disk {
        DiskRef::Data(i) => rig.data[i as usize].clone(),
        DiskRef::Parity(j) => rig.parity[j as usize].clone(),
    }
}

/// Replace `target` with a fresh spare seeded by `spare_label`, drive rebuild
/// to completion (optionally running a mid-rebuild `clear_idle` on parity
/// spares), and update `h.rig`.
fn replace_and_rebuild_victim(
    h: &mut Harness,
    target: DiskRef,
    spare_label: &str,
    mid_rebuild_clear_idle: Option<u64>,
) -> Result<(), Failure> {
    let (spare_len, spare_au) = match target {
        DiskRef::Data(i) => (h.geo.data_lens[i as usize], h.geo.data_au[i as usize]),
        DiskRef::Parity(j) => (
            h.geo.parity_dev_len(h.pcover()),
            h.geo.parity_au[j as usize],
        ),
    };
    let spare = SimDev::with_atomic_unit(spare_len, spare_au, substream(h.seed, spare_label));
    match target {
        DiskRef::Data(i) => {
            h.rig
                .core
                .replace_disk(target, spare.clone(), None)
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context: format!("replace ({spare_label}): {e}"),
                })?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            let (g, pcover) = (h.geo.clone(), h.pcover());
            let sp_int = SimDev::new(
                g.intent_dev_len(pcover),
                substream(h.seed, &format!("{spare_label}-intent")),
            );
            let sp_int_c = sp_int.clone();
            let log = h
                .drive(
                    async move { g.create_intent(&sp_int_c, pcover, true).await },
                    "spare intent",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context,
                })?;
            h.rig
                .core
                .replace_disk(target, spare.clone(), Some(log))
                .map_err(|e| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context: format!("replace ({spare_label}): {e}"),
                })?;
            h.rig.parity[j as usize] = spare;
            h.rig.intents[j as usize] = sp_int;
        }
    }

    if let (DiskRef::Parity(_), Some(dwell)) = (target, mid_rebuild_clear_idle) {
        let core = h.rig.core.clone();
        let first = h
            .drive(
                async move { core.rebuild_step(4).await.map_err(|e| e.to_string()) },
                "rebuild first step",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
        if !first.progress.done {
            let core = h.rig.core.clone();
            let cleared = h
                .drive(
                    async move {
                        core.clear_idle(2000, dwell)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    "mid-rebuild clear_idle",
                )?
                .map_err(|context| Failure {
                    suite: "array",
                    profile: None,
                    seed: h.seed,
                    context,
                })?;
            h.summary.clear_idle_runs += 1;
            h.summary.clear_idle_cleared += cleared;
            if dwell == 0 {
                h.summary.clear_idle_zero_dwell += 1;
            }
        }
    }

    let seed = h.seed;
    let core = h.rig.core.clone();
    if core.rebuild_report().is_some() {
        h.drive(
            async move {
                loop {
                    let p = core.rebuild_step(8).await.map_err(|e| e.to_string())?;
                    if p.progress.done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "rebuild to completion",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    Ok(())
}

/// Scratch check of `> P` missing members during degraded recovery: verifies
/// `recover()` completes without wedging, reports `unrecoverable_granules > 0`,
/// refuses reads on absent vdevs, and serves healthy survivors cleanly. Runs
/// on a lightweight scratch `SimRig` matching `h.geo` so `h.rig` stays intact
/// for phase composition.
fn beyond_tolerance_scratch_check(h: &mut Harness) -> Result<(), Failure> {
    let n_data = h.geo.data_lens.len();
    let n_par = h.geo.n_parity as usize;
    if n_data <= n_par {
        return Ok(());
    }
    let idx = h.summary.beyond_tolerance_recoveries + 1;
    let scratch_seed = h.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut exe = SimExecutor::from_seed(scratch_seed);
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move { build_rig(scratch_seed, &g).await })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("beyond-tolerance build stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;

    // Write & flush one granule (or full disk if smaller) per vdev into region
    // 0 without settling so region 0 is dirty on every parity disk.
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(n_data);
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        let len = vlen.min(h.geo.granule) as usize;
        let mut rng = substream(h.seed, &format!("bt-pay-{idx}-{v}"));
        payloads.push((0..len).map(|_| rng.random()).collect());
    }
    {
        let core = rig.core.clone();
        let pays = payloads.clone();
        testkit::try_drive(&mut exe, async move {
            core.settle().await.map_err(|e| e.to_string())?;
            for (v, pay) in pays.iter().enumerate() {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(pay);
                core.write(v, 0, &buf).await.map_err(|e| e.to_string())?;
                core.flush(v).await.map_err(|e| e.to_string())?;
            }
            Ok::<_, String>(())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("beyond-tolerance writes stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }

    // Exceed parity tolerance by 1 while keeping >= 1 writable parity disk so
    // recovery actually processes dirty region 0:
    // - P >= 2: mark `n_par` data disks Absent + Parity(0) Failed (`n_par + 1`
    //   missing, leaving >= 1 healthy data disk AND >= 1 writable parity disk).
    // - P == 1: mark Data(0) and Data(1) Absent (`2 > 1` missing, Parity(0)
    //   writable, and Data(2..) healthy if N >= 3).
    let mut absent_data = Vec::new();
    if n_par >= 2 {
        for v in 0..n_par {
            rig.core.mark_absent(DiskRef::Data(v as u32));
            absent_data.push(v);
        }
        rig.core.fail_disk(DiskRef::Parity(0));
    } else {
        rig.core.mark_absent(DiskRef::Data(0));
        rig.core.mark_absent(DiskRef::Data(1));
        absent_data.push(0);
        absent_data.push(1);
    }

    let report = {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move {
            core.recover().await.map_err(|e| e.to_string())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("beyond-tolerance recover stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?
    };
    ensure!(
        h,
        report.progress.done && report.unrecoverable_granules > 0,
        "beyond-tolerance (> P) recovery must complete with unrecoverable_granules > 0: {report:?}"
    );

    // P0-1 multi-reboot dirty-bit audit: unrecoverable regions MUST remain
    // dirty and `was_clean_shutdown()` MUST be false across power cut + reopen,
    // and returning the missing disk(s) MUST recompute them back to consistent.
    ensure!(
        h,
        !rig.core.dirty_region_union().is_empty(),
        "P0-1 violated: beyond-tolerance recovery cleared unrecoverable dirty region(s)"
    );

    // Absent vdevs must error (never fabricate); healthy survivors must serve
    // their exact bytes.
    {
        let core = rig.core.clone();
        let pays = payloads.clone();
        let abs = absent_data;
        testkit::try_drive(&mut exe, async move {
            for (v, pay) in pays.iter().enumerate() {
                let mut buf = AlignedBuf::new(pay.len());
                if abs.contains(&v) {
                    if core.read(v, 0, &mut buf).await.is_ok() {
                        return Err(format!(
                            "beyond-tolerance read of absent vdev {v} succeeded (fabricated data)"
                        ));
                    }
                } else {
                    core.read(v, 0, &mut buf)
                        .await
                        .map_err(|e| format!("beyond-tolerance survivor read vdev {v}: {e}"))?;
                    if buf.as_slice() != pay.as_slice() {
                        return Err(format!("beyond-tolerance survivor vdev {v} data corrupted"));
                    }
                }
            }
            Ok::<_, String>(())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("beyond-tolerance reads stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }

    // Power-cut and reboot: verify every surviving intent log still reports
    // `!was_clean_shutdown()`, then recover with all disks back healthy and
    // verify full codeword consistency.
    testkit::power_cut_all(&rig);
    let (data, parity, intents) = (rig.data.clone(), rig.parity.clone(), rig.intents.clone());
    let live_par_indices: Vec<usize> = if n_par >= 2 {
        (1..n_par).collect()
    } else {
        (0..n_par).collect()
    };
    for &pj in &live_par_indices {
        let idev = intents[pj].clone();
        let log = testkit::try_drive(&mut exe, async move { IntentLog::open(idev).await })
            .map_err(|out| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("beyond-tolerance intent[{pj}] reopen stalled ({out:?})"),
            })?
            .map_err(|e| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context: format!("beyond-tolerance intent[{pj}] reopen failed: {e}"),
            })?;
        ensure!(
            h,
            !log.was_clean_shutdown(),
            "P0-1 violated: beyond-tolerance recovery set clean_shutdown on parity[{pj}]"
        );
    }

    let g = h.geo.clone();
    let reopened = testkit::try_drive(&mut exe, async move {
        reopen_rig(&g, data, parity, intents).await
    })
    .map_err(|out| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context: format!("beyond-tolerance reboot reopen stalled ({out:?})"),
    })?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;
    {
        let core = reopened.core.clone();
        testkit::try_drive(&mut exe, async move {
            let r = core.recover().await.map_err(|e| e.to_string())?;
            if r.unrecoverable_granules != 0 {
                return Err(format!("reboot recovery had unrecoverable granules: {r:?}"));
            }
            core.settle().await.map_err(|e| e.to_string())
        })
        .map_err(|out| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("beyond-tolerance reboot recover stalled ({out:?})"),
        })?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    }
    testkit::check_parity(
        &reopened.data,
        &reopened.parity,
        &h.geo.data_lens,
        h.geo.n_parity,
        h.geo.granule,
        None,
    )
    .map_err(|e| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context: format!("P0-1 reboot recovery parity audit failed: {e}"),
    })?;

    h.summary.beyond_tolerance_recoveries += 1;
    h.summary.multi_reboot_dirty_audits += 1;
    Ok(())
}

fn degraded_crash_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.degraded_crashes += 1;
    let phase_no = h.summary.degraded_crashes;
    let mut drng = substream(h.seed, &format!("degraded-crash-{phase_no}"));
    let mut erng = substream(h.seed, &format!("dg-ext-{phase_no}"));

    // Phase-composition invariant: every phase leaves the array all-healthy,
    // so a failure here is a harness bug, not a core bug — but it must be
    // loud (failing an extra member could exceed the parity tolerance and
    // produce unattributable downstream failures).
    ensure!(
        h,
        h.rig
            .core
            .health()
            .iter()
            .all(|(_, hl)| *hl == DiskHealth::Healthy),
        "degraded_crash entered with a non-healthy array (phase composition broken)"
    );

    // Clean starting point: consistent durable codeword, all volatile caches
    // (including the future victims') drained.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-degraded settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;

    // Primary victim drawn from the original `degraded-crash-{n}` stream;
    // extended victim options (Absent, present-Failed bad-sector EIO, and
    // P>=2 multi-victim selection) draw exclusively from `dg-ext-{n}`.
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let vi = drng.random_range(0..n_data + n_par);
    let primary_disk = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };

    let make_victim = |disk: DiskRef, rng: &mut ChaCha8Rng| -> Victim {
        if matches!(disk, DiskRef::Data(_)) {
            let absent = rng.random_bool(0.35);
            let bad_sector_on_recover = !absent && rng.random_bool(0.35);
            Victim {
                disk,
                absent,
                bad_sector_on_recover,
            }
        } else {
            Victim {
                disk,
                absent: false,
                bad_sector_on_recover: false,
            }
        }
    };

    let mut victims: Vec<Victim> = vec![make_victim(primary_disk, &mut erng)];
    // On P >= 2, optionally add 1..(P-1) extra victims (always keeping >= 1
    // healthy data disk so surviving writers have work).
    let multi_prob = if cfg.chaos || cfg.shapes { 0.65 } else { 0.45 };
    if n_par >= 2 && erng.random_bool(multi_prob) {
        let extra_target = erng.random_range(1..n_par);
        let mut pool: Vec<DiskRef> = (0..n_data)
            .map(|i| DiskRef::Data(i as u32))
            .chain((0..n_par).map(|j| DiskRef::Parity(j as u32)))
            .filter(|&d| d != primary_disk)
            .collect();
        pool.shuffle(&mut erng);
        for d in pool {
            if victims.len() > extra_target {
                break;
            }
            if matches!(d, DiskRef::Data(_)) {
                let data_victims = victims
                    .iter()
                    .filter(|v| matches!(v.disk, DiskRef::Data(_)))
                    .count();
                if data_victims + 1 >= n_data {
                    continue;
                }
            }
            victims.push(make_victim(d, &mut erng));
        }
    }

    if victims.len() >= 2 {
        h.summary.multi_victim_degraded_crashes += 1;
    }
    if victims.iter().any(|v| v.absent) {
        h.summary.absent_degraded_crashes += 1;
    }

    // Apply degraded state & capture pre-window snapshots for untouched-victim oracle.
    let mut at_failure: Vec<(Victim, SimDev, Vec<u8>)> = Vec::with_capacity(victims.len());
    for &v in &victims {
        let dev = victim_simdev(&h.rig, v.disk);
        if v.absent {
            h.rig.core.mark_absent(v.disk);
        } else {
            h.rig.core.fail_disk_for_recovery(v.disk);
        }
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "victim {:?} volatile cache not drained by the pre-fail settle",
            v.disk
        );
        at_failure.push((v, dev.clone(), dev.durable_snapshot()));
    }

    // Degraded workload: writers on the surviving vdevs only.
    h.epoch += 1;
    let mut lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    lanes.retain(|l| {
        !victims
            .iter()
            .any(|v| v.disk == DiskRef::Data(l.vdev as u32))
    });
    let lanes = Rc::new(lanes);
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Two writer tasks split the lanes; flush every third write (the same
    // shape as `crash_workload`, sharing its `Ev`/`committed` oracle).
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }

    // DATA victims: a reader task racing the writers with degraded reads of
    // every failed/absent data vdev at shared stripe offsets.
    let degraded_reads = Rc::new(RefCell::new(0u64));
    let read_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let data_victim_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Data(i) => Some(i as usize),
            DiskRef::Parity(_) => None,
        })
        .collect();
    if !data_victim_indices.is_empty() {
        let granule = h.geo.granule;
        let mut plan: Vec<(usize, u64, usize)> = Vec::new();
        for &vd in &data_victim_indices {
            let vlen = h.geo.data_lens[vd];
            let vgran = h.granules(vlen);
            if lanes.is_empty() {
                // Single-data-disk (N=1) degraded read when Data(0) is the
                // victim: still exercise degraded reconstruction directly.
                for g_idx in 0..vgran.min(4) {
                    let off = g_idx * granule;
                    plan.push((vd, off, granule.min(vlen - off) as usize));
                }
            } else {
                for l in lanes.iter() {
                    let off = ((l.off / granule) % vgran) * granule;
                    plan.push((vd, off, granule.min(vlen - off) as usize));
                }
            }
        }
        let core = h.rig.core.clone();
        let shadows: Vec<Vec<u8>> = h.shadow.clone();
        let (dr, rerr) = (degraded_reads.clone(), read_err.clone());
        h.exe.spawn(async move {
            for (vd, off, len) in plan {
                let mut buf = AlignedBuf::new(len);
                match core.read(vd, off, &mut buf).await {
                    Ok(()) => {
                        if buf.as_slice() != &shadows[vd][off as usize..off as usize + len] {
                            *rerr.borrow_mut() = Some(format!(
                                "degraded read of failed vdev {vd} off {off} diverged from \
                                 the frozen shadow under concurrent survivor writes"
                            ));
                            return;
                        }
                    }
                    Err(e) => {
                        *rerr.borrow_mut() =
                            Some(format!("degraded read of failed vdev {vd} off {off}: {e}"));
                        return;
                    }
                }
                *dr.borrow_mut() += 1;
            }
        });
    }

    // Interleave concurrent `clear_idle` in the degraded window (oracle-sound
    // because failed parity victims stay failed on reopen and are replaced with
    // all-dirty spares).
    let ci_counters = ClearIdleCounters::default();
    let ci_prob = if cfg.chaos { 0.85 } else { 0.6 };
    if erng.random_bool(ci_prob) {
        let ci_rng = substream(h.seed, &format!("dg-clear-idle-{phase_no}"));
        spawn_clear_idle_task(&mut h.exe, h.rig.core.clone(), ci_rng, ci_counters.clone());
    }

    // Power-cut discipline:
    // - If ALL data victims are present-and-readable (`!has_unreadable_data`),
    //   recovery reads every data disk directly, so a genuine mid-flight torn
    //   power cut closes every write hole cleanly.
    // - If any data victim is `Absent` or `bad_sector_on_recover`, recovery
    //   must reconstruct that data shard from survivors + parity; an UNFLUSHED
    //   torn write on a surviving data disk against parity is mathematically
    //   unrecoverable with zero spare redundancy (standard RAID degraded write
    //   hole). Therefore we run the live concurrent race to quiescence, flush
    //   surviving vdevs (leaving >= 1 dirty region unsettled so `recover()`
    //   genuinely reconstructs), then cut power.
    let has_unreadable_data = victims.iter().any(|v| v.absent || v.bad_sector_on_recover);

    let max_cut = if cfg.adversarial { 4000 } else { 1500 };
    let cut = drng.random_range(1..max_cut);
    let mut extra_dirty_lane: Option<(usize, u64, Vec<u8>)> = None;
    if has_unreadable_data {
        let out = h.exe.run_until(|| false, 10_000_000);
        ensure!(
            h,
            matches!(out, RunOutcome::Stalled),
            "degraded-crash unreadable-data workload stalled/budget ({out:?})"
        );
        // Flush surviving vdevs so every write is durable (no torn survivor vs
        // parity), and if `clear_idle` cleared every region, write+flush one
        // fresh lane so `recover()` is guaranteed non-trivial dirty work.
        let healthy_vdevs: Vec<usize> = (0..n_data)
            .filter(|v| !data_victim_indices.contains(v))
            .collect();
        let core = h.rig.core.clone();
        let hv = healthy_vdevs.clone();
        h.drive(
            async move {
                for v in hv {
                    core.flush(v).await.map_err(|e| e.to_string())?;
                }
                Ok::<_, String>(())
            },
            "degraded unreadable-data survivor flush",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        if h.rig.core.dirty_region_union().is_empty()
            && let Some(&v) = healthy_vdevs.first()
        {
            let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
            let pay_len = 4096u64
                .max(align)
                .min(h.geo.granule)
                .min(h.geo.data_lens[v]) as usize;
            let pay: Vec<u8> = (0..pay_len).map(|_| erng.random()).collect();
            let core = h.rig.core.clone();
            let p2 = pay.clone();
            h.drive(
                async move {
                    let mut buf = AlignedBuf::new(p2.len());
                    buf.as_mut_slice().copy_from_slice(&p2);
                    core.write(v, 0, &buf).await.map_err(|e| e.to_string())?;
                    core.flush(v).await.map_err(|e| e.to_string())
                },
                "degraded extra dirty flush",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
            extra_dirty_lane = Some((v, 0, pay));
        }
    } else {
        let cut_outcome = h.exe.run_until(|| false, cut);
        if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
            h.summary.cut_in_flight += 1;
        }
    }
    ci_counters.fold_into_checked(h, "degraded_crash_phase")?;
    let events: Vec<Ev> = events.borrow().clone();
    h.summary.degraded_reads_raced += *degraded_reads.borrow();
    if let Some(context) = read_err.borrow_mut().take() {
        return Err(Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        });
    }

    // Untouched-victim oracle, first check — BEFORE the cut (and before any
    // intentional stand-in corruption for Absent disks).
    for (v, dev, snap) in &at_failure {
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "a write reached the degraded member {:?} during the degraded window \
             (volatile cache non-empty at the cut)",
            v.disk
        );
        ensure!(
            h,
            dev.durable_snapshot() == *snap,
            "the degraded member {:?}'s durable image changed during the degraded window",
            v.disk
        );
    }

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // For every Absent data victim, corrupt its durable bytes BEFORE reopen
    // and recovery: proves `recover()` reconstructs from survivors rather than
    // reading the stand-in placeholder.
    for v in &victims {
        if v.absent
            && let DiskRef::Data(i) = v.disk
        {
            let len = h.geo.data_lens[i as usize];
            h.rig.data[i as usize].corrupt_durable(0, len, &mut erng);
        }
    }

    // F11: Reassemble via declarative `DataSlotSpec::absent` /
    // `ParitySlotSpec::failed` (zero stand-in `SimDev` handles passed to
    // `ArrayCore` for Absent data victims); re-apply present-Failed state
    // BEFORE recover().
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let absent_data_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Data(i) if v.absent => Some(i as usize),
            _ => None,
        })
        .collect();
    let failed_par_indices: Vec<usize> = victims
        .iter()
        .filter_map(|v| match v.disk {
            DiskRef::Parity(j) if v.absent => Some(j as usize),
            _ => None,
        })
        .collect();
    let g = h.geo.clone();
    let seed = h.seed;
    let abs_d = absent_data_indices.clone();
    let fail_p = failed_par_indices.clone();
    let rig = h
        .drive(
            async move { reopen_rig_with_absent(&g, data, parity, intents, &abs_d, &fail_p).await },
            "degraded-crash reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    for v in &victims {
        if v.absent {
            continue;
        }
        h.rig.core.fail_disk_for_recovery(v.disk);
        if v.bad_sector_on_recover
            && let DiskRef::Data(i) = v.disk
        {
            h.rig.data[i as usize]
                .set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
            h.summary.failed_data_eio_recoveries += 1;
        }
    }

    let core = h.rig.core.clone();
    let rec_report = h
        .drive(
            async move { core.recover().await.map_err(|e| e.to_string()) },
            "degraded-crash recover",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    ensure!(
        h,
        rec_report.unrecoverable_granules == 0,
        "within-tolerance degraded recovery (victims={} <= P={}) reported unrecoverable granules: {:?}",
        victims.len(),
        n_par,
        rec_report
    );

    // Clear any recovery read-faults we armed on present-Failed data victims.
    for v in &victims {
        if v.bad_sector_on_recover {
            victim_simdev(&h.rig, v.disk).clear_faults();
        }
    }

    // Standard crash oracle on the surviving writers.
    if has_unreadable_data {
        // Every lane completed and was flushed before the cut.
        for l in lanes.iter() {
            h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
                .copy_from_slice(&l.payload);
        }
        if let Some((v, off, pay)) = extra_dirty_lane {
            h.shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
        }
    } else {
        let committed_set = committed(&events, &lanes);
        if !committed_set.is_empty() {
            h.summary.committed_nonempty += 1;
        }
        let core = h.rig.core.clone();
        let lanes2 = lanes.clone();
        let shadow_baseline = h.shadow.clone();
        let read_back: Vec<Vec<u8>> = h
            .drive(
                async move {
                    let mut out = Vec::new();
                    for l in lanes2.iter() {
                        let mut buf = AlignedBuf::new(l.payload.len());
                        core.read(l.vdev, l.off, &mut buf)
                            .await
                            .map_err(|e| format!("post-recovery read: {e}"))?;
                        out.push(buf.as_slice().to_vec());
                    }
                    Ok::<_, String>(out)
                },
                "degraded post-recovery reads",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        for (k, l) in lanes.iter().enumerate() {
            let got = &read_back[k];
            let baseline =
                &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
            if committed_set.contains(&k) {
                ensure!(
                    h,
                    got == &l.payload,
                    "committed lane {k} lost (vdev {}, off {}) in the degraded window",
                    l.vdev,
                    l.off
                );
            } else {
                let au = h.rig.data[l.vdev].atomic_unit() as usize;
                for (s, sector) in got.chunks(au).enumerate() {
                    let want_new = &l.payload[s * au..s * au + sector.len()];
                    let want_old = &baseline[s * au..s * au + sector.len()];
                    ensure!(
                        h,
                        sector == want_new || sector == want_old,
                        "lane {k} sector {s} holds a third value (degraded window)"
                    );
                }
            }
            h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
        }
    }

    // Shadow-exact reads while STILL degraded: every Failed / Absent data vdev
    // is served by reconstruction over the parity recovery just rebuilt.
    h.verify_shadow("degraded post-recovery read-back")?;

    // Settle on surviving parity disks.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded post-crash settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    // F11: Unconditional raw survivor parity audit using `h.shadow` as ground
    // truth — runs even when one or more data disks are `Absent` (and hold no
    // backing handle in `ArrayCore`).
    let live: Vec<usize> = (0..n_par)
        .filter(|&j| !victims.iter().any(|v| v.disk == DiskRef::Parity(j as u32)))
        .collect();
    let shadow_refs: Vec<&[u8]> = h.shadow.iter().map(Vec::as_slice).collect();
    testkit::check_parity_against_images(
        &shadow_refs,
        &h.rig.parity,
        h.rig.core.io_align(),
        h.geo.n_parity,
        h.geo.granule,
        Some(&live),
    )
    .map_err(|e| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context: format!("degraded post-recovery audit (survivors, shadow): write hole — {e}"),
    })?;

    // Untouched-victim oracle, final check (for all non-Absent victims).
    for (v, dev, snap) in &at_failure {
        if v.absent {
            continue;
        }
        ensure!(
            h,
            dev.durable_snapshot() == *snap,
            "the failed member {:?}'s durable image changed across reopen/recovery",
            v.disk
        );
        ensure!(
            h,
            dev.volatile_sector_count() == 0,
            "a write reached the failed member {:?} during reopen/recovery",
            v.disk
        );
    }

    // Replace + rebuild every victim sequentially back to all-healthy.
    for (slot, v) in victims.iter().enumerate() {
        let label = if slot == 0 {
            format!("dg-spare-{phase_no}")
        } else {
            format!("dg-spare-{phase_no}-{slot}")
        };
        let mid_ci = if matches!(v.disk, DiskRef::Parity(_)) && erng.random_bool(0.5) {
            Some(if erng.random_bool(0.35) { 0 } else { 1000 })
        } else {
            None
        };
        replace_and_rebuild_victim(h, v.disk, &label, mid_ci)?;
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded-crash post-rebuild settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("degraded-crash post-rebuild audit")?;

    // Periodically verify `> P` missing unrecoverable-granule accounting on a
    // lightweight scratch rig matching this seed's geometry.
    if erng.random_bool(if cfg.chaos || cfg.shapes { 0.65 } else { 0.35 }) {
        beyond_tolerance_scratch_check(h)?;
    }
    Ok(())
}

/// Combined chaos-mode adversarial phase (`FuzzConfig::chaos()`): exercises
/// three compound stress scenarios that cut across multiple invariants at once:
///
/// - **Scenario 0 (Transient fault storm + `clear_idle` + concurrent scrub +
///   power cut)**: bursty transient `ErrIo` queued on random parity/data disks
///   paired with a `DelaySteps` straggler, concurrent writers, concurrent
///   `clear_idle` (`dwell == 0` / `dwell > 0`), and a concurrent scrub, cut
///   mid-flight and checked against the full crash + parity-audit oracle.
/// - **Scenario 1 (Mid-rebuild parity spare + live writers + `clear_idle` +
///   power cut)**: replaces a parity disk with an all-dirty spare, races
///   `rebuild_step` against concurrent writers and `clear_idle`, cuts power
///   mid-rebuild, reopens, and verifies recovery closes every un-rebuilt
///   region without data loss or write holes (#8.1B).
/// - **Scenario 2 (Cascaded failure mid-rebuild)**: either fails the rebuilding
///   spare itself mid-rebuild (asserting `rebuild_step` aborts and never
///   promotes a `Failed` disk to `Healthy` — #8.9), or on `P >= 2` fails a
///   second distinct member mid-rebuild before power-cutting, recovering
///   doubly-degraded, and rebuilding both back to all-healthy.
fn chaos_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.chaos_phases += 1;
    let phase_no = h.summary.chaos_phases;
    let mut crng = substream(h.seed, &format!("chaos-{phase_no}"));

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-chaos settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed: h.seed,
        context,
    })?;

    let scenario = crng.random_range(0..7u32);
    match scenario {
        0 => chaos_fault_storm_scenario(h, cfg, phase_no, &mut crng),
        1 => chaos_mid_rebuild_parity_scenario(h, cfg, phase_no, &mut crng),
        2 => chaos_cascaded_rebuild_scenario(h, cfg, phase_no, &mut crng),
        3 => chaos_reordered_cache_scenario(h, cfg, phase_no, &mut crng),
        4 => chaos_phantom_misdirected_scenario(h, phase_no, &mut crng),
        5 => chaos_straggler_markov_scenario(h, cfg, phase_no, &mut crng),
        _ => chaos_chained_cascade_scenario(h, phase_no, &mut crng),
    }
}

fn chaos_fault_storm_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Snapshot fault counters across all disks so we accurately tally fires.
    let before_fires: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    // Queue a burst of transient EIOs on one parity disk (directly stressing
    // #8.1A alongside `clear_idle`) and a straggler DelaySteps on another disk.
    let storm_par = crng.random_range(0..h.rig.parity.len());
    let burst = crng.random_range(2..=4usize);
    for _ in 0..burst {
        let op = if crng.random_bool(0.7) {
            OpKind::Write
        } else {
            OpKind::Read
        };
        h.rig.parity[storm_par].push_fault(op, FaultAction::ErrIo { transient: true });
    }
    let slow_data = crng.random_range(0..h.rig.data.len());
    let delay = crng.random_range(1..=4u32);
    h.rig.data[slow_data].set_fault_all(OpKind::Write, FaultAction::DelaySteps(delay));

    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }

    // Concurrent `clear_idle` + concurrent `scrub_step` (tolerating transient
    // scrub errors from the storm).
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-ci-{phase_no}")),
        ci_counters.clone(),
    );
    {
        let core = h.rig.core.clone();
        h.exe.spawn(async move {
            for _ in 0..8 {
                match core.scrub_step(2).await {
                    Ok(r) if r.progress.done => break,
                    Ok(_) | Err(_) => yield_now().await,
                }
            }
        });
    }

    let cut = crng.random_range(20..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_allowing_io_err(h, "chaos_fault_storm")?;

    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    let events: Vec<Ev> = events.borrow().clone();
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "chaos storm reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos storm recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let committed_set = committed(&events, &lanes);
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("chaos storm read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos storm post-recovery reads",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos storm committed lane {k} lost (vdev {}, off {})",
                l.vdev,
                l.off
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "chaos storm lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos storm settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("chaos storm post-recovery audit")
}

fn chaos_mid_rebuild_parity_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let j = crng.random_range(0..h.rig.parity.len());
    let target = DiskRef::Parity(j as u32);
    h.rig.parity[j].kill();
    h.rig.core.fail_disk(target);

    let spare_len = h.geo.parity_dev_len(h.pcover());
    let spare = SimDev::with_atomic_unit(
        spare_len,
        h.geo.parity_au[j],
        substream(h.seed, &format!("chaos-spare-{phase_no}-0")),
    );
    let (g, pcover) = (h.geo.clone(), h.pcover());
    let sp_int = SimDev::new(
        g.intent_dev_len(pcover),
        substream(h.seed, &format!("chaos-spare-int-{phase_no}-0")),
    );
    let sp_int_c = sp_int.clone();
    let log = h
        .drive(
            async move { g.create_intent(&sp_int_c, pcover, true).await },
            "chaos parity spare intent",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    h.rig
        .core
        .replace_disk(target, spare.clone(), Some(log))
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("chaos parity replace: {e}"),
        })?;
    h.rig.parity[j] = spare;
    h.rig.intents[j] = sp_int;

    // Race partial parity rebuild against live writers + `clear_idle`, then cut.
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }
    {
        let core = h.rig.core.clone();
        h.exe.spawn(async move {
            loop {
                match core.rebuild_step(2).await {
                    Ok(p) if p.progress.done => break,
                    Ok(_) => yield_now().await,
                    Err(_) => break,
                }
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-rb-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let cut = crng.random_range(15..500u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_checked(h, "chaos_mid_rebuild_parity")?;

    let events: Vec<Ev> = events.borrow().clone();
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "chaos mid-rebuild reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos mid-rebuild recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let committed_set = committed(&events, &lanes);
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("chaos mid-rebuild read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos mid-rebuild reads",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos mid-rebuild committed lane {k} lost"
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "chaos mid-rebuild lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos mid-rebuild settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("chaos mid-rebuild parity audit")
}

fn chaos_cascaded_rebuild_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let fail_self = n_par < 2 || crng.random_bool(0.5);

    if fail_self {
        // Sub-arm A: fail the rebuilding spare mid-rebuild (#8.9) — verify
        // `rebuild_step` aborts, never promotes to Healthy, and a second spare
        // cleanly completes the rebuild.
        let vi = crng.random_range(0..n_data + n_par);
        let target = if vi < n_data {
            DiskRef::Data(vi as u32)
        } else {
            DiskRef::Parity((vi - n_data) as u32)
        };
        victim_simdev(&h.rig, target).kill();
        h.rig.core.fail_disk(target);

        let (spare_len, spare_au) = match target {
            DiskRef::Data(i) => (h.geo.data_lens[i as usize], h.geo.data_au[i as usize]),
            DiskRef::Parity(j) => (
                h.geo.parity_dev_len(h.pcover()),
                h.geo.parity_au[j as usize],
            ),
        };
        let spare1 = SimDev::with_atomic_unit(
            spare_len,
            spare_au,
            substream(h.seed, &format!("chaos-spare-{phase_no}-a1")),
        );
        match target {
            DiskRef::Data(i) => {
                h.rig
                    .core
                    .replace_disk(target, spare1.clone(), None)
                    .map_err(|e| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context: format!("chaos replace1: {e}"),
                    })?;
                h.rig.data[i as usize] = spare1;
            }
            DiskRef::Parity(j) => {
                let (g, pcover) = (h.geo.clone(), h.pcover());
                let sp_int = SimDev::new(
                    g.intent_dev_len(pcover),
                    substream(h.seed, &format!("chaos-spare-int-{phase_no}-a1")),
                );
                let sp_int_c = sp_int.clone();
                let log = h
                    .drive(
                        async move { g.create_intent(&sp_int_c, pcover, true).await },
                        "chaos spare1 intent",
                    )?
                    .map_err(|context| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context,
                    })?;
                h.rig
                    .core
                    .replace_disk(target, spare1.clone(), Some(log))
                    .map_err(|e| Failure {
                        suite: "array",
                        profile: None,
                        seed: h.seed,
                        context: format!("chaos replace1: {e}"),
                    })?;
                h.rig.parity[j as usize] = spare1;
                h.rig.intents[j as usize] = sp_int;
            }
        }

        let core = h.rig.core.clone();
        let step1 = h
            .drive(
                async move { core.rebuild_step(2).await.map_err(|e| e.to_string()) },
                "chaos self-fail step1",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed: h.seed,
                context,
            })?;
        if !step1.progress.done {
            h.rig.core.fail_disk(target);
            let core = h.rig.core.clone();
            let aborted = h.drive(
                async move {
                    for _ in 0..8 {
                        match core.rebuild_step(8).await {
                            Ok(p) if p.progress.done => return false,
                            Ok(_) => {}
                            Err(_) => return true,
                        }
                    }
                    false
                },
                "chaos self-fail abort check",
            )?;
            ensure!(
                h,
                aborted,
                "chaos mid-rebuild fail_disk({target:?}) did not abort rebuild_step"
            );
            ensure!(
                h,
                h.rig.core.health().contains(&(target, DiskHealth::Failed)),
                "chaos mid-rebuild failed target {target:?} was promoted away from Failed"
            );
            replace_and_rebuild_victim(h, target, &format!("chaos-spare-{phase_no}-a2"), None)?;
        }
        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| e.to_string()) },
            "chaos self-fail settle",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
        return h.audit_durable("chaos self-fail post-rebuild audit");
    }

    // Sub-arm B (P >= 2): replace parity victim v1 -> step partway -> fail a
    // second distinct member v2 mid-rebuild -> run live surviving writes +
    // `clear_idle` -> power cut -> reopen with v2 re-failed -> recover ->
    // replace & rebuild v2 -> full audit.
    let v1_idx = crng.random_range(0..n_par);
    let v1 = DiskRef::Parity(v1_idx as u32);
    let mut others: Vec<DiskRef> = (0..n_data)
        .map(|i| DiskRef::Data(i as u32))
        .chain(
            (0..n_par)
                .filter(|&j| j != v1_idx)
                .map(|j| DiskRef::Parity(j as u32)),
        )
        .collect();
    others.shuffle(crng);
    let v2 = others[0];

    h.rig.parity[v1_idx].kill();
    h.rig.core.fail_disk(v1);
    let spare_len = h.geo.parity_dev_len(h.pcover());
    let spare1 = SimDev::with_atomic_unit(
        spare_len,
        h.geo.parity_au[v1_idx],
        substream(h.seed, &format!("chaos-spare-{phase_no}-b1")),
    );
    let (g, pcover) = (h.geo.clone(), h.pcover());
    let sp_int = SimDev::new(
        g.intent_dev_len(pcover),
        substream(h.seed, &format!("chaos-spare-int-{phase_no}-b1")),
    );
    let sp_int_c = sp_int.clone();
    let log = h
        .drive(
            async move { g.create_intent(&sp_int_c, pcover, true).await },
            "chaos b1 intent",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    h.rig
        .core
        .replace_disk(v1, spare1.clone(), Some(log))
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context: format!("chaos b1 replace: {e}"),
        })?;
    h.rig.parity[v1_idx] = spare1;
    h.rig.intents[v1_idx] = sp_int;

    // Step v1 partway, then fail v2 mid-rebuild.
    let core = h.rig.core.clone();
    let _ = h
        .drive(
            async move { core.rebuild_step(2).await.map_err(|e| e.to_string()) },
            "chaos b1 step",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed: h.seed,
            context,
        })?;
    h.rig.core.fail_disk(v2);

    // Run surviving writers + `clear_idle`, then power-cut mid-flight.
    h.epoch += 1;
    let mut lanes = plan_lanes(h.seed, h.epoch, &h.geo, &h.rig.core, cfg.lanes_per_epoch);
    if let DiskRef::Data(i) = v2 {
        lanes.retain(|l| l.vdev != i as usize);
    }
    let lanes = Rc::new(lanes);
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-b-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let cut = crng.random_range(15..600u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_checked(h, "chaos_cascaded_rebuild")?;
    let events: Vec<Ev> = events.borrow().clone();

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reopen: v1's all-dirty parity spare is recovered in full while v2 is
    // re-failed before recovery.
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "chaos cascade reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    h.rig.core.fail_disk_for_recovery(v2);
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "chaos cascade recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let committed_set = committed(&events, &lanes);
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("chaos cascade read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "chaos cascade reads",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "chaos cascade committed lane {k} lost"
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "chaos cascade lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }
    h.verify_shadow("chaos cascade degraded read-back")?;

    // Replace + rebuild v2 to restore full health and verify full audit.
    replace_and_rebuild_victim(h, v2, &format!("chaos-spare-{phase_no}-b2"), None)?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "chaos cascade settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("chaos cascade final audit")
}

/// Chaos scenario 3: adversarial `power_cut_reordered` during active
/// concurrent writes + `clear_idle`. Selectively persists newer un-flushed
/// `ack_seq` sectors while dropping older ones, directly hunting flush-watermark
/// and intent-before-data ordering bugs under the full block-contract oracle.
fn chaos_reordered_cache_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    h.summary.reordered_cache_cuts += 1;
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(
        h.seed,
        h.epoch,
        &h.geo,
        &h.rig.core,
        cfg.lanes_per_epoch,
    ));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(h.seed, &format!("chaos-reord-ci-{phase_no}")),
        ci_counters.clone(),
    );

    let cut = crng.random_range(15..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_checked(h, "chaos_reordered_cache")?;
    let events: Vec<Ev> = events.borrow().clone();

    let mut cut_rng = substream(h.seed, &format!("chaos-reord-cut-{phase_no}"));
    for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
        d.power_cut_reordered(&mut cut_rng);
    }
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let seed = h.seed;
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "reordered-cache reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "reordered-cache recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let committed_set = committed(&events, &lanes);
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("reordered-cache read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "reordered-cache post-recovery reads",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "reordered-cache committed lane {k} lost (vdev {}, off {})",
                l.vdev,
                l.off
            );
        } else {
            let au = h.rig.data[l.vdev].atomic_unit() as usize;
            for (s, sector) in got.chunks(au).enumerate() {
                let want_new = &l.payload[s * au..s * au + sector.len()];
                let want_old = &baseline[s * au..s * au + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "reordered-cache lane {k} sector {s} holds a third value"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "reordered-cache settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("reordered-cache post-recovery audit")
}

/// Chaos scenario 4: `PhantomWrite` and `MisdirectedWrite` blast-radius
/// verification.
///
/// 1. Parity-side `PhantomWrite` or `MisdirectedWrite` (armed after priming
///    the target region's intent bit so the fault hits parity data, not the
///    intent log) MUST be detected and healed by `scrub` with zero data-disk
///    modification.
/// 2. Data-side `PhantomWrite` MUST be adopted cleanly into parity by `scrub`
///    without panicking, leaking stripe locks, or corrupting unrelated stripes.
fn chaos_phantom_misdirected_scenario(
    h: &mut Harness,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let mut prng = substream(seed, &format!("chaos-pm-{phase_no}"));

    // --- Part 1: parity-side PhantomWrite or MisdirectedWrite ---
    let j = prng.random_range(0..h.rig.parity.len());
    let v = prng.random_range(0..h.geo.data_lens.len());
    let align = h.rig.core.vdev_io_align(v).unwrap_or(512) as u64;
    let len = align;
    let vlen = h.geo.data_lens[v];
    let n_slots = vlen / align;
    let off = prng.random_range(0..n_slots) * align;

    // Prime the region's intent bit dirty so the next write hits parity data
    // directly without an intervening intent-log write.
    let prime_pay: Vec<u8> = h.shadow[v][off as usize..off as usize + len as usize]
        .iter()
        .map(|&b| b ^ 0x33)
        .collect();
    {
        let core = h.rig.core.clone();
        let p = prime_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(v, off, &buf).await.map_err(|e| e.to_string())
            },
            "phantom/misdirected prime write",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    h.shadow[v][off as usize..off as usize + len as usize].copy_from_slice(&prime_pay);

    let use_misdirected = prng.random_bool(0.5);
    let action = if use_misdirected {
        let pc = h.rig.core.parity_cover();
        let g = h.geo.granule;
        let par_align = align.max(h.rig.parity[j].atomic_unit() as u64);
        let target_off = if pc > g {
            let cur_g = off / g;
            let ng = pc.div_ceil(g);
            let other_g = (cur_g + prng.random_range(1..ng)) % ng;
            let max_start = pc.saturating_sub(len);
            (other_g * g).min(max_start - (max_start % par_align))
        } else {
            let slots = (pc / par_align).max(1);
            let cur_s = off / par_align;
            let other_s = (cur_s + 1) % slots;
            other_s * par_align
        };
        FaultAction::MisdirectedWrite { target_off }
    } else {
        FaultAction::PhantomWrite
    };

    let before = h.rig.parity[j].fault_fires();
    h.rig.parity[j].push_fault(OpKind::Write, action);

    let pay2: Vec<u8> = prime_pay.iter().map(|&b| b ^ 0xA5).collect();
    {
        let core = h.rig.core.clone();
        let p = pay2.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(v, off, &buf).await.map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "parity phantom/misdirected write+settle",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    h.shadow[v][off as usize..off as usize + len as usize].copy_from_slice(&pay2);

    let after = h.rig.parity[j].fault_fires();
    let fired = if use_misdirected {
        let d = after.misdirected_write - before.misdirected_write;
        h.summary.misdirected_write_fires += d;
        d
    } else {
        let d = after.phantom_write - before.phantom_write;
        h.summary.phantom_write_fires += d;
        d
    };
    h.rig.parity[j].clear_faults();
    ensure!(
        h,
        fired >= 1,
        "parity phantom/misdirected fault ({action:?}) never fired"
    );

    let data_before: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let core = h.rig.core.clone();
    let report = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(16).await.map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "parity phantom/misdirected scrub",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    // F12: A MisdirectedWrite landing in a distinct granule leaves `off` stale
    // AND corrupts `target_off`, so scrub MUST repair at least 2 parity granules.
    let pc = h.rig.core.parity_cover();
    let g = h.geo.granule;
    let expected_repaired = if let FaultAction::MisdirectedWrite { target_off } = action
        && pc > g
        && (target_off / g) != (off / g)
    {
        2
    } else {
        1
    };
    ensure!(
        h,
        report.repaired_parity >= expected_repaired,
        "scrub repaired {} granules (expected >= {expected_repaired}) for parity {action:?}: {report:?}",
        report.repaired_parity
    );
    h.audit_durable("parity phantom/misdirected post-scrub audit")?;
    let data_after: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    ensure!(
        h,
        data_before == data_after,
        "scrub modified data disks while healing parity {action:?}"
    );
    h.verify_shadow("parity phantom/misdirected post-scrub shadow")?;

    // --- Part 2: data-side PhantomWrite ---
    let dv = crng.random_range(0..h.geo.data_lens.len());
    let d_align = h.rig.core.vdev_io_align(dv).unwrap_or(512) as u64;
    let d_len = d_align;
    let d_slots = h.geo.data_lens[dv] / d_align;
    let d_off = prng.random_range(0..d_slots) * d_align;
    let d_pay: Vec<u8> = h.shadow[dv][d_off as usize..d_off as usize + d_len as usize]
        .iter()
        .map(|&b| b ^ 0x5A)
        .collect();

    let d_before = h.rig.data[dv].fault_fires();
    h.rig.data[dv].push_fault(OpKind::Write, FaultAction::PhantomWrite);
    {
        let core = h.rig.core.clone();
        let p = d_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(dv, d_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "data phantom write+settle",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    let d_fired = h.rig.data[dv].fault_fires().phantom_write - d_before.phantom_write;
    h.rig.data[dv].clear_faults();
    ensure!(h, d_fired >= 1, "data-side PhantomWrite never fired");
    h.summary.phantom_write_fires += d_fired;

    // Scrub must adopt the retained old data bytes cleanly into parity without
    // panicking, leaking stripe locks, or corrupting unrelated stripes.
    let core = h.rig.core.clone();
    let report = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(16).await.map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "data phantom scrub",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    ensure!(
        h,
        report.repaired_parity >= 1,
        "scrub failed to adopt data-side PhantomWrite into parity: {report:?}"
    );
    h.audit_durable("data phantom post-scrub audit")?;
    h.verify_shadow("data phantom post-scrub shadow")?;

    // Follow-up normal write on the same stripe proves no stripe lock leaked.
    {
        let core = h.rig.core.clone();
        let p = d_pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(dv, d_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "data phantom post-scrub lock-leak probe",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    h.shadow[dv][d_off as usize..d_off as usize + d_len as usize].copy_from_slice(&d_pay);
    h.audit_durable("data phantom post-probe audit")?;
    h.summary.phantom_misdirected_scrubs += 1;
    Ok(())
}

/// Queue a deterministic `MarkovFaultModel` transient error storm on `dev`,
/// guaranteeing at least 1 and at most 6 transient faults are armed so both
/// liveness and progress are ensured.
fn arm_markov_transient_storm(dev: &SimDev, op: OpKind, rng: &mut ChaCha8Rng) -> usize {
    let mut model = MarkovFaultModel::new();
    let mut pushed = 0usize;
    for _ in 0..16 {
        if let Some(act) = model.next_fault(rng, false) {
            dev.push_fault(op, act);
            pushed += 1;
            if pushed >= 6 {
                break;
            }
        }
    }
    if pushed == 0 {
        for _ in 0..64 {
            if let Some(act) = model.next_fault(rng, false) {
                dev.push_fault(op, act);
                pushed += 1;
                break;
            }
        }
    }
    if pushed == 0 {
        dev.push_fault(op, FaultAction::ErrIo { transient: true });
        pushed = 1;
    }
    pushed
}

/// Plan deliberately overlapping wide lanes spanning `1..=2.5` granules (when
/// disk size permits), aligned to each vdev's `vdev_io_align`.
fn plan_overlapping_wide_lanes(
    seed: u64,
    label: &str,
    geo: &Geometry,
    core: &ArrayCore<SimDev>,
    exclude_vdev: Option<usize>,
    count: usize,
) -> Vec<Lane> {
    let mut rng = substream(seed, label);
    let eligible: Vec<usize> = (0..geo.data_lens.len())
        .filter(|&v| exclude_vdev != Some(v))
        .collect();
    if eligible.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Lane> = Vec::with_capacity(count);
    for k in 0..count {
        // Cluster pairs of writes onto the same vdev/stripe to force overlap.
        let vdev = if k > 0 && k % 2 == 1 {
            out[k - 1].vdev
        } else {
            *eligible.choose(&mut rng).unwrap()
        };
        let vlen = geo.data_lens[vdev];
        let align = core.vdev_io_align(vdev).unwrap_or(512) as u64;
        let lo = geo.granule.min(vlen);
        let hi = (geo.granule * 5 / 2).min(vlen);
        let size = if hi > lo {
            ((rng.random_range(lo..=hi) / align) * align).max(align)
        } else {
            ((lo / align) * align).max(align)
        }
        .min(vlen);
        let max_off = vlen - size;
        let off = if k > 0 && k % 2 == 1 && out[k - 1].vdev == vdev && max_off > 0 {
            // Overlap the previous lane by shifting by +/- align..granule.
            let prev = out[k - 1].off;
            let shift = rng.random_range(0..=(geo.granule / align)) * align;
            let cand = if prev + shift <= max_off {
                prev + shift
            } else {
                prev.saturating_sub(shift).min(max_off)
            };
            (cand / align) * align
        } else if max_off == 0 {
            0
        } else {
            rng.random_range(0..=(max_off / align)) * align
        };
        let mut prng = substream(seed, &format!("{label}-pay-{k}"));
        let payload: Vec<u8> = (0..size as usize).map(|_| prng.random()).collect();
        out.push(Lane { vdev, off, payload });
    }
    out
}

/// Build per-vdev, per-atomic-unit legal sector candidate sets for overlapping
/// concurrent writes (baseline plus every lane touching that sector).
fn build_legal_sector_sets(h: &Harness, lanes: &[Lane]) -> Vec<Vec<Vec<Vec<u8>>>> {
    let mut legal: Vec<Vec<Vec<Vec<u8>>>> = h
        .geo
        .data_lens
        .iter()
        .enumerate()
        .map(|(v, &vlen)| {
            let au = h.rig.data[v].atomic_unit() as usize;
            let n_sec = vlen as usize / au;
            (0..n_sec)
                .map(|s| vec![h.shadow[v][s * au..(s + 1) * au].to_vec()])
                .collect()
        })
        .collect();
    for l in lanes {
        let au = h.rig.data[l.vdev].atomic_unit() as usize;
        let start = l.off as usize / au;
        let count = l.payload.len() / au;
        for i in 0..count {
            let slice = l.payload[i * au..(i + 1) * au].to_vec();
            let cands = &mut legal[l.vdev][start + i];
            if !cands.contains(&slice) {
                cands.push(slice);
            }
        }
    }
    legal
}

/// Verify every vdev in `check_vdevs` against `legal` sector-by-sector and
/// adopt the recovered bytes into `h.shadow`.
fn verify_and_adopt_legal(
    h: &mut Harness,
    check_vdevs: &[usize],
    legal: &[Vec<Vec<Vec<u8>>>],
    what: &str,
) -> Result<(), Failure> {
    let seed = h.seed;
    let core = h.rig.core.clone();
    let lens = h.geo.data_lens.clone();
    let granule = h.geo.granule;
    let vdevs = check_vdevs.to_vec();
    let what_owned = what.to_string();
    let images: Vec<(usize, Vec<u8>)> = h
        .drive(
            async move {
                let mut out = Vec::with_capacity(vdevs.len());
                for v in vdevs {
                    let vlen = lens[v];
                    let mut img = Vec::with_capacity(vlen as usize);
                    let mut off = 0u64;
                    while off < vlen {
                        let chunk = granule.min(vlen - off) as usize;
                        let mut buf = AlignedBuf::new(chunk);
                        core.read(v, off, &mut buf)
                            .await
                            .map_err(|e| format!("{what_owned} read vdev {v} off {off}: {e}"))?;
                        img.extend_from_slice(buf.as_slice());
                        off += chunk as u64;
                    }
                    out.push((v, img));
                }
                Ok::<_, String>(out)
            },
            what,
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    for (v, img) in images {
        let au = h.rig.data[v].atomic_unit() as usize;
        for (s, sector) in img.chunks(au).enumerate() {
            ensure!(
                h,
                legal[v][s].iter().any(|c| c.as_slice() == sector),
                "{what}: vdev {v} sector {s} holds a third value outside legal candidate set"
            );
        }
        h.shadow[v] = img;
    }
    Ok(())
}

/// Chaos scenario 5: asymmetric extreme stragglers (`DelaySteps(40..=100)`) +
/// overlapping wide lanes + `clear_idle` + concurrent `scrub` (Stage 1) +
/// degraded `degraded_read` (Stage 2) + `MarkovFaultModel` bursty transient
/// `EAGAIN` storms.
fn chaos_straggler_markov_scenario(
    h: &mut Harness,
    cfg: &FuzzConfig,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let mut sm_rng = substream(seed, &format!("chaos-sm-{phase_no}"));

    // --- Stage 1: all-healthy straggler + Markov storm + overlapping wide
    // lanes + clear_idle + concurrent scrub -> power cut -> recover ---
    h.epoch += 1;
    let n_lanes = (cfg.lanes_per_epoch as usize).clamp(6, 12);
    let lanes = Rc::new(plan_overlapping_wide_lanes(
        seed,
        &format!("chaos-sm1-lanes-{phase_no}"),
        &h.geo,
        &h.rig.core,
        None,
        n_lanes,
    ));
    let legal = build_legal_sector_sets(h, &lanes);

    let before_fires: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    let slow_par = sm_rng.random_range(0..h.rig.parity.len());
    let extreme_delay = sm_rng.random_range(40..=100u32);
    h.rig.parity[slow_par].set_fault_all(OpKind::Write, FaultAction::DelaySteps(extreme_delay));

    let storm_is_par = h.rig.parity.len() > 1 && sm_rng.random_bool(0.5);
    let storm_op = if sm_rng.random_bool(0.7) {
        OpKind::Write
    } else {
        OpKind::Read
    };
    if storm_is_par {
        let pj = (slow_par + 1) % h.rig.parity.len();
        arm_markov_transient_storm(&h.rig.parity[pj], storm_op, &mut sm_rng);
    } else {
        let di = sm_rng.random_range(0..h.rig.data.len());
        arm_markov_transient_storm(&h.rig.data[di], storm_op, &mut sm_rng);
    }

    let write_err1: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    for t in 0..3usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let werr = write_err1.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                // F12: Never ignore dropped/fatal writes. Retry transient errors
                // across the Markov burst (<= 6 faults per disk); fail on fatal
                // error or exhausted retries.
                let mut ok = false;
                let mut last_err = None;
                for _ in 0..16 {
                    match core.write(l.vdev, l.off, &buf).await {
                        Ok(()) => {
                            ok = true;
                            break;
                        }
                        Err(e) if matches!(e, ArrayError::Dev(de) if !de.is_fatal()) => {
                            last_err = Some(e.to_string());
                            yield_now().await;
                        }
                        Err(e) => {
                            *werr.borrow_mut() = Some(format!(
                                "straggler-markov stage1 fatal write error vdev {} off {}: {e}",
                                l.vdev, l.off
                            ));
                            return;
                        }
                    }
                }
                if !ok {
                    *werr.borrow_mut() = Some(format!(
                        "straggler-markov stage1 write exhausted retries vdev {} off {}: {:?}",
                        l.vdev, l.off, last_err
                    ));
                    return;
                }
                if k % 2 == 1 {
                    let _ = core.flush(l.vdev).await;
                }
                k += 3;
            }
        });
    }
    let ci_counters = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(seed, &format!("chaos-sm1-ci-{phase_no}")),
        ci_counters.clone(),
    );
    {
        let core = h.rig.core.clone();
        h.exe.spawn(async move {
            for _ in 0..6 {
                match core.scrub_step(2).await {
                    Ok(r) if r.progress.done => break,
                    Ok(_) | Err(_) => yield_now().await,
                }
            }
        });
    }

    let cut = crng.random_range(120..1200u64);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    ci_counters.fold_into_allowing_io_err(h, "straggler-markov stage1")?;
    if let Some(context) = write_err1.borrow_mut().take() {
        return Err(Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        });
    }
    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    if sm_rng.random_bool(0.5) {
        for d in h.rig.data.iter().chain(&h.rig.parity).chain(&h.rig.intents) {
            d.power_cut_reordered(&mut sm_rng);
        }
        h.summary.reordered_cache_cuts += 1;
    } else {
        testkit::power_cut_all(&h.rig);
    }
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "straggler-markov stage1 reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "straggler-markov stage1 recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let all_vdevs: Vec<usize> = (0..h.geo.data_lens.len()).collect();
    verify_and_adopt_legal(h, &all_vdevs, &legal, "straggler-markov stage1 oracle")?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "straggler-markov stage1 settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("straggler-markov stage1 audit")?;

    // --- Stage 2: degraded straggler + Markov storm + overlapping wide lanes
    // + racing degraded_read + clear_idle ---
    let d_victim = sm_rng.random_range(0..h.geo.data_lens.len());
    let victim_ref = DiskRef::Data(d_victim as u32);
    h.rig.core.fail_disk(victim_ref);

    let before_fires2: Vec<_> = h
        .rig
        .data
        .iter()
        .chain(&h.rig.parity)
        .map(|d| d.fault_fires())
        .collect();

    let slow_delay2 = sm_rng.random_range(40..=100u32);
    h.rig.parity[0].set_fault_all(OpKind::Read, FaultAction::DelaySteps(slow_delay2));
    arm_markov_transient_storm(&h.rig.parity[0], OpKind::Write, &mut sm_rng);
    if h.rig.data.len() > 1 {
        let surv = (d_victim + 1) % h.rig.data.len();
        arm_markov_transient_storm(&h.rig.data[surv], OpKind::Read, &mut sm_rng);
    }

    let lanes2 = Rc::new(plan_overlapping_wide_lanes(
        seed,
        &format!("chaos-sm2-lanes-{phase_no}"),
        &h.geo,
        &h.rig.core,
        Some(d_victim),
        6,
    ));
    let legal2 = build_legal_sector_sets(h, &lanes2);

    let write_err2: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes2 = lanes2.clone();
        let werr = write_err2.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes2.len() {
                let l = &lanes2[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                // F12: Never ignore dropped/fatal writes.
                let mut ok = false;
                let mut last_err = None;
                for _ in 0..16 {
                    match core.write(l.vdev, l.off, &buf).await {
                        Ok(()) => {
                            ok = true;
                            break;
                        }
                        Err(e) if matches!(e, ArrayError::Dev(de) if !de.is_fatal()) => {
                            last_err = Some(e.to_string());
                            yield_now().await;
                        }
                        Err(e) => {
                            *werr.borrow_mut() = Some(format!(
                                "straggler-markov stage2 fatal write error vdev {} off {}: {e}",
                                l.vdev, l.off
                            ));
                            return;
                        }
                    }
                }
                if !ok {
                    *werr.borrow_mut() = Some(format!(
                        "straggler-markov stage2 write exhausted retries vdev {} off {}: {:?}",
                        l.vdev, l.off, last_err
                    ));
                    return;
                }
                k += 2;
            }
        });
    }

    let degraded_reads = Rc::new(RefCell::new(0u64));
    let read_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    {
        let core = h.rig.core.clone();
        let vlen = h.geo.data_lens[d_victim];
        let granule = h.geo.granule;
        let vgran = h.granules(vlen);
        let victim_shadow = h.shadow[d_victim].clone();
        let (dr, rerr) = (degraded_reads.clone(), read_err.clone());
        h.exe.spawn(async move {
            for gi in 0..vgran.min(4) {
                let off = gi * granule;
                let len = granule.min(vlen - off) as usize;
                let mut buf = AlignedBuf::new(len);
                let mut succeeded = false;
                for _ in 0..24 {
                    match core.read(d_victim, off, &mut buf).await {
                        Ok(()) => {
                            if buf.as_slice() != &victim_shadow[off as usize..off as usize + len] {
                                *rerr.borrow_mut() = Some(format!(
                                    "straggler-markov degraded read vdev {d_victim} off {off} \
                                     diverged from frozen shadow"
                                ));
                                return;
                            }
                            *dr.borrow_mut() += 1;
                            succeeded = true;
                            break;
                        }
                        Err(_) => yield_now().await,
                    }
                }
                if !succeeded {
                    *rerr.borrow_mut() = Some(format!(
                        "straggler-markov degraded read vdev {d_victim} off {off} exhausted retries"
                    ));
                    return;
                }
            }
        });
    }

    let ci_counters2 = ClearIdleCounters::default();
    spawn_clear_idle_task(
        &mut h.exe,
        h.rig.core.clone(),
        substream(seed, &format!("chaos-sm2-ci-{phase_no}")),
        ci_counters2.clone(),
    );

    let out = h.exe.run_until(|| false, 10_000_000);
    ensure!(
        h,
        matches!(out, RunOutcome::Stalled),
        "straggler-markov stage2 stalled/budget ({out:?})"
    );
    ci_counters2.fold_into_allowing_io_err(h, "straggler-markov stage2")?;
    if let Some(context) = write_err2.borrow_mut().take() {
        return Err(Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        });
    }
    h.summary.degraded_reads_raced += *degraded_reads.borrow();
    if let Some(context) = read_err.borrow_mut().take() {
        return Err(Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        });
    }
    for (d, before) in h.rig.data.iter().chain(&h.rig.parity).zip(before_fires2) {
        let after = d.fault_fires();
        h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
        h.summary.delay_fires += after.delay - before.delay;
        d.clear_faults();
    }

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "straggler-markov stage2 reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    h.rig.core.fail_disk_for_recovery(victim_ref);
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "straggler-markov stage2 recover",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let survivors: Vec<usize> = (0..h.geo.data_lens.len())
        .filter(|&v| v != d_victim)
        .collect();
    verify_and_adopt_legal(h, &survivors, &legal2, "straggler-markov stage2 oracle")?;
    h.verify_shadow("straggler-markov stage2 degraded shadow")?;

    replace_and_rebuild_victim(h, victim_ref, &format!("chaos-sm-spare-{phase_no}"), None)?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "straggler-markov stage2 settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("straggler-markov stage2 audit")?;

    h.summary.extreme_straggler_runs += 1;
    h.summary.overlapping_lane_runs += 1;
    h.summary.markov_storms += 1;
    Ok(())
}

/// Chaos scenario 6: multi-step chained failure cascade:
/// `fail(d0) -> replace(d0, s1) -> fail(p0) mid-rebuild (when P >= 2) ->
/// power_cut -> degraded start (d0 Absent + dead p0 Failed) -> replace(d0, s2)
/// -> fail spare s2 mid-rebuild -> replace(d0, s3) -> rebuild -> replace p0 ->
/// scrub -> full shadow & parity oracle`.
fn chaos_chained_cascade_scenario(
    h: &mut Harness,
    phase_no: u32,
    crng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let d0_idx = crng.random_range(0..n_data);
    let d0 = DiskRef::Data(d0_idx as u32);
    let fail_p0 = n_par >= 2;
    let p0 = DiskRef::Parity(0);

    // 1. fail(d0)
    h.rig.data[d0_idx].kill();
    h.rig.core.fail_disk(d0);

    // 2. replace(d0, s1) and partially rebuild
    let s1 = SimDev::with_atomic_unit(
        h.geo.data_lens[d0_idx],
        h.geo.data_au[d0_idx],
        substream(seed, &format!("cascade-{phase_no}-s1")),
    );
    h.rig
        .core
        .replace_disk(d0, s1.clone(), None)
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed,
            context: format!("cascade replace s1: {e}"),
        })?;
    h.rig.data[d0_idx] = s1;

    let core = h.rig.core.clone();
    let _ = h
        .drive(
            async move { core.rebuild_step(1).await.map_err(|e| e.to_string()) },
            "cascade s1 partial rebuild",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;

    // 3. fail(p0) mid-rebuild (when P >= 2), plus a flushed surviving write so
    //    degraded-start recovery has genuine dirty work.
    if fail_p0 {
        h.rig.parity[0].kill();
        h.rig.core.fail_disk(p0);
    }
    if n_data >= 2 {
        let d_live = (d0_idx + 1) % n_data;
        let align = h.rig.core.vdev_io_align(d_live).unwrap_or(512) as u64;
        let len = align.min(h.geo.data_lens[d_live]) as usize;
        let pay: Vec<u8> = h.shadow[d_live][..len].iter().map(|&b| b ^ 0x6C).collect();
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(d_live, 0, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.flush(d_live).await.map_err(|e| e.to_string())
            },
            "cascade surviving write+flush",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
        h.shadow[d_live][..len].copy_from_slice(&pay);
    }

    // 4. power_cut -> degraded start (d0 Absent because s1 was only partially
    //    rebuilt; p0 Failed with `None` intent because p0 is physically dead).
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    let failed_par: Vec<usize> = if fail_p0 { vec![0] } else { Vec::new() };
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let fp = failed_par.clone();
    let rig = h
        .drive(
            async move { reopen_rig_degraded(&g, data, parity, intents, &fp).await },
            "cascade degraded reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    h.rig.core.mark_absent(d0);

    let core = h.rig.core.clone();
    let rec = h
        .drive(
            async move { core.recover().await.map_err(|e| e.to_string()) },
            "cascade degraded recover",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    ensure!(
        h,
        rec.unrecoverable_granules == 0,
        "cascade degraded recovery reported unrecoverable granules: {rec:?}"
    );
    h.verify_shadow("cascade degraded-start read-back")?;

    // 5. replace(d0, s2) -> partial rebuild -> fail spare s2 mid-rebuild!
    let s2 = SimDev::with_atomic_unit(
        h.geo.data_lens[d0_idx],
        h.geo.data_au[d0_idx],
        substream(seed, &format!("cascade-{phase_no}-s2")),
    );
    h.rig
        .core
        .replace_disk(d0, s2.clone(), None)
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed,
            context: format!("cascade replace s2: {e}"),
        })?;
    h.rig.data[d0_idx] = s2;

    let core = h.rig.core.clone();
    let step2 = h
        .drive(
            async move { core.rebuild_step(1).await.map_err(|e| e.to_string()) },
            "cascade s2 partial rebuild",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig.data[d0_idx].kill();
    h.rig.core.fail_disk(d0);
    if !step2.progress.done {
        let core = h.rig.core.clone();
        let aborted = h.drive(
            async move {
                for _ in 0..8 {
                    match core.rebuild_step(4).await {
                        Ok(p) if p.progress.done => return false,
                        Ok(_) => {}
                        Err(_) => return true,
                    }
                }
                false
            },
            "cascade s2 fail-spare abort check",
        )?;
        ensure!(
            h,
            aborted,
            "cascade failing spare s2 mid-rebuild did not abort rebuild_step"
        );
        ensure!(
            h,
            h.rig.core.health().contains(&(d0, DiskHealth::Failed)),
            "cascade failed spare s2 was promoted away from Failed"
        );
    }

    // 6. replace(d0, s3) -> rebuild to completion (still with p0 failed if P>=2)
    replace_and_rebuild_victim(h, d0, &format!("cascade-{phase_no}-s3"), None)?;

    // 7. replace(p0, sp) -> rebuild p0 to completion
    if fail_p0 {
        replace_and_rebuild_victim(h, p0, &format!("cascade-{phase_no}-p0"), Some(0))?;
    }

    // 8. settle -> scrub (must report 0 repairs) -> full oracle
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "cascade final settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    let core = h.rig.core.clone();
    let scrub = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(16).await.map_err(|e| e.to_string())?;
                    if r.progress.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "cascade final scrub",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    ensure!(
        h,
        scrub.repaired_parity == 0,
        "cascade final scrub found unexpected parity inconsistency: {scrub:?}"
    );
    h.verify_shadow("cascade final read-back")?;
    h.audit_durable("cascade final audit")?;
    h.summary.chained_cascades += 1;
    Ok(())
}

/// Dynamic offline topology mutation phase: simulates real pool topology edits
/// without losing `shadow` (`add_data_disk` including raising `pcover`,
/// `remove_data_disk`, `remove_parity_disk` `P=3->2->1` with all-dirty resync
/// and post-removal degraded-read shadow check, `add_parity_disk`, and
/// `replace_with_larger_spare` clamped to original usable length).
fn topology_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.topology_phases += 1;
    let topo_no = h.summary.topology_phases;
    let seed = h.seed;
    let mut trng = substream(seed, &format!("topo-{topo_no}"));

    // Clean offline stop before topology mutation.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-topology settle",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("pre-topology audit")?;

    let n_data = h.geo.data_lens.len();
    let n_par = h.geo.n_parity;
    let mut op = trng.random_range(0..5u32);
    if op == 0 && n_data >= 14 {
        op = 1;
    } else if op == 1 && n_data <= 1 {
        op = 0;
    } else if op == 2 && n_par <= 1 {
        op = 3;
    } else if op == 3 && n_par >= 3 {
        op = 2;
    }

    match op {
        0 => topo_add_data_disk(h, cfg, topo_no, &mut trng),
        1 => topo_remove_data_disk(h, &mut trng),
        2 => topo_remove_parity_disk(h, &mut trng),
        3 => topo_add_parity_disk(h, cfg, topo_no, &mut trng),
        _ => topo_replace_with_larger_spare(h, topo_no, &mut trng),
    }
}

fn topo_add_data_disk(
    h: &mut Harness,
    cfg: &FuzzConfig,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let old_pcover = h.pcover();
    let pool_au = h
        .geo
        .data_au
        .iter()
        .chain(&h.geo.parity_au)
        .copied()
        .max()
        .unwrap_or(512);
    // Match production `add_data_disks_with_options`: new disks must have logical
    // sector size <= persisted pool `io_align`.
    let new_au = if cfg.shapes && pool_au >= 4096 && trng.random_bool(0.5) {
        4096u32
    } else {
        512u32
    };
    let align = pool_au as u64;
    let raise_pcover = trng.random_bool(0.65);
    let new_len = if raise_pcover {
        let extra_g = if old_pcover >= 12 * h.geo.granule {
            1u64
        } else {
            trng.random_range(1..=2u64)
        };
        ferraid_core::layout::align_up(old_pcover, align) + extra_g * h.geo.granule
    } else {
        let gc = trng.random_range(1..=3u64);
        ((gc * h.geo.granule) / align) * align
    };

    let new_dev = SimDev::with_atomic_unit(
        new_len,
        new_au,
        substream(seed, &format!("topo-add-d-{topo_no}")),
    );
    let new_idx = h.rig.data.len();
    h.rig.data.push(new_dev);
    h.geo.data_lens.push(new_len);
    h.geo.data_au.push(new_au);
    h.shadow.push(vec![0u8; new_len as usize]);

    let new_pcover = h.pcover();
    if new_pcover > old_pcover {
        h.summary.topo_pcover_grew += 1;
        let needed = h.geo.parity_dev_len(new_pcover);
        let needed_intent = h.geo.intent_dev_len(new_pcover);
        for (j, pdev) in h.rig.parity.iter_mut().enumerate() {
            if pdev.len_bytes() < needed {
                *pdev = SimDev::with_atomic_unit(
                    needed,
                    h.geo.parity_au[j],
                    substream(seed, &format!("topo-grow-p-{topo_no}-{j}")),
                );
            }
        }
        for (j, idev) in h.rig.intents.iter_mut().enumerate() {
            if idev.len_bytes() < needed_intent {
                *idev = SimDev::new(
                    needed_intent,
                    substream(seed, &format!("topo-grow-i-{topo_no}-{j}")),
                );
            }
        }
    }

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo add_data reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo add_data resync",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    // Write into the newly added data disk (past old_pcover if pcover grew!).
    let w_align = h.rig.core.vdev_io_align(new_idx).unwrap_or(512) as u64;
    let w_off = if new_pcover > old_pcover {
        old_pcover
    } else {
        0
    };
    let w_len = w_align.min(new_len - w_off) as usize;
    let pay: Vec<u8> = (0..w_len).map(|_| trng.random()).collect();
    {
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(new_idx, w_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo add_data probe write",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    h.shadow[new_idx][w_off as usize..w_off as usize + w_len].copy_from_slice(&pay);
    h.verify_shadow("topo add_data shadow")?;
    h.audit_durable("topo add_data audit")?;
    h.summary.topo_add_data += 1;
    Ok(())
}

fn topo_remove_data_disk(h: &mut Harness, trng: &mut ChaCha8Rng) -> Result<(), Failure> {
    let seed = h.seed;
    let rm = trng.random_range(0..h.geo.data_lens.len());
    h.rig.data.remove(rm);
    h.geo.data_lens.remove(rm);
    h.geo.data_au.remove(rm);
    h.shadow.remove(rm);

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo remove_data reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo remove_data resync",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;

    h.verify_shadow("topo remove_data shadow")?;
    h.audit_durable("topo remove_data audit")?;
    h.summary.topo_remove_data += 1;
    Ok(())
}

fn topo_remove_parity_disk(h: &mut Harness, trng: &mut ChaCha8Rng) -> Result<(), Failure> {
    let seed = h.seed;
    // When P >= 3, step down all the way P -> ... -> 1 (~60% of the time) to
    // exercise `P=3->2->1` (and RS->XOR) transitions with resync + degraded
    // read verification at every step.
    let steps = if h.geo.n_parity >= 3 && trng.random_bool(0.6) {
        h.geo.n_parity - 1
    } else {
        1
    };

    for _ in 0..steps {
        let rm_p = trng.random_range(0..h.rig.parity.len());
        h.rig.parity.remove(rm_p);
        h.rig.intents.remove(rm_p);
        h.geo.parity_au.remove(rm_p);
        h.geo.n_parity -= 1;

        let (data, parity, intents) = (
            h.rig.data.clone(),
            h.rig.parity.clone(),
            h.rig.intents.clone(),
        );
        let g = h.geo.clone();
        let rig = h
            .drive(
                async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
                "topo remove_parity reopen",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        h.rig = rig;
        let core = h.rig.core.clone();
        h.drive(
            async move {
                core.recover().await.map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo remove_parity resync",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
        h.audit_durable("topo remove_parity audit")?;

        // Post-removal degraded-read shadow check: fail one data disk so
        // reconstruction MUST succeed using only the remaining parity disks.
        let d_chk = trng.random_range(0..h.geo.data_lens.len());
        h.rig.core.fail_disk(DiskRef::Data(d_chk as u32));
        h.verify_shadow("topo remove_parity degraded read-back")?;

        // Clean reopen resets the simulated administrative Failed flag.
        let (data, parity, intents) = (
            h.rig.data.clone(),
            h.rig.parity.clone(),
            h.rig.intents.clone(),
        );
        let g = h.geo.clone();
        let rig = h
            .drive(
                async move { reopen_rig(&g, data, parity, intents).await },
                "topo remove_parity clean reopen",
            )?
            .map_err(|context| Failure {
                suite: "array",
                profile: None,
                seed,
                context,
            })?;
        h.rig = rig;
    }

    h.summary.topo_remove_parity += 1;
    Ok(())
}

fn topo_add_parity_disk(
    h: &mut Harness,
    cfg: &FuzzConfig,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let can_4k = cfg.shapes && h.geo.data_lens.iter().all(|l| l.is_multiple_of(4096));
    let new_pau = if can_4k && trng.random_bool(0.5) {
        4096u32
    } else {
        512u32
    };
    let plen = h.geo.parity_dev_len(h.pcover());
    let new_p = SimDev::with_atomic_unit(
        plen,
        new_pau,
        substream(seed, &format!("topo-add-p-{topo_no}")),
    );
    let ilen = h.geo.intent_dev_len(h.pcover());
    let new_i = SimDev::new(ilen, substream(seed, &format!("topo-add-i-{topo_no}")));
    h.rig.parity.push(new_p);
    h.rig.intents.push(new_i);
    h.geo.parity_au.push(new_pau);
    h.geo.n_parity += 1;

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo add_parity reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo add_parity resync",
    )?
    .map_err(|context| Failure {
        suite: "array",
        profile: None,
        seed,
        context,
    })?;
    h.audit_durable("topo add_parity audit")?;

    // Fail Data(0) plus all OLD parity disks so reconstruction MUST rely on
    // the newly added parity disk!
    h.rig.core.fail_disk(DiskRef::Data(0));
    for old_j in 0..(h.geo.n_parity - 1) {
        h.rig.core.fail_disk(DiskRef::Parity(old_j));
    }
    h.verify_shadow("topo add_parity degraded check")?;

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "topo add_parity clean reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;

    h.summary.topo_add_parity += 1;
    Ok(())
}

fn topo_replace_with_larger_spare(
    h: &mut Harness,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let i = trng.random_range(0..h.geo.data_lens.len());
    let orig_len = h.geo.data_lens[i];
    let extra = h.geo.granule * trng.random_range(1..=4u64);
    let target = DiskRef::Data(i as u32);

    h.rig.data[i].kill();
    h.rig.core.fail_disk(target);

    let spare = SimDev::with_atomic_unit(
        orig_len + extra,
        h.geo.data_au[i],
        substream(seed, &format!("topo-large-spare-{topo_no}")),
    );
    // Clamp the spare's member slice strictly to the original usable length.
    let member = spare.slice(0, orig_len).map_err(|e| Failure {
        suite: "array",
        profile: None,
        seed,
        context: format!("topo larger spare slice: {e}"),
    })?;
    h.rig
        .core
        .replace_disk(target, member, None)
        .map_err(|e| Failure {
            suite: "array",
            profile: None,
            seed,
            context: format!("topo larger spare replace: {e}"),
        })?;
    h.rig.data[i] = spare;

    let core = h.rig.core.clone();
    if core.rebuild_report().is_some() {
        h.drive(
            async move {
                loop {
                    let p = core.rebuild_step(8).await.map_err(|e| e.to_string())?;
                    if p.progress.done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "topo larger spare rebuild",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }

    // Write right up to the clamped tail boundary (`orig_len - align`) and
    // verify zero bytes ever leak past `orig_len`.
    let align = h.rig.core.vdev_io_align(i).unwrap_or(512) as u64;
    let tail_off = orig_len - align;
    let pay: Vec<u8> = (0..align as usize).map(|_| trng.random()).collect();
    {
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(i, tail_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo larger spare tail write",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    }
    h.shadow[i][tail_off as usize..orig_len as usize].copy_from_slice(&pay);

    ensure!(
        h,
        h.rig.data[i].len_bytes() == orig_len + extra,
        "larger spare lost its physical extra capacity"
    );
    let snap = h.rig.data[i].durable_snapshot();
    ensure!(
        h,
        snap[orig_len as usize..].iter().all(|&b| b == 0),
        "writes leaked past the clamped window onto the larger spare's extra tail"
    );
    h.verify_shadow("topo larger spare shadow")?;
    h.audit_durable("topo larger spare audit")?;

    // Verify reopen preserves clamping to `orig_len`.
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "topo larger spare reopen",
        )?
        .map_err(|context| Failure {
            suite: "array",
            profile: None,
            seed,
            context,
        })?;
    h.rig = rig;
    h.verify_shadow("topo larger spare post-reopen shadow")?;
    h.audit_durable("topo larger spare post-reopen audit")?;
    h.summary.topo_larger_spare += 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzz_profile_parse_display_and_default() {
        assert_eq!(FuzzProfile::default(), FuzzProfile::Standard);
        for profile in FuzzProfile::ALL {
            let s = profile.as_str();
            assert_eq!(profile.to_string(), s);
            assert_eq!(FuzzProfile::parse(s), Some(profile));
            assert_eq!(s.parse::<FuzzProfile>().unwrap(), profile);
        }
        assert_eq!(FuzzProfile::parse("unknown"), None);
        assert!("chaos".parse::<FuzzProfile>().is_err());
    }

    #[test]
    fn fuzz_config_profiles_enable_full_adversarial_surface() {
        let def = FuzzConfig::default();
        let std_cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
        assert_eq!(def.profile, Some(FuzzProfile::Standard));
        assert_eq!(def.phases, std_cfg.phases);
        assert_eq!(def.lanes_per_epoch, std_cfg.lanes_per_epoch);

        for profile in FuzzProfile::ALL {
            let cfg = FuzzConfig::from_profile(profile);
            assert_eq!(cfg.profile, Some(profile));
            assert!(cfg.adversarial, "{profile} must enable adversarial");
            assert!(cfg.chaos, "{profile} must enable chaos");
            assert!(cfg.shapes, "{profile} must enable shapes");
            assert!(cfg.external_intent, "{profile} must enable external_intent");
            assert!(cfg.epoch_fencing, "{profile} must enable epoch_fencing");
            assert!(
                cfg.reentrant_wakers,
                "{profile} must enable reentrant_wakers"
            );
        }

        let smoke = FuzzConfig::from_profile(FuzzProfile::Smoke);
        let deep = FuzzConfig::from_profile(FuzzProfile::Deep);
        assert!(smoke.phases < std_cfg.phases && std_cfg.phases < deep.phases);
        assert!(
            smoke.lanes_per_epoch < std_cfg.lanes_per_epoch
                && std_cfg.lanes_per_epoch < deep.lanes_per_epoch
        );
    }

    #[test]
    fn failure_display_emits_suite_and_profile_repro_flags() {
        let with_profile = Failure::array(0x1234, Some(FuzzProfile::Standard), "boom");
        assert_eq!(
            with_profile.repro_command(),
            "ferraid-fuzz --suite array --profile standard --seed 0x1234 --iters 1"
        );
        assert_eq!(
            with_profile.to_string(),
            "fuzz failure (repro: ferraid-fuzz --suite array --profile standard --seed 0x1234 --iters 1): boom"
        );

        let deep = Failure::config_2pc(0xCAFE, Some(FuzzProfile::Deep), "split brain");
        assert_eq!(
            deep.to_string(),
            "fuzz failure (repro: ferraid-fuzz --suite config-2pc --profile deep --seed 0xcafe --iters 1): split brain"
        );

        let no_profile = Failure::parsers(0x99, None, "panic");
        assert_eq!(
            no_profile.to_string(),
            "fuzz failure (repro: ferraid-fuzz --suite parsers --seed 0x99 --iters 1): panic"
        );
    }
}
