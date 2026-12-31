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
    /// Default thorough profile (`just sim`, canaries, CI).
    #[default]
    Standard,
    /// Deep soak profile (`just sim-deep`).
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
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self::from_profile(FuzzProfile::Standard)
    }
}

impl FuzzConfig {
    /// Build a [`FuzzConfig`] from a unified [`FuzzProfile`] tier (`F1`).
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
        }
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

    /// Copy-pasteable `ferraid-sim` CLI invocation reproducing this failure.
    pub fn repro_command(&self) -> String {
        match self.profile {
            Some(p) => format!(
                "ferraid-sim --suite {} --profile {} --seed {:#x} --iters 1",
                self.suite, p, self.seed
            ),
            None => format!(
                "ferraid-sim --suite {} --seed {:#x} --iters 1",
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

crate::define_fuzz_summary! {
    /// Aggregate coverage counters produced by [`super::fuzz_one`].
    pub struct FuzzSummary {
        pub phases: u32 => "phases",
        pub crashes: u32 => "crash phases",
        pub corruptions: u32 => "corruptions",
        pub fail_rebuilds: u32 => "fail/rebuilds",
        pub workloads: u32 => "workloads",
        pub faults: u32 => "fault phases",
        /// Degraded-window crash phases run (member failed, IO continuing on the
        /// survivors, then a power cut; re-failed before recovery on reopen).
        pub degraded_crashes: u32 => "degraded crashes",
        /// Combined chaos phases run.
        pub chaos_phases: u32 => "chaos phases",
        /// Offline dynamic topology mutation phases run.
        pub topology_phases: u32 => "topology phases",
        @section "liveness" {
            /// Times a transient-EIO fault actually fired on the victim disk.
            pub transient_eio_fires: u64 => "transient-eio",
            /// Times a fatal-EIO fault actually fired.
            pub fatal_eio_fires: u64 => "fatal-eio",
            /// Times a `DropWrite` (lying cache) fault actually fired.
            pub drop_write_fires: u64 => "drop-write",
            /// Times a `DelaySteps` fault actually fired.
            pub delay_fires: u64 => "delay",
            /// Times `FaultAction::PhantomWrite` actually fired.
            pub phantom_write_fires: u64 => "phantom-write",
            /// Times `FaultAction::MisdirectedWrite` actually fired.
            pub misdirected_write_fires: u64 => "misdirected-write",
            /// Crash workloads that demoted the committed-set oracle (DropWrite phases).
            pub demote_committed: u32 => "demote-committed",
            /// Crash workloads whose committed set was non-empty (the exact-read-back
            /// half of the oracle actually judged something).
            pub committed_nonempty: u32 => "committed-nonempty",
            /// Crash workloads where the power cut landed while writer ops were still
            /// in flight (a genuine mid-flight crash, not a post-quiesce one).
            pub cut_in_flight: u32 => "cut-in-flight",
            /// Workload phases that ran a full scrub concurrently with the writer
            /// lanes (the seeded ~25% sub-branch) to completion.
            pub workload_scrubs: u32 => "workload-scrubs",
            /// Degraded reads of a failed DATA member issued — and shadow-verified —
            /// concurrently with the surviving writers inside degraded_crash phases
            /// (reconstruct-under-the-stripe-lock racing live RMW).
            pub degraded_reads_raced: u64 => "degraded-reads-raced",
            /// `clear_idle` invocations that completed cleanly across crash,
            /// degraded-crash, fail/rebuild, and chaos phases.
            pub clear_idle_runs: u64 => "clear-idle-runs",
            /// Dirty regions actually cleared by `clear_idle` (proves dwell elapsed
            /// and dirty bits cleared before cuts — underpins `canary-clear-idle-no-flush`).
            pub clear_idle_cleared: u64 => "clear-idle-cleared",
            /// `clear_idle` invocations run with `dwell == 0`.
            pub clear_idle_zero_dwell: u64 => "clear-idle-dwell=0",
            /// Degraded-crash phases marking at least one data victim `Absent`
            /// (corrupting the stand-in before recovery to force reconstruction).
            pub absent_degraded_crashes: u32 => "absent",
            /// Degraded-crash phases with `2..=P` simultaneous victims on `P >= 2`.
            pub multi_victim_degraded_crashes: u32 => "multi-victim",
            /// Present-`Failed` data victims armed with a fatal read EIO during
            /// degraded recovery (proves fallback to reconstruction).
            pub failed_data_eio_recoveries: u32 => "failed-data-eio",
            /// Beyond-tolerance (`> P` missing) scratch recovery checks completed with
            /// `unrecoverable_bytes > 0` without wedging.
            pub beyond_tolerance_recoveries: u32 => "beyond-tolerance",
        }
        @section "verify & cancel & checkpoint" {
            /// Read-only `verify_step` sweeps completed (clean concurrent and post-corruption).
            pub verify_runs: u32 => "verify_runs",
            /// Read-only `verify_step` sweeps after silent parity corruption confirming
            /// `mismatched_bytes > 0` and zero writes to any disk.
            pub verify_corrupt_runs: u32 => "verify_corrupt",
            /// Cooperative mid-sweep cancellations (`cancel_verify`, `cancel_scrub`,
            /// `cancel_rebuild`) verified free of `RangeLockTable` stripe-lock leaks.
            pub cancelled_jobs: u32 => "cancelled_jobs",
            /// Mid-sweep `cancel_verify` runs alongside active writers.
            pub cancel_verify_runs: u32 => "cancel_verify",
            /// Mid-sweep `cancel_scrub` runs alongside active writers.
            pub cancel_scrub_runs: u32 => "cancel_scrub",
            /// Mid-sweep `cancel_rebuild` runs alongside active writers.
            pub cancel_rebuild_runs: u32 => "cancel_rebuild",
            /// Multi-crash `cursor_bytes` checkpointed rebuild resumes (`replace_data_disk_at_cursor` / `replace_parity_disk_at_cursor`).
            pub multi_crash_checkpoint_resumes: u32 => "multi_crash_checkpoint_resumes",
        }
        @section "chaos & shapes" {
            /// Adversarial `power_cut_reordered` chaos scenarios completed.
            pub reordered_cache_cuts: u32 => "reordered-cuts",
            /// Phantom/misdirected blast-radius scrub verification scenarios completed.
            pub phantom_misdirected_scrubs: u32 => "phantom/misdirected-scrubs",
            /// `MarkovFaultModel` transient error storm runs completed.
            pub markov_storms: u32 => "markov-storms",
            /// Asymmetric extreme straggler (`DelaySteps(40..=100)`) runs completed.
            pub extreme_straggler_runs: u32 => "extreme-stragglers",
            /// Concurrent overlapping wide-lane runs completed.
            pub overlapping_lane_runs: u32 => "overlapping-lanes",
            /// Multi-step chained failure cascades completed.
            pub chained_cascades: u32 => "chained-cascades",
            /// Topology `add_data_disk` mutations completed.
            pub topo_add_data: u32 => "topo-add-d",
            /// Topology `add_data_disk` mutations that raised `pcover`.
            pub topo_pcover_grew: u32 => "topo-pcover-grew",
            /// Topology `remove_data_disk` mutations completed.
            pub topo_remove_data: u32 => "topo-rm-d",
            /// Topology `remove_parity_disk` mutations (with resync + degraded read) completed.
            pub topo_remove_parity: u32 => "topo-rm-p",
            /// Topology `add_parity_disk` mutations completed.
            pub topo_add_parity: u32 => "topo-add-p",
            /// Topology `replace_with_larger_spare` (clamped window) mutations completed.
            pub topo_larger_spare: u32 => "topo-larger-spare",
            /// Runs configured with mixed `{512, 4096}` `atomic_unit` members.
            pub shape_mixed_au: u32 => "mixed-au",
            /// Runs configured with `N = 1` (`P = 1..=2`).
            pub shape_single_data: u32 => "N=1",
            /// Runs configured with wide `N = 10..=12` and multi-page intent bitmaps.
            pub shape_wide_multipage: u32 => "wide-multipage",
            /// Runs configured with `P = 3` (`GF(2^8)` `P+Q+R` parity boundary).
            pub shape_triple_parity: u32 => "P=3",
            /// Runs configured with extreme ragged aspect skew (`max_len / min_len >= 8x`).
            pub shape_extreme_ragged: u32 => "ragged",
            /// Runs configured with sub-region tiny disks.
            pub shape_tiny_subregion: u32 => "tiny-subregion",
        }
        @section "F10 coverage" {
            /// `IntentLocation::External` + `DiskTarget::Intent` fault checks run
            /// (transient + fatal EIO degrading intent while keeping parity healthy).
            pub external_intent_faults: u32 => "ext_intent_faults",
            /// Stale-parity replug / epoch-fencing checks run (`fence_absent_parity_for_rw_degraded`
            /// + `IntentParams::matches_expected`).
            pub stale_parity_epoch_checks: u32 => "stale_parity_epoch",
            /// Multi-reboot beyond-tolerance dirty-bit audits run (`P0-1`).
            pub multi_reboot_dirty_audits: u32 => "multi_reboot_dirty",
            /// Fault phases injecting `OpKind::Flush` `ErrIo` (transient or fatal).
            pub flush_eio_faults: u32 => "flush_eio",
            /// Faults injected during `recover()` (transient retry + dirty preservation).
            pub recover_fault_runs: u32 => "recover_faults",
            /// 512B-aligned `verify_shadow` reads executed.
            pub unaligned_verify_runs: u32 => "unaligned_verify",
            /// Single-byte silent parity corruptions verified by `verify_step` + `scrub`.
            pub one_byte_corruptions: u32 => "one_byte_corrupt",
            /// Simultaneous multi-parity (`2..=P`) silent corruptions verified by `scrub`.
            pub multi_parity_corruptions: u32 => "multi_parity_corrupt",
            /// `scrub` vs `verify`/`cancel_scrub` races exercised.
            pub scrub_cancel_races: u32 => "scrub_cancel_races",
            /// Inline re-entrant task polls executed by `SimExecutor` during the run (`F3`).
            pub reentrant_polls: u64 => "reentrant_polls",
        }
    }
}
