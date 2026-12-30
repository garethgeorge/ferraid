use rand::Rng;

use crate::substream;

use super::harness::Harness;
use super::types::{Failure, FuzzConfig};

mod scenarios;
mod straggler;

use scenarios::{
    chaos_cascaded_rebuild_scenario, chaos_fault_storm_scenario, chaos_mid_rebuild_parity_scenario,
    chaos_phantom_misdirected_scenario, chaos_reordered_cache_scenario,
};
use straggler::{chaos_chained_cascade_scenario, chaos_straggler_markov_scenario};

/// Combined chaos-mode adversarial phase (`FuzzConfig::chaos()`): exercises
/// three compound stress scenarios that cut across multiple invariants at once:
///
/// - **Scenario 0 (Transient fault storm + `clear_idle` + concurrent scrub +
///   power cut)**: bursty transient `ErrIo` queued on random parity/data disks
///   paired with a `DelaySteps` straggler, concurrent writers, concurrent
///   `clear_idle` (`dwell == 0` / `dwell > 0`), and a concurrent scrub, cut
///   mid-flight and checked against the full crash + parity-audit oracle.
/// - **Scenario 1 (Mid-sync parity spare + live writers + `clear_idle` +
///   power cut)**: replaces a parity disk with an all-dirty spare, races
///   `parity_sync_step` against concurrent writers and `clear_idle`, cuts power
///   mid-sync, reopens, and verifies recovery closes every un-synced
///   region without data loss or write holes (#8.1B).
/// - **Scenario 2 (Cascaded failure mid-rebuild/sync)**: either fails the
///   rebuilding/syncing spare itself mid-operation (asserting
///   `data_rebuild_step` / `parity_sync_step` aborts and never
///   promotes a `Failed` disk to `Healthy` — #8.9), or on `P >= 2` fails a
///   second distinct member mid-sync before power-cutting, recovering
///   doubly-degraded, and rebuilding both back to all-healthy.
pub(super) fn chaos_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.chaos_phases += 1;
    let phase_no = h.summary.chaos_phases;
    let mut crng = substream(h.seed, &format!("chaos-{phase_no}"));

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-chaos settle",
    )?
    .map_err(|context| h.fail(context))?;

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
