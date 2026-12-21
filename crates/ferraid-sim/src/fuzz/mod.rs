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

use std::cell::RefCell;
use std::rc::Rc;

use rand::Rng;

use crate::testkit::SimRig;
use crate::{SimExecutor, substream};

mod chaos;
mod geometry;
mod harness;
mod phases;
mod topology;
mod types;

pub use types::{Failure, FuzzConfig, FuzzProfile, FuzzSummary};

use chaos::chaos_phase;
use geometry::{ShapeKind, build_rig, pick_geometry};
use harness::Harness;
use phases::{
    beyond_tolerance_scratch_check, corrupt_phase, crash_phase, degraded_crash_phase,
    external_intent_fault_phase, fail_rebuild_phase, fault_phase, recover_fault_phase,
    stale_parity_epoch_phase, unaligned_verify_shadow, workload_phase,
};
use topology::topology_phase;

pub fn fuzz_one(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    fuzz_one_inner(seed, cfg).map_err(|f| f.with_profile(cfg.profile))
}

/// Assert that the default array fuzzer ([`FuzzProfile::Standard`]) catches
/// the named canary bug within `max_seeds` deterministic seeds AND that the
/// failure context contains `expect_substr` (rejecting unrelated errors).
pub fn assert_array_fuzzer_catches_canary(name: &str, max_seeds: u64, expect_substr: &str) {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    for k in 0..max_seeds {
        let seed = 0xCA4A_0000 + k;
        if let Err(f) = fuzz_one(seed, &cfg) {
            assert!(
                f.context.contains(expect_substr),
                "canary '{name}' failed on seed {seed:#x} (iter {k}) with unexpected context \
                 (expected substring {expect_substr:?}): {f}"
            );
            eprintln!("canary '{name}' caught on seed {seed:#x} (iter {k}): {f}");
            return;
        }
    }
    panic!("default array fuzzer (Standard) failed to catch canary '{name}' in {max_seeds} seeds");
}

fn fuzz_one_inner(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    let geo = pick_geometry(seed, cfg);
    let mut exe = SimExecutor::from_seed(seed);
    exe.set_reentrant(true);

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
            .map_err(|context| Failure::array(seed, None, context))?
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
    for phase in 0..cfg.phases {
        h.summary.phases = phase + 1;
        match phase_rng.random_range(0..11u32) {
            0 => workload_phase(&mut h, cfg)?,
            1 => crash_phase(&mut h, cfg, &mut phase_rng)?,
            2 => corrupt_phase(&mut h, &mut phase_rng)?,
            3 => fail_rebuild_phase(&mut h, cfg, &mut phase_rng)?,
            4 => fault_phase(&mut h, cfg, &mut phase_rng)?,
            5 => degraded_crash_phase(&mut h, cfg)?,
            6..=8 => chaos_phase(&mut h, cfg)?,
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
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("final audit")?;

    // F10: Unaligned / sub-granule verify_shadow check when any vdev is 512B-aligned.
    unaligned_verify_shadow(&mut h)?;

    // F10: External intent (`IntentLocation::External`) + `DiskTarget::Intent`
    // fault resilience (transient & fatal EIO across both policies — catches
    // `canary-offarray-fail-parity-on-intent-eio`).
    external_intent_fault_phase(&mut h)?;

    // F10: Stale-parity replug / epoch fencing (`fence_absent_parity_for_rw_degraded`
    // + `IntentParams::matches_expected` — catches `canary-stale-parity-epoch`).
    stale_parity_epoch_phase(&mut h)?;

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
