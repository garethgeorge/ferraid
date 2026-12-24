//! Seed splitting: derive independent, labeled `ChaCha8Rng` streams from a
//! single master `u64`.
//!
//! The whole simulator is bit-reproducible from one master seed. Different
//! concerns (scheduler, each device, workload generator, …) each pull from
//! their own labeled sub-stream so that adding a new consumer never perturbs
//! the streams other labels already produce.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub use ferraid_core::test_seed::splitmix64;
use ferraid_core::test_seed::{
    SeedGuard, derive_stream_seed, env_seed, fnv1a_64, try_parse_seed_str,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Derive an independent RNG stream identified by `label` from `master`.
///
/// Guarantees: `substream(m, l)` is a pure function of `(m, l)`; distinct
/// labels (and distinct masters) yield unrelated streams; introducing a new
/// label anywhere does not change the stream any existing label produces.
pub fn substream(master: u64, label: &str) -> ChaCha8Rng {
    let h = fnv1a_64(label.as_bytes());
    let mut seed = [0u8; 32];
    // One SplitMix64 chain fills the 256-bit seed. Each 64-bit lane folds in
    // the master, the label hash and the lane index, so a one-word change in
    // any input diffuses across the whole seed.
    let mut state = master ^ h;
    for (i, chunk) in seed.chunks_mut(8).enumerate() {
        state = splitmix64(state ^ (i as u64).wrapping_mul(h | 1));
        chunk.copy_from_slice(&state.to_le_bytes());
    }
    ChaCha8Rng::from_seed(seed)
}

/// Draw a fresh non-deterministic 64-bit seed from system time, PID, and hash
/// randomization state. Used by the `ferraid-sim` CLI and [`sim_test_seed`]
/// when no explicit seed is pinned.
pub fn fresh_entropy_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let nanos_lo = nanos as u64;
    let nanos_hi = (nanos >> 64) as u64;
    let pid = std::process::id() as u64;
    let rs_hash = RandomState::new().build_hasher().finish();
    splitmix64(nanos_lo ^ nanos_hi.rotate_left(17) ^ pid.rotate_left(31) ^ rs_hash)
}

/// Parse a `u64` seed from a trimmed `0x`/`0X`-prefixed hex or decimal string.
pub fn parse_seed_str(s: &str) -> Result<u64, String> {
    try_parse_seed_str(s)
}

/// Scoped per-test seed derived from a process-wide master seed (pinned via
/// `FERRAID_TEST_SEED` or drawn once via [`fresh_entropy_seed`]).
///
/// Bind the returned value for the entire test body (e.g.
/// `let seed = sim_test_seed("my_test");`) so its inner [`SeedGuard`] prints
/// the exact reproduction command if the test panics.
#[derive(Debug)]
pub struct TestSeed {
    effective: u64,
    guard: SeedGuard,
}

impl TestSeed {
    /// Return this test's effective seed.
    pub const fn get(&self) -> u64 {
        self.effective
    }

    /// Return the process-wide master seed used to derive this test's seed.
    pub const fn master(&self) -> u64 {
        self.guard.seed()
    }

    /// Derive a deterministic sub-seed for loop iteration or sub-case `index`.
    pub fn derived(&self, index: u64) -> u64 {
        splitmix64(self.effective ^ splitmix64(index))
    }
}

static MASTER_TEST_SEED: OnceLock<u64> = OnceLock::new();

/// Derive a reproducible per-test [`TestSeed`] for `label` from the process
/// master seed.
///
/// Set `FERRAID_TEST_SEED` to a `0x`-prefixed hex or decimal `u64` to replay a
/// run; otherwise a single fresh entropy master seed is drawn per test process.
pub fn sim_test_seed(label: &'static str) -> TestSeed {
    let master = *MASTER_TEST_SEED
        .get_or_init(|| env_seed("FERRAID_TEST_SEED").unwrap_or_else(fresh_entropy_seed));
    let effective = derive_stream_seed(master, label);
    TestSeed {
        effective,
        guard: SeedGuard::for_test(master, "ferraid-sim", label),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;

    fn draw(mut rng: ChaCha8Rng, n: usize) -> Vec<u64> {
        (0..n).map(|_| rng.next_u64()).collect()
    }

    #[test]
    fn same_master_and_label_is_identical() {
        assert_eq!(
            draw(substream(5, "alpha"), 8),
            draw(substream(5, "alpha"), 8)
        );
    }

    #[test]
    fn distinct_labels_and_masters_diverge() {
        let a = draw(substream(5, "alpha"), 8);
        assert_ne!(a, draw(substream(5, "beta"), 8));
        assert_ne!(a, draw(substream(6, "alpha"), 8));
        // A one-byte label change must not leave the stream unchanged.
        assert_ne!(a, draw(substream(5, "alphb"), 8));
    }

    #[test]
    fn parse_seed_str_accepts_hex_and_decimal_and_rejects_invalid() {
        assert_eq!(parse_seed_str("0xdeadbeef"), Ok(0xdead_beef));
        assert_eq!(
            parse_seed_str("  0XCAFE_BABE".replace('_', "").as_str()),
            Ok(0xcafe_babe)
        );
        assert_eq!(parse_seed_str("0x0"), Ok(0));
        assert_eq!(parse_seed_str("0"), Ok(0));
        assert_eq!(parse_seed_str(" 42 "), Ok(42));
        assert_eq!(parse_seed_str(&u64::MAX.to_string()), Ok(u64::MAX));
        assert_eq!(parse_seed_str("0xffffffffffffffff"), Ok(u64::MAX));

        assert!(parse_seed_str("").is_err());
        assert!(parse_seed_str("   ").is_err());
        assert!(parse_seed_str("0x").is_err());
        assert!(parse_seed_str("0X").is_err());
        assert!(parse_seed_str("deadbeef").is_err());
        assert!(parse_seed_str("0x1_0000_0000_0000_0000").is_err());
        assert!(parse_seed_str("-1").is_err());
        assert!(parse_seed_str("12abc").is_err());
    }

    #[test]
    fn sim_test_seed_shares_master_and_separates_labels() {
        let a = sim_test_seed("label_alpha");
        let b = sim_test_seed("label_beta");
        let a2 = sim_test_seed("label_alpha");

        assert_eq!(a.master(), b.master());
        assert_eq!(a.master(), a2.master());
        assert_eq!(a.get(), a2.get());
        assert_ne!(a.get(), b.get());
    }

    #[test]
    fn test_seed_derived_is_deterministic_and_divergent() {
        let s = sim_test_seed("derived_test");
        assert_eq!(s.derived(0), s.derived(0));
        assert_eq!(s.derived(7), s.derived(7));
        assert_ne!(s.derived(0), s.derived(1));
        assert_ne!(s.derived(0), s.get());
    }
}
