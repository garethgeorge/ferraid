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

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// FNV-1a 64-bit hash of `bytes` (tiny, dependency-free, deterministic).
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// SplitMix64 finalizer — spreads a 64-bit word into a well-mixed 64-bit word.
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive an independent RNG stream identified by `label` from `master`.
///
/// Guarantees: `substream(m, l)` is a pure function of `(m, l)`; distinct
/// labels (and distinct masters) yield unrelated streams; introducing a new
/// label anywhere does not change the stream any existing label produces.
pub fn substream(master: u64, label: &str) -> ChaCha8Rng {
    let h = fnv1a(label.as_bytes());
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
/// randomization state. Used by the `ferraid-fuzz` CLI and [`sim_test_seed`]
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
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty seed string".to_string());
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex.is_empty() {
            return Err("missing hex digits after prefix".to_string());
        }
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed {trimmed:?}: {e}"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|e| format!("invalid decimal seed {trimmed:?}: {e}"))
    }
}

/// Scoped per-test seed derived from a process-wide master seed (pinned via
/// `FERRAID_TEST_SEED` or drawn once via [`fresh_entropy_seed`]).
///
/// Bind the returned value for the entire test body (e.g.
/// `let seed = sim_test_seed("my_test");`) so its `Drop` guard prints the
/// exact reproduction command if the test panics.
#[derive(Debug)]
pub struct TestSeed {
    label: &'static str,
    master: u64,
    effective: u64,
}

impl TestSeed {
    /// Return this test's effective seed.
    pub const fn get(&self) -> u64 {
        self.effective
    }

    /// Return the process-wide master seed used to derive this test's seed.
    pub const fn master(&self) -> u64 {
        self.master
    }

    /// Derive a deterministic sub-seed for loop iteration or sub-case `index`.
    pub fn derived(&self, index: u64) -> u64 {
        splitmix64(self.effective ^ splitmix64(index))
    }
}

impl Drop for TestSeed {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "[ferraid-sim] test '{}' failed (master={:#x}, effective={:#x})",
                self.label, self.master, self.effective
            );
            eprintln!(
                "[ferraid-sim] repro: FERRAID_TEST_SEED={:#x} cargo test -p ferraid-sim {}",
                self.master, self.label
            );
        }
    }
}

static MASTER_TEST_SEED: OnceLock<u64> = OnceLock::new();

/// Derive a reproducible per-test [`TestSeed`] for `label` from the process
/// master seed.
///
/// Set `FERRAID_TEST_SEED` to a `0x`-prefixed hex or decimal `u64` to replay a
/// run; otherwise a single fresh entropy master seed is drawn per test process.
pub fn sim_test_seed(label: &'static str) -> TestSeed {
    let master = *MASTER_TEST_SEED.get_or_init(|| match std::env::var("FERRAID_TEST_SEED") {
        Ok(v) if !v.trim().is_empty() => {
            parse_seed_str(&v).unwrap_or_else(|e| panic!("invalid FERRAID_TEST_SEED={v:?}: {e}"))
        }
        _ => fresh_entropy_seed(),
    });
    let effective = splitmix64(master ^ fnv1a(label.as_bytes()));
    TestSeed {
        label,
        master,
        effective,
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
