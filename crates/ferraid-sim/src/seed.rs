//! Seed splitting: derive independent, labeled `ChaCha8Rng` streams from a
//! single master `u64`.
//!
//! The whole simulator is bit-reproducible from one master seed. Different
//! concerns (scheduler, each device, workload generator, …) each pull from
//! their own labeled sub-stream so that adding a new consumer never perturbs
//! the streams other labels already produce.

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
}
