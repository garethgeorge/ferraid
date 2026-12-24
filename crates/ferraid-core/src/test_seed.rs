//! Pure deterministic test-seed parsing, substream derivation, and panic repro
//! guard shared across workspace tests and simulation harnesses.
//!
//! Strictly obeys `ferraid-core` purity: no threads/spawn, no wall clock or
//! ambient time, no OS entropy, no `HashMap` iteration order dependence, and
//! no durability side effects on `Drop`.

use std::env::VarError;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Fallible parser for a `u64` seed from a trimmed `0x`/`0X`-prefixed hex or
/// decimal string.
///
/// Rejects empty/whitespace-only input, bare `0x`/`0X`, leading signs,
/// non-digit characters, and values exceeding `u64::MAX`.
pub fn try_parse_seed_str(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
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
        if hex.starts_with('+') {
            return Err(format!("invalid hex seed {trimmed:?}: unexpected '+' sign"));
        }
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed {trimmed:?}: {e}"))
    } else {
        if trimmed.starts_with('+') {
            return Err(format!(
                "invalid decimal seed {trimmed:?}: unexpected '+' sign"
            ));
        }
        trimmed
            .parse::<u64>()
            .map_err(|e| format!("invalid decimal seed {trimmed:?}: {e}"))
    }
}

/// Parse a `u64` seed from a trimmed `0x`/`0X`-prefixed hex or decimal string,
/// panicking with a clear message naming `var_name` on malformed input.
pub fn parse_seed_str(raw: &str, var_name: &str) -> u64 {
    try_parse_seed_str(raw).unwrap_or_else(|e| panic!("invalid {var_name}={raw:?}: {e}"))
}

fn env_seed_from(res: Result<String, VarError>, var_name: &str) -> Option<u64> {
    match res {
        Ok(raw) => {
            if raw.trim().is_empty() {
                None
            } else {
                Some(parse_seed_str(&raw, var_name))
            }
        }
        Err(VarError::NotPresent) => None,
        Err(VarError::NotUnicode(os_val)) => {
            panic!("invalid non-UTF-8 {var_name}={os_val:?}")
        }
    }
}

fn env_u64_from(res: Result<String, VarError>, var_name: &str, default: u64) -> (u64, bool) {
    match env_seed_from(res, var_name) {
        Some(val) => (val, false),
        None => (default, true),
    }
}

/// Read an optional `u64` seed from environment variable `var_name`.
///
/// - Returns `None` if `var_name` is unset or empty/whitespace-only.
/// - Returns `Some(seed)` if `var_name` parses as `0x`/`0X` hex or decimal `u64`.
/// - Panics with a clear diagnostic if `var_name` is non-empty and malformed (or
///   non-UTF-8), preventing typos from silently falling back to a default seed.
pub fn env_seed(var_name: &str) -> Option<u64> {
    env_seed_from(std::env::var(var_name), var_name)
}

/// Read a `u64` parameter or seed from environment variable `var_name`, falling
/// back to `default` when unset or empty/whitespace-only.
///
/// Returns `(value, is_default)` where `is_default` is `true` iff `var_name`
/// was unset or empty/whitespace-only. Panics clearly if `var_name` is set to a
/// malformed non-empty value (or non-UTF-8).
pub fn env_u64(var_name: &str, default: u64) -> (u64, bool) {
    env_u64_from(std::env::var(var_name), var_name, default)
}

/// FNV-1a 64-bit hash of `bytes` (pure, deterministic, cross-platform).
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    h
}

/// SplitMix64 finalizer — bijectively mixes a 64-bit word into a well-diffused
/// 64-bit word.
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministically derive an independent 64-bit substream seed from `master`
/// and `label` using FNV-1a + SplitMix64.
///
/// Pure and stable across Rust versions and platforms (does not use
/// `DefaultHasher`).
pub const fn derive_stream_seed(master: u64, label: &str) -> u64 {
    splitmix64(master ^ fnv1a_64(label.as_bytes()))
}

/// RAII drop guard that prints the pinned seed and copy-pasteable reproduction
/// command to `stderr` ONLY if the current thread is unwinding from a panic.
///
/// Bind the guard for the entire test body so any assertion failure reports the
/// exact seed and command needed to reproduce it.
#[derive(Debug, Clone)]
pub struct SeedGuard {
    env_var: &'static str,
    seed: u64,
    repro_cmd: String,
}

impl SeedGuard {
    /// Construct a guard that prints `{env_var}={seed:#x} {repro_cmd}` to
    /// `stderr` when dropped during a panic unwind.
    pub fn new(env_var: &'static str, seed: u64, repro_cmd: impl Into<String>) -> Self {
        Self {
            env_var,
            seed,
            repro_cmd: repro_cmd.into(),
        }
    }

    /// Convenience constructor for tests pinned via `FERRAID_TEST_SEED` and
    /// reproduced via `cargo test -p <pkg> <test_filter>`.
    pub fn for_test(seed: u64, pkg: &str, test_filter: &str) -> Self {
        Self::new(
            "FERRAID_TEST_SEED",
            seed,
            format!("cargo test -p {pkg} {test_filter}"),
        )
    }

    /// Return the pinned seed held by this guard.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Format the exact reproduction command emitted on panic.
    pub fn repro_line(&self) -> String {
        format!("{}={:#x} {}", self.env_var, self.seed, self.repro_cmd)
    }
}

impl Drop for SeedGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("[seed-repro] {}", self.repro_line());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn try_parse_seed_str_accepts_hex_and_decimal_and_rejects_malformed() {
        assert_eq!(try_parse_seed_str("0xdeadbeef"), Ok(0xdead_beef));
        assert_eq!(try_parse_seed_str("  0XCAFEBABE  "), Ok(0xcafe_babe));
        assert_eq!(try_parse_seed_str("0x0"), Ok(0));
        assert_eq!(try_parse_seed_str("0"), Ok(0));
        assert_eq!(try_parse_seed_str(" 42 "), Ok(42));
        assert_eq!(try_parse_seed_str(&u64::MAX.to_string()), Ok(u64::MAX));
        assert_eq!(try_parse_seed_str("0xffffffffffffffff"), Ok(u64::MAX));
        assert_eq!(try_parse_seed_str("0XFFFFFFFFFFFFFFFF"), Ok(u64::MAX));

        for bad in [
            "",
            "   ",
            "\t\n",
            "0x",
            "0X",
            "0x+1",
            "+1",
            "-1",
            "deadbeef",
            "12abc",
            "0x1_0000_0000_0000_0000",
            "0x10000000000000000",
            "18446744073709551616",
            "0x1234_5678",
        ] {
            assert!(
                try_parse_seed_str(bad).is_err(),
                "expected error for malformed seed {bad:?}"
            );
        }
    }

    #[test]
    fn parse_seed_str_parses_valid_and_panics_with_var_name_on_invalid() {
        assert_eq!(parse_seed_str("0x5eed", "FERRAID_TEST_SEED"), 0x5eed);
        assert_eq!(parse_seed_str(" 99 ", "FERRAID_SOAK_SECS"), 99);

        let err = std::panic::catch_unwind(|| parse_seed_str("not-a-seed", "FERRAID_TEST_SEED"))
            .expect_err("malformed seed must panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(msg.contains("FERRAID_TEST_SEED"), "panic msg: {msg}");
        assert!(msg.contains("not-a-seed"), "panic msg: {msg}");
    }

    #[test]
    fn env_seed_and_env_u64_handle_unset_empty_valid_and_malformed() {
        // Direct read of a guaranteed-unset variable (no process-env mutation).
        const UNSET: &str = "FERRAID_TEST_SEED_UNIT_DEFINITELY_UNSET_9F3A";
        assert_eq!(env_seed(UNSET), None);
        assert_eq!(env_u64(UNSET, 0x1234), (0x1234, true));

        // Pure branch coverage over all `Result<String, VarError>` outcomes.
        assert_eq!(env_seed_from(Err(VarError::NotPresent), "V"), None);
        assert_eq!(env_seed_from(Ok(String::new()), "V"), None);
        assert_eq!(env_seed_from(Ok("   \t ".to_string()), "V"), None);
        assert_eq!(env_seed_from(Ok("0x1a2b".to_string()), "V"), Some(0x1a2b));
        assert_eq!(env_seed_from(Ok(" 77 ".to_string()), "V"), Some(77));

        assert_eq!(env_u64_from(Err(VarError::NotPresent), "V", 99), (99, true));
        assert_eq!(env_u64_from(Ok("  ".to_string()), "V", 99), (99, true));
        assert_eq!(env_u64_from(Ok("0x10".to_string()), "V", 99), (16, false));
        assert_eq!(env_u64_from(Ok("99".to_string()), "V", 99), (99, false));

        // Malformed non-empty value panics instead of silently using default.
        let malformed = std::panic::catch_unwind(|| {
            let _ = env_u64_from(Ok("0xZZZ".to_string()), "FERRAID_TEST_SEED", 42);
        });
        assert!(malformed.is_err());

        // Non-UTF-8 env var panics clearly.
        let non_utf8 = std::panic::catch_unwind(|| {
            let _ = env_seed_from(
                Err(VarError::NotUnicode(OsString::from("bad"))),
                "FERRAID_TEST_SEED",
            );
        });
        assert!(non_utf8.is_err());
    }

    #[test]
    fn splitmix64_and_derive_stream_seed_are_deterministic_and_divergent() {
        // Known SplitMix64 reference vectors (matching `ferraid-sim/src/seed.rs`).
        assert_eq!(splitmix64(0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64(1), 0x910a_2dec_8902_5cc1);
        assert_ne!(splitmix64(0), splitmix64(1));

        // Stream derivation is deterministic and sensitive to both master & label.
        let a = derive_stream_seed(0x5eed, "alpha");
        assert_eq!(a, derive_stream_seed(0x5eed, "alpha"));
        assert_ne!(a, derive_stream_seed(0x5eed, "beta"));
        assert_ne!(a, derive_stream_seed(0x5eed, "alphb"));
        assert_ne!(a, derive_stream_seed(0x5eed, ""));
        assert_ne!(a, derive_stream_seed(0x5eee, "alpha"));
    }

    #[test]
    fn seed_guard_formats_repro_line_and_drops_cleanly_on_normal_and_panic_paths() {
        let g = SeedGuard::for_test(0x1234_abcd, "ferraid-datapath", "--lib gpt::tests");
        assert_eq!(g.seed(), 0x1234_abcd);
        assert_eq!(
            g.repro_line(),
            "FERRAID_TEST_SEED=0x1234abcd cargo test -p ferraid-datapath --lib gpt::tests"
        );
        drop(g); // normal drop: silent

        let custom = SeedGuard::new("FERRAID_SOAK_SEED", 0xdead, "just conformance-soak");
        assert_eq!(
            custom.repro_line(),
            "FERRAID_SOAK_SEED=0xdead just conformance-soak"
        );

        let panicked = std::panic::catch_unwind(|| {
            let _guard = SeedGuard::for_test(0xbeef, "ferraid-core", "test_seed");
            panic!("intentional unwind check");
        });
        assert!(panicked.is_err());
    }
}
