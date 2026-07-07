//! Fast fuzz smoke for the default host suite: a handful of small-config
//! seeds must pass, and across them every phase kind must have run at
//! least once (the harness exercises what it claims to).

use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn fuzz_smoke_seeds_pass() {
    let cfg = FuzzConfig::small();
    let mut crashes = 0;
    let mut corruptions = 0;
    let mut rebuilds = 0;
    let mut workloads = 0;
    for k in 0..8u64 {
        let seed = 0xF422_0000 + k;
        let sum = fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        crashes += sum.crashes;
        corruptions += sum.corruptions;
        rebuilds += sum.fail_rebuilds;
        workloads += sum.workloads;
    }
    assert!(crashes > 0, "no crash phases ran");
    assert!(corruptions > 0, "no corruption phases ran");
    assert!(rebuilds > 0, "no fail/rebuild phases ran");
    assert!(workloads > 0, "no workload phases ran");
}
