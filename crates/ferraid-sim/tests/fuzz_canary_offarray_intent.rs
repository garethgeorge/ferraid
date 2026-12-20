//! Harness validation: with the `canary-offarray-fail-parity-on-intent-eio`
//! bug compiled in (`ParityDiskManager::classify_intent_result` erroneously
//! calls `self.disk.record_io_error(e, true)` on `IntentLocation::External`
//! intent IO errors), injecting a fatal `EIO` on the host-side external intent
//! device MUST falsely fail the healthy parity disk and get caught cleanly,
//! proving our external intent resilience tests are genuinely falsifiable.
#![cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]

use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy, IntentLocation};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams, device_len_required};
use ferraid_core::layout::ArrayLayout;
use ferraid_sim::testkit::{drive, open_sim_core};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 64 * 1024;
const REGION: u64 = 64 * 1024;
const DISK_LEN: u64 = 4 * REGION;
const UUID: [u8; 16] = [0xCA; 16];

fn run_seed(seed: u64, policy: ExternalIntentErrorPolicy) -> Result<(), String> {
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "external-intent-canary");

    let layout = ArrayLayout::new(GRANULE, REGION, 2, 1).unwrap();
    let d0 = SimDev::with_atomic_unit(DISK_LEN, 4096, substream(seed, "d0"));
    let d1 = SimDev::with_atomic_unit(DISK_LEN, 4096, substream(seed, "d1"));
    let p0 = SimDev::with_atomic_unit(DISK_LEN, 4096, substream(seed, "p0"));
    let rc = DISK_LEN.div_ceil(REGION);
    let intent_dev = SimDev::new(device_len_required(rc), substream(seed, "intent0"));

    let log = {
        let d = intent_dev.clone();
        drive(&mut ex, async move {
            IntentLog::create(d, IntentParams::new(UUID, [0x51; 16], REGION, rc)).await
        })
        .unwrap()
    };

    let core = open_sim_core(layout, vec![d0, d1], vec![p0], vec![log]).unwrap();
    core.set_parity_intent_location(0, IntentLocation::External, policy);

    // Inject a fatal write EIO on the external host intent device (not the parity HDD).
    intent_dev.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    let mut buf = AlignedBuf::new(4096);
    for b in buf.as_mut_slice() {
        *b = rng.random();
    }
    let c = core.clone();
    let _ = drive(&mut ex, async move { c.write(0, 0, &buf).await });

    let health = core
        .health()
        .into_iter()
        .find(|(d, _)| *d == DiskRef::Parity(0))
        .map(|(_, h)| h);
    if health != Some(DiskHealth::Healthy) {
        return Err(format!(
            "parity disk falsely transitioned to {health:?} under {policy:?}"
        ));
    }
    Ok(())
}

#[test]
fn canary_offarray_fail_parity_on_intent_eio_is_caught() {
    for policy in [
        ExternalIntentErrorPolicy::DegradeIntent,
        ExternalIntentErrorPolicy::FailClosed,
    ] {
        let mut caught = false;
        for k in 0..64u64 {
            let seed = 0x0FFA_0000 + k;
            if let Err(msg) = run_seed(seed, policy) {
                eprintln!(
                    "external-intent-fail-parity canary caught as expected: seed={seed:#x} {msg}"
                );
                caught = true;
                break;
            }
        }
        assert!(
            caught,
            "external intent resilience check failed to catch canary-offarray-fail-parity-on-intent-eio under {policy:?}"
        );
    }
}
