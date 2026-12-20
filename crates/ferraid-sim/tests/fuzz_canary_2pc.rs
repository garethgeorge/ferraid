//! Harness validation: with the `canary-2pc-skip-prepare` bug compiled in
//! (`ConfigMirror::update_reporting_failed` skips Phase 1 `Tentative` and
//! writes `Committed` directly to each replica), crashing after replica 0
//! flushes -> replica 0 vanishes -> surviving replicas `{p1.., host}` commit
//! a different document at the same `seqno` -> replica 0 returns MUST trigger
//! `ConfigStoreError::Diverged`, proving our 2PC Phase-1 vanish + survivor
//! commit + return fuzz coverage is genuinely falsifiable.
#![cfg(feature = "canary-2pc-skip-prepare")]

use std::rc::Rc;

use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, ReplicaOrigin};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberRole,
    MemberState,
};
use ferraid_sim::testkit::drive;
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

const PAGE: u64 = PAGE_SIZE as u64;
const CONFIG_DEV_BYTES: u64 = 2 * PAGE;
const USABLE_LEN: u64 = 128 * 1024;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    Guid(b)
}

fn gpt_meta(seed: u64, n_parity: usize) -> ArrayMeta {
    let mut members = vec![MemberMeta {
        part_uuid: make_guid(0xD0, 0, seed),
        role: MemberRole::Data,
        state: MemberState::Ok,
        usable_bytes: USABLE_LEN,
        slot: 0,
        parity_epoch: 0,
        has_config: true,
        meta_part_uuid: make_guid(0xF0, 0, seed),
        intent_part_uuid: Guid::ZERO,
    }];
    for j in 0..n_parity {
        members.push(MemberMeta {
            part_uuid: make_guid(0xE0, j as u8, seed),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: USABLE_LEN,
            slot: j as u8,
            parity_epoch: 0,
            has_config: true,
            meta_part_uuid: make_guid(0xF8, j as u8, seed),
            intent_part_uuid: Guid::ZERO,
        });
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: make_guid(0xAA, 0, seed),
        array_name: format!("canary-2pc-{seed}"),
        granule_size: GRANULE,
        region_size: REGION,
        members,
        lineage: vec![],
    }
}

fn run_seed(seed: u64) -> Result<(), u64> {
    let mut rng: ChaCha8Rng = substream(seed, "2pc-canary");
    let n_parity: usize = rng.random_range(1..=2);
    let n_disks = 1 + n_parity; // d0 + p0..p{n_parity-1}
    let p_devs: Vec<SimDev> = (0..n_disks)
        .map(|j| SimDev::new(CONFIG_DEV_BYTES, substream(seed, &format!("p2-{j}"))))
        .collect();
    let host = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "host"));
    let meta = gpt_meta(seed, n_parity);
    let array_guid = meta.array_guid;

    let mut ex = SimExecutor::from_seed(seed);
    let tagged = |devs: &[SimDev], h: &SimDev| -> Vec<(SimDev, ReplicaOrigin)> {
        devs.iter()
            .map(|d| (d.clone(), ReplicaOrigin::Disk))
            .chain(std::iter::once((h.clone(), ReplicaOrigin::Host)))
            .collect()
    };

    let mirror =
        drive(&mut ex, ConfigMirror::format(tagged(&p_devs, &host), meta)).expect("format");

    // Step 1: Start update("branch-A") while faulting p1 on Write so ONLY p0
    // receives the first replica write+flush. Under real 2PC, p0 only has
    // Tentative(2, "branch-A"); under `canary-2pc-skip-prepare`, p0 already
    // wrote Committed(2, "branch-A")!
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = Rc::new(mirror);
    let r = m_rc.clone();
    let _ = drive(&mut ex, async move {
        r.update(|m| m.array_name = "branch-A".into()).await
    });
    drop(m_rc);
    p_devs[1].clear_faults();

    // Step 2: p0 vanishes! Survivors {p1.., host} assemble (seeing only
    // Committed(1)) and commit a DIFFERENT edit ("branch-B") at seqno 2.
    let (surv, _) = {
        let surv_reps = tagged(&p_devs[1..], &host);
        drive(&mut ex, async move {
            ConfigMirror::assemble(surv_reps, Some(&array_guid)).await
        })
        .expect("survivors assemble cleanly")
    };
    let s_rc = Rc::new(surv);
    let sr = s_rc.clone();
    drive(&mut ex, async move {
        sr.update(|m| m.array_name = "branch-B".into()).await
    })
    .expect("survivors commit branch-B");
    drop(s_rc);

    // Step 3: p0 returns! Under real 2PC Row 3 this succeeds cleanly; under
    // `canary-2pc-skip-prepare` p0 holds Committed(2, "branch-A") vs p1's
    // Committed(2, "branch-B") -> `ConfigStoreError::Diverged { seqno: 2 }`!
    let all_reps = tagged(&p_devs, &host);
    match drive(&mut ex, async move {
        ConfigMirror::assemble(all_reps, Some(&array_guid)).await
    }) {
        Ok(_) => Ok(()),
        Err(ConfigStoreError::Diverged { seqno }) => Err(seqno),
        Err(other) => panic!("unexpected error on seed {seed:#x}: {other}"),
    }
}

#[test]
fn canary_2pc_skip_prepare_is_caught() {
    for k in 0..200u64 {
        let seed = 0x20CA_0000 + k;
        if let Err(seqno) = run_seed(seed) {
            eprintln!(
                "2pc-skip-prepare canary caught as expected: seed={seed:#x} ConfigStoreError::Diverged {{ seqno: {seqno} }}"
            );
            return;
        }
    }
    panic!("fuzz harness failed to catch the canary-2pc-skip-prepare bug in 200 seeds");
}
