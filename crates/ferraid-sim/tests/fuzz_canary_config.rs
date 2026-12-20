//! Harness validation: with the `canary-config-reuse-seqno` bug compiled in
//! (`ConfigMirror::update_reporting_failed` computes `seqno = committed + 1`
//! instead of allocating monotonically from `next_seqno`), a partially-failed
//! update followed by pruning the failed disk and writing a different edit can
//! leave two disks presenting distinct documents at the same seqno. Reopening
//! via `ConfigMirror::assemble` MUST catch `ConfigStoreError::Diverged`
//! quickly, proving our config-mirror fault-and-reopen fuzz coverage is
//! genuinely falsifiable.
#![cfg(feature = "canary-config-reuse-seqno")]

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberState, PartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::{FaultAction, OpKind, SimDev, substream};
use rand::RngCore;
use rand_chacha::ChaCha8Rng;

const DEV_LEN: u64 = 2 * 4096;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

fn guid(byte: u8) -> Guid {
    Guid([byte; 16])
}

fn part_uuid(byte: u8) -> PartUuid {
    PartUuid::try_new(guid(byte)).expect("non-zero part uuid")
}

fn pool_guid(byte: u8) -> PoolGuid {
    PoolGuid::try_new(guid(byte)).expect("non-zero pool guid")
}

fn initial_meta(n_disks: usize) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_disks);
    for i in 0..n_disks {
        let is_parity = i + 1 == n_disks;
        if is_parity {
            members.push(MemberMeta::new_parity(
                part_uuid((i as u8) + 1),
                ParityKind::P,
                MemberState::Ok,
                2 << 20,
                0,
                Some(part_uuid((i as u8) + 0x41)),
                None,
            ));
        } else {
            members.push(MemberMeta::new_data(
                part_uuid((i as u8) + 1),
                DataSlot::new(i as u8).expect("valid data slot"),
                MemberState::Ok,
                2 << 20,
                Some(part_uuid((i as u8) + 0x41)),
            ));
        }
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: pool_guid(0xC0),
        array_name: PoolName::new("pool-0").expect("valid pool name"),
        granule_size: GRANULE,
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members,
        lineage: vec![],
    }
}

fn next_usize(rng: &mut ChaCha8Rng, bound: usize) -> usize {
    (rng.next_u64() as usize) % bound
}

fn inject_fault(dev: &SimDev, rng: &mut ChaCha8Rng) {
    let kind = if rng.next_u32().is_multiple_of(2) {
        OpKind::Write
    } else {
        OpKind::Flush
    };
    let transient = rng.next_u32().is_multiple_of(2);
    dev.push_fault(kind, FaultAction::ErrIo { transient });
}

fn run_seed(seed: u64) -> Result<(), u64> {
    let mut rng: ChaCha8Rng = substream(seed, "config-canary");
    let n_disks = 3 + next_usize(&mut rng, 3); // 3..=5 disks
    let all_disks: Vec<(SimDev, ReplicaId)> = (0..n_disks)
        .map(|i| {
            let dev_rng = substream(seed, &format!("dev-{i}"));
            (
                SimDev::new(DEV_LEN, dev_rng),
                ReplicaId::Disk(part_uuid((i as u8) + 0x41)),
            )
        })
        .collect();

    let meta = initial_meta(n_disks);
    let array_guid = meta.array_guid;
    let mut mirror =
        block_on(ConfigMirror::format(all_disks.clone(), meta)).expect("format succeeds");
    let mut active: Vec<usize> = (0..n_disks).collect();
    let mut edit_id = 1u64;

    for _step in 0..24 {
        for (dev, _) in &all_disks {
            dev.clear_faults();
        }

        let action = next_usize(&mut rng, 10);
        if action < 7 {
            // Inject a partial-failure fault on one active disk (preferring a
            // non-first disk so earlier disks durably receive the update first).
            if active.len() >= 2 && next_usize(&mut rng, 4) != 0 {
                let pos = 1 + next_usize(&mut rng, active.len() - 1);
                inject_fault(&all_disks[active[pos]].0, &mut rng);
            }

            let tag = edit_id;
            edit_id += 1;
            let res = block_on(mirror.update_reporting_failed(|m| {
                m.array_name = PoolName::new(format!("pool-{tag}")).expect("valid pool name");
            }));

            if let Err((
                Some(FailedReplica {
                    index: failed_pos,
                    id: ReplicaId::Disk(_),
                }),
                _,
            )) = res
            {
                let failed_phys = active[failed_pos];
                all_disks[failed_phys].0.clear_faults();

                // Prune the failed disk when at least one peer remains.
                if active.len() > 1 {
                    mirror.retain_replicas(|i| i != failed_pos);
                    active.remove(failed_pos);
                }

                // Follow-up edit (e.g. recording the member as Failed) with an
                // optional second fault so a torn retry can leave two disks at
                // the same seqno with divergent content when the canary is on.
                if active.len() >= 2 && next_usize(&mut rng, 2) == 0 {
                    let pos2 = 1 + next_usize(&mut rng, active.len() - 1);
                    inject_fault(&all_disks[active[pos2]].0, &mut rng);
                }
                let tag2 = edit_id;
                edit_id += 1;
                let _ = block_on(mirror.update_reporting_failed(|m| {
                    m.array_name = PoolName::new(format!("pool-{tag2}")).expect("valid pool name");
                    m.members[failed_phys].state = MemberState::Failed;
                }));
            }
        } else {
            // Reopen across all disks (optionally after a power cut) and verify
            // whether same-seqno divergence occurred.
            if next_usize(&mut rng, 2) == 0 {
                for (dev, _) in &all_disks {
                    dev.power_cut();
                }
            }
            match block_on(ConfigMirror::assemble(all_disks.clone(), Some(&array_guid))) {
                Ok((reopened, _report)) => {
                    mirror = reopened;
                    active = (0..n_disks).collect();
                }
                Err(ConfigStoreError::Diverged { seqno }) => return Err(seqno),
                Err(other) => panic!("unexpected assemble error on seed {seed:#x}: {other}"),
            }
        }
    }

    for (dev, _) in &all_disks {
        dev.clear_faults();
    }
    match block_on(ConfigMirror::assemble(all_disks, Some(&array_guid))) {
        Ok(_) => Ok(()),
        Err(ConfigStoreError::Diverged { seqno }) => Err(seqno),
        Err(other) => panic!("unexpected final assemble error on seed {seed:#x}: {other}"),
    }
}

#[test]
fn canary_config_reuse_seqno_is_caught() {
    for k in 0..200u64 {
        let seed = 0xCA4D_0000 + k;
        if let Err(seqno) = run_seed(seed) {
            eprintln!(
                "config-reuse-seqno canary caught as expected: seed={seed:#x} ConfigStoreError::Diverged {{ seqno: {seqno} }}"
            );
            return;
        }
    }
    panic!("fuzz harness failed to catch the config-reuse-seqno canary in 200 seeds");
}
