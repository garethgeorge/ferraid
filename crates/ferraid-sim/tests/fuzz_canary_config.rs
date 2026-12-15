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

use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, FailedReplica, NoHost};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_core::meta_region::{MetaGeometry, MetaParams};
use ferraid_sim::{FaultAction, OpKind, SimDev, substream};
use rand::RngCore;
use rand_chacha::ChaCha8Rng;

const DEV_LEN: u64 = 20 * 4096;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;
const CFG_SLOT_BYTES: u64 = 8 * 4096;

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
    Guid([byte; 32])
}

fn initial_meta(n_disks: usize, geom: MetaGeometry) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_disks);
    for i in 0..n_disks {
        let is_parity = i + 1 == n_disks;
        members.push(MemberMeta {
            guid: guid((i as u8) + 1),
            name: if is_parity {
                format!("p{i}")
            } else {
                format!("d{i}")
            },
            role: if is_parity {
                MemberRole::Parity
            } else {
                MemberRole::Data
            },
            state: MemberState::Ok,
            usable_bytes: 2 << 20,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(geom),
            identity: None,
        });
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid: guid(0xC0),
        array_name: "pool-0".into(),
        granule_size: GRANULE,
        region_size: REGION,
        members,
        replacements: vec![],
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
    let geom = MetaGeometry::for_data(
        DEV_LEN,
        MetaParams {
            config_slot_bytes: CFG_SLOT_BYTES,
        },
    )
    .expect("valid geom");

    let all_disks: Vec<(SimDev, MetaGeometry)> = (0..n_disks)
        .map(|i| {
            let dev_rng = substream(seed, &format!("dev-{i}"));
            (SimDev::new(DEV_LEN, dev_rng), geom)
        })
        .collect();

    let meta = initial_meta(n_disks, geom);
    let array_guid = meta.array_guid;
    let mut mirror = block_on(ConfigMirror::format(
        all_disks.clone(),
        Vec::<NoHost>::new(),
        meta,
    ))
    .expect("format succeeds");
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
                m.array_name = format!("pool-{tag}");
            }));

            if let Err((Some(FailedReplica::Disk(failed_pos)), _)) = res {
                let failed_phys = active[failed_pos];
                all_disks[failed_phys].0.clear_faults();

                // Prune the failed disk when at least one peer remains.
                if active.len() > 1 {
                    mirror.retain_disks(|i| i != failed_pos);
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
                    m.array_name = format!("pool-{tag2}");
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
            match block_on(ConfigMirror::assemble(
                all_disks.clone(),
                Vec::<NoHost>::new(),
                Some(&array_guid),
            )) {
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
    match block_on(ConfigMirror::assemble(
        all_disks,
        Vec::<NoHost>::new(),
        Some(&array_guid),
    )) {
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
