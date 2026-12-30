//! Multi-seed adversarial chaos fuzzer for [`ConfigMirror`] and the unified
//! 8 KiB 1-phase monotonic config store (`ferraid_core::config_store`).
//!
//! Exercises:
//! 1. 128 deterministic `ChaCha8Rng` seeds across `3..=7` `SimDev` disks
//!    exercising random partial `update_reporting_failed` faults (fatal & transient),
//!    retired-disk pruning (`MemberState::Failed`), chained distinct edits,
//!    mid-update power cuts, zombie reappearance, and reboot assembly
//!    (`read_agree` + `roll_forward`).
//! 2. Skipped `seqno`s combined with torn slot writes (both cached and lazy-probed
//!    via `set_replicas`, plus `force_adopt` onto stale slot 1), proving
//!    `1 - live_slot` A/B alternation never clobbers a disk's live fallback slot.
//! 3. Zombie / un-wiped ejected disks reappearing at stale seqnos during
//!    `read_agree` + `roll_forward`, with sticky write/flush fault traps proving
//!    retired `Failed` disks are NEVER written even without manual `retain_replicas`.
//! 4. True split-brain detection (`ConfigStoreError::Diverged`) when independent
//!    partitions commit conflicting documents at equal `seqno`.
//! 5. Exhaustive power-cut crash-point sweeps mid-`update()` and mid-`roll_forward()`
//!    (crash-during-recovery).

use std::collections::BTreeMap;

use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId, read_best,
    read_best_with_slot,
};
use ferraid_core::format::config_page::{CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberRole, MemberRoleSpec, MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{
    SimMirror, arm_write_trap, clear_write_trap, drive, make_guid_with_mul,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Unified v2 contiguous A/B config device length (`1 MiB`).
const DISK_LEN: u64 = CONFIG_MIN_BYTES;

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    make_guid_with_mul(tag, idx, salt, 31)
}

fn make_payload_uuid(tag: u8, idx: u8, salt: u64) -> ferraid_core::meta::PayloadPartUuid {
    ferraid_core::meta::PayloadPartUuid::try_new(make_guid(tag, idx, salt))
        .expect("non-zero payload part uuid")
}

fn make_meta_uuid(tag: u8, idx: u8, salt: u64) -> ferraid_core::meta::MetaPartUuid {
    ferraid_core::meta::MetaPartUuid::try_new(make_guid(tag, idx, salt))
        .expect("non-zero meta part uuid")
}

fn make_pool_guid(tag: u8, idx: u8, salt: u64) -> PoolGuid {
    PoolGuid::try_new(make_guid(tag, idx, salt)).expect("non-zero pool guid")
}

fn make_initial_meta(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        members.push(MemberMeta::new_data(
            make_payload_uuid(0xD0, i as u8, seed),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            1 << 20,
            Some(make_meta_uuid(0xF0, i as u8, seed)),
        ));
    }
    for j in 0..n_parity {
        members.push(MemberMeta::new_parity(
            make_payload_uuid(0xE0, j as u8, seed),
            ParityKind::try_from(j as u8).expect("valid parity kind"),
            MemberState::Ok,
            1 << 20,
            0,
            Some(make_meta_uuid(0xF8, j as u8, seed)),
            None,
        ));
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: make_pool_guid(0xAA, 0, seed),
        array_name: PoolName::new(format!("pool-s{seed}-init")).expect("valid pool name"),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members,
    }
}

fn make_devs(seed: u64, n: usize) -> Vec<SimDev> {
    (0..n)
        .map(|i| SimDev::new(DISK_LEN, substream(seed, &format!("cfg-dev-{i}"))))
        .collect()
}

fn disk_meta_uuid(meta: &ArrayMeta, idx: usize) -> ferraid_core::meta::MetaPartUuid {
    meta.members[idx]
        .meta_part_uuid
        .expect("disk meta_part_uuid")
}

fn replicas(devs: &[SimDev], meta: &ArrayMeta) -> Vec<(SimDev, ReplicaId)> {
    assert_eq!(devs.len(), meta.members.len());
    devs.iter()
        .enumerate()
        .map(|(i, d)| (d.clone(), ReplicaId::Disk(disk_meta_uuid(meta, i))))
        .collect()
}

fn replicas_range(
    devs: &[SimDev],
    meta: &ArrayMeta,
    range: std::ops::Range<usize>,
) -> Vec<(SimDev, ReplicaId)> {
    range
        .map(|i| (devs[i].clone(), ReplicaId::Disk(disk_meta_uuid(meta, i))))
        .collect()
}

fn replicas_by_indices(
    devs: &[SimDev],
    meta: &ArrayMeta,
    indices: &[usize],
) -> Vec<(SimDev, ReplicaId)> {
    indices
        .iter()
        .map(|&i| (devs[i].clone(), ReplicaId::Disk(disk_meta_uuid(meta, i))))
        .collect()
}

/// Apply a deterministic, guaranteed-distinct valid mutation to `ArrayMeta`
/// without resurrecting any retired (`Failed`) member.
fn apply_random_edit(meta: &mut ArrayMeta, rng: &mut ChaCha8Rng, edit_id: u64) {
    let kind: u8 = rng.random_range(0..4);
    match kind {
        0 => {
            meta.array_name = PoolName::new(format!("pool-e{edit_id}-{}", rng.random::<u32>()))
                .expect("valid pool name");
        }
        1 => {
            let fill = (b'a' + (edit_id % 26) as u8) as char;
            let prefix = format!("wide-e{edit_id}-");
            let pad_len = (64 - prefix.len()).min(32);
            let mut name = prefix;
            name.extend(std::iter::repeat_n(fill, pad_len));
            meta.array_name = PoolName::new(name).expect("valid pool name");
        }
        2 => {
            let parity_indices: Vec<usize> = meta
                .members
                .iter()
                .enumerate()
                .filter(|(_, m)| m.role() == MemberRole::Parity)
                .map(|(idx, _)| idx)
                .collect();
            let idx = parity_indices[rng.random_range(0..parity_indices.len())];
            if let MemberRoleSpec::Parity { parity_epoch, .. } = &mut meta.members[idx].role_spec {
                *parity_epoch += 1;
            }
            meta.array_name =
                PoolName::new(format!("epoch-e{edit_id}-m{idx}")).expect("valid pool name");
        }
        _ => {
            for m in &mut meta.members {
                if m.role() == MemberRole::Parity {
                    m.usable_bytes += 4096;
                }
            }
            meta.array_name = PoolName::new(format!("grow-e{edit_id}")).expect("valid pool name");
        }
    }
    debug_assert_eq!(meta.validate(), Ok(()));
}

// ============================================================================
// 1. Multi-seed ConfigMirror chaos fuzzer (128 seeds, 3..=7 disks)
// ============================================================================

#[test]
fn multi_seed_config_mirror_chaos() {
    const SEEDS: u64 = 128;

    let _seed = sim_test_seed("multi_seed_config_mirror_chaos");
    for case_idx in 0..SEEDS {
        let seed = _seed.derived(case_idx);
        let mut rng = substream(seed, "config_chaos.driver");
        let n_disks: usize = rng.random_range(3..=7);
        let n_parity: usize = rng.random_range(1..=2.min(n_disks - 1));
        let n_data = n_disks - n_parity;

        let devs = make_devs(seed, n_disks);
        let init_meta = make_initial_meta(seed, n_data, n_parity);
        let array_guid = init_meta.array_guid;

        let mut ex = SimExecutor::from_seed(seed);
        let mut mirror = drive(
            &mut ex,
            ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
        )
        .unwrap_or_else(|e| panic!("seed {seed}: format failed: {e}"));

        let mut seqno_model: BTreeMap<u64, ArrayMeta> = BTreeMap::new();
        seqno_model.insert(1, init_meta.clone());
        let mut expected_next_seqno: u64 = 2;
        let mut committed_seqno: u64 = 1;

        let mut active: Vec<usize> = (0..n_disks).collect();
        let mut zombies: Vec<usize> = Vec::new();
        let mut edit_id: u64 = 1;

        let rounds: usize = rng.random_range(12..=20);
        for round in 0..rounds {
            let op: u8 = rng.random_range(0..10);

            match op {
                // Clean committed update across active disks.
                0..=2 => {
                    edit_id += 1;
                    let mut preview = mirror.current();
                    let mut edit_rng = substream(seed, &format!("edit-{round}-{edit_id}"));
                    apply_random_edit(&mut preview, &mut edit_rng, edit_id);
                    let expected_meta = preview.clone();

                    let allocated = expected_next_seqno;
                    expected_next_seqno += 1;
                    seqno_model.insert(allocated, expected_meta.clone());

                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let res = drive(&mut ex, async move {
                        m_ref
                            .update(|m| {
                                *m = expected_meta;
                            })
                            .await
                    });
                    mirror = m_rc.into_inner();

                    let got = res.unwrap_or_else(|e| {
                        panic!("seed {seed} round {round}: clean update failed: {e}")
                    });
                    assert_eq!(got, allocated, "seed {seed} round {round}: seqno mismatch");
                    committed_seqno = got;
                }

                // Partial failure mid-fanout (fatal or transient) -> eject Failed disk
                // or keep and resync via follow-up commit.
                3..=6 => {
                    let victim_pos = if active.len() > 1 && rng.random_bool(0.75) {
                        rng.random_range(1..active.len())
                    } else {
                        0
                    };
                    let victim_disk = active[victim_pos];
                    let transient = rng.random_bool(0.5);
                    let fail_kind = if rng.random_bool(0.65) {
                        OpKind::Write
                    } else {
                        OpKind::Flush
                    };
                    devs[victim_disk].push_fault(fail_kind, FaultAction::ErrIo { transient });

                    edit_id += 1;
                    let mut preview = mirror.current();
                    let mut edit_rng = substream(seed, &format!("partial-{round}-{edit_id}"));
                    apply_random_edit(&mut preview, &mut edit_rng, edit_id);
                    let attempted_meta = preview.clone();

                    let allocated = expected_next_seqno;
                    expected_next_seqno += 1;
                    seqno_model.insert(allocated, attempted_meta.clone());

                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let res = drive(&mut ex, async move {
                        m_ref
                            .update_reporting_failed(|m| {
                                *m = attempted_meta;
                            })
                            .await
                    });
                    mirror = m_rc.into_inner();

                    match res {
                        ConfigUpdateOutcome::Committed {
                            seqno,
                            durable_replicas,
                            ref failed,
                            ..
                        } => {
                            assert_eq!(seqno, allocated);
                            assert_eq!(durable_replicas, active.len() - 1);
                            assert!(matches!(
                                failed.as_slice(),
                                [(
                                    Some(FailedReplica {
                                        index,
                                        id: ReplicaId::Disk(_),
                                    }),
                                    ConfigStoreError::Dev(_),
                                )] if *index == victim_pos
                            ));
                        }
                        other => {
                            panic!(
                                "seed {seed} round {round}: expected Committed with 1 failed disk ({victim_pos}), got {other:?}"
                            );
                        }
                    }

                    devs[victim_disk].clear_faults();

                    // If fatal and >= 3 active remain, eject `victim_disk` and mark it
                    // `Failed` in the follow-up commit (like the real coordinator).
                    // Otherwise keep it in `active` so the follow-up commit brings it
                    // directly up to date with `expected_next_seqno`.
                    let mut retired_disk: Option<usize> = None;
                    if !transient && active.len() > 2 && rng.random_bool(0.7) {
                        if rng.random_bool(0.5) {
                            mirror.retain_replicas(|i| i != victim_pos);
                            let removed = active.remove(victim_pos);
                            zombies.push(removed);
                            retired_disk = Some(removed);
                        } else {
                            let removed = active.remove(victim_pos);
                            zombies.push(removed);
                            retired_disk = Some(removed);
                            mirror.set_replicas(replicas_by_indices(&devs, &init_meta, &active));
                        }
                    } else if rng.random_bool(0.3) {
                        mirror.set_replicas(replicas_by_indices(&devs, &init_meta, &active));
                    }

                    edit_id += 1;
                    let mut preview = mirror.current();
                    let mut edit_rng = substream(seed, &format!("followup-{round}-{edit_id}"));
                    apply_random_edit(&mut preview, &mut edit_rng, edit_id);
                    if let Some(rd) = retired_disk {
                        preview.members[rd].state = MemberState::Failed;
                    }
                    let followup_meta = preview.clone();

                    let allocated = expected_next_seqno;
                    expected_next_seqno += 1;
                    seqno_model.insert(allocated, followup_meta.clone());

                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let res = drive(&mut ex, async move {
                        m_ref
                            .update(|m| {
                                *m = followup_meta;
                            })
                            .await
                    });
                    mirror = m_rc.into_inner();
                    let got = res.unwrap_or_else(|e| {
                        panic!("seed {seed} round {round}: follow-up update failed: {e}")
                    });
                    assert_eq!(got, allocated);
                    committed_seqno = got;
                }

                // Mid-update randomized power cut + reboot assembly WITH zombies & write traps!
                _ => {
                    edit_id += 1;
                    let mut preview = mirror.current();
                    let mut edit_rng = substream(seed, &format!("crash-{round}-{edit_id}"));
                    apply_random_edit(&mut preview, &mut edit_rng, edit_id);
                    let inflight_meta = preview.clone();

                    let allocated = expected_next_seqno;
                    seqno_model.insert(allocated, inflight_meta.clone());

                    let m_rc = SimMirror::new(mirror);
                    {
                        let m_ref = m_rc.clone();
                        ex.spawn(async move {
                            let _ = m_ref
                                .update(|m| {
                                    *m = inflight_meta;
                                })
                                .await;
                        });
                    }
                    let crash_steps: u64 = rng.random_range(1..=25);
                    for _ in 0..crash_steps {
                        ex.step();
                    }
                    ex.clear_tasks();
                    drop(m_rc);

                    for &i in &active {
                        devs[i].power_cut();
                    }

                    // Reboot assembly: present ALL disks (active + retired zombies) shuffled.
                    let mut all_indices: Vec<usize> =
                        active.iter().chain(zombies.iter()).copied().collect();
                    for i in (1..all_indices.len()).rev() {
                        let j = rng.random_range(0..=i);
                        all_indices.swap(i, j);
                    }
                    let zombie_snaps: Vec<(usize, Vec<u8>, u64)> = zombies
                        .iter()
                        .map(|&z| {
                            (
                                z,
                                devs[z].durable_snapshot(),
                                devs[z].fault_fires().fatal_eio,
                            )
                        })
                        .collect();
                    let pre_read_fires: Vec<u64> =
                        devs.iter().map(|d| d.fault_fires().fatal_eio).collect();

                    for d in &devs {
                        arm_write_trap(d);
                    }

                    let all_reps = replicas_by_indices(&devs, &init_meta, &all_indices);
                    let mut reassembled = drive(&mut ex, async move {
                        ConfigMirror::read_agree(all_reps, Some(&array_guid)).await
                    })
                    .unwrap_or_else(|e| {
                        panic!("seed {seed} round {round}: post-crash read_agree failed: {e}")
                    });

                    for (idx, d) in devs.iter().enumerate() {
                        assert_eq!(
                            d.fault_fires().fatal_eio,
                            pre_read_fires[idx],
                            "seed {seed} round {round}: read_agree attempted write on disk {idx}"
                        );
                    }

                    let adopted = reassembled.seqno();
                    assert!(
                        adopted >= committed_seqno,
                        "seed {seed} round {round}: seqno regressed {adopted} < {committed_seqno}"
                    );
                    let expected_doc = seqno_model.get(&adopted).unwrap_or_else(|| {
                        panic!("seed {seed} round {round}: unknown adopted seqno {adopted}")
                    });
                    assert_eq!(
                        reassembled.current(),
                        expected_doc.clone(),
                        "seed {seed} round {round}: adopted doc mismatches model for seqno {adopted}"
                    );

                    // Drop write traps ONLY on active disks; zombies stay write-trapped
                    // through `roll_forward` even BEFORE pruning!
                    for &i in &active {
                        clear_write_trap(&devs[i]);
                    }

                    let m_rc = SimMirror::new(reassembled);
                    let m_ref = m_rc.clone();
                    let report = drive(&mut ex, async move { m_ref.roll_forward().await })
                        .unwrap_or_else(|e| {
                            panic!("seed {seed} round {round}: roll_forward failed: {e}")
                        });
                    reassembled = m_rc.into_inner();
                    assert_eq!(report.adopted_seqno, adopted);

                    // `read_agree` already excluded retired zombie disks from `reassembled`.
                    let active_set: Vec<usize> = all_indices
                        .iter()
                        .copied()
                        .filter(|i| !zombies.contains(i))
                        .collect();
                    assert_eq!(
                        reassembled.total_replicas(),
                        active_set.len(),
                        "seed {seed} round {round}: read_agree must exclude retired zombies"
                    );
                    active = active_set;
                    mirror = reassembled;

                    for (z, snap, fires_before) in zombie_snaps {
                        assert_eq!(
                            devs[z].fault_fires().fatal_eio,
                            fires_before,
                            "seed {seed} round {round}: roll_forward tried to write zombie disk {z}"
                        );
                        assert_eq!(
                            devs[z].durable_snapshot(),
                            snap,
                            "seed {seed} round {round}: zombie disk {z} mutated"
                        );
                        clear_write_trap(&devs[z]);
                    }

                    for &i in &active {
                        let dev = devs[i].clone();
                        let doc =
                            drive(
                                &mut ex,
                                async move { read_best(&dev, Some(&array_guid)).await },
                            )
                            .expect("read_best ok")
                            .expect("active disk must have valid slot");
                        assert_eq!(doc.seqno, adopted);
                        assert_eq!(doc.meta, expected_doc.clone());
                    }

                    committed_seqno = adopted;
                    assert!(mirror.next_seqno() > adopted);
                    expected_next_seqno = mirror.next_seqno();
                }
            }
        }

        let all_reps = replicas(&devs, &init_meta);
        let final_agree = drive(&mut ex, async move {
            ConfigMirror::read_agree(all_reps, Some(&array_guid)).await
        })
        .unwrap_or_else(|e| panic!("seed {seed}: final read_agree failed: {e}"));
        assert_eq!(final_agree.seqno(), committed_seqno);
        assert_eq!(
            final_agree.current(),
            seqno_model.get(&committed_seqno).unwrap().clone()
        );
    }
}

// ============================================================================
// 2. Skipped seqnos + torn slot writes (live fallback slot never clobbered)
// ============================================================================

#[test]
fn skipped_seqnos_and_torn_slot_writes_preserve_sole_live_slot() {
    // Test all three write paths when a disk's live slot is slot 1 (seqno 1,
    // epoch 2) and the next write carries an ODD seqno (seqno 3, so naive
    // `seqno % 2 == 1` would overwrite slot 1!):
    //   Mode 0: cached `AbPair` in `ConfigMirror::update` after skipped seqno 2
    //   Mode 1: reset `AbPair` cache via `set_replicas` (lazy probe) after skipped seqno 2
    //   Mode 2: `force_adopt` onto stale disks at seqno 1 (slot 1 live) from seqno 2 -> 3
    let _seed = sim_test_seed("skipped_seqnos_and_torn_slot_writes_preserve_sole_live_slot");
    for mode in 0..3u8 {
        let seed = _seed.derived(mode as u64);
        let init_meta = make_initial_meta(seed, 2, 1);
        let array_guid = init_meta.array_guid;

        let mut new_meta = init_meta.clone();
        new_meta.array_name =
            PoolName::new(format!("seq3-{}", "Z".repeat(32))).expect("valid pool name");

        let total_steps = {
            let devs = make_devs(seed, 3);
            let mut ex = SimExecutor::from_seed(seed);
            let mut mirror = drive(
                &mut ex,
                ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
            )
            .expect("format");
            let step_start = match mode {
                0 | 1 => {
                    for d in &devs {
                        d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                    }
                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let err = drive(&mut ex, async move {
                        m_ref
                            .update(|m| {
                                m.array_name =
                                    PoolName::new("failed-seq2").expect("valid pool name")
                            })
                            .await
                    });
                    assert!(err.is_err());
                    for d in &devs {
                        d.clear_faults();
                    }
                    mirror = m_rc.into_inner();
                    if mode == 1 {
                        mirror.set_replicas(replicas(&devs, &init_meta));
                    }
                    let start = ex.step_count();
                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let nm = new_meta.clone();
                    let s = drive(&mut ex, async move { m_ref.update(|m| *m = nm).await })
                        .expect("seqno 3 update");
                    assert_eq!(s, 3);
                    let _ = m_rc;
                    start
                }
                _ => {
                    // Disk 0 commits seqno 2 (`new_meta`), then `force_adopt` writes seqno 3
                    // onto disks 1 & 2 whose live slot is slot 1 (seqno 1).
                    mirror.retain_replicas(|i| i == 0);
                    let m_rc = SimMirror::new(mirror);
                    let m_ref = m_rc.clone();
                    let nm = new_meta.clone();
                    let s2 = drive(&mut ex, async move { m_ref.update(|m| *m = nm).await })
                        .expect("disk 0 commits seqno 2");
                    assert_eq!(s2, 2);
                    drop(m_rc);

                    let d0_doc = drive(&mut ex, {
                        let d = devs[0].clone();
                        async move { read_best(&d, Some(&array_guid)).await }
                    })
                    .unwrap()
                    .unwrap();
                    let start = ex.step_count();
                    let reps: Vec<_> = replicas(&devs, &init_meta)
                        .into_iter()
                        .map(|(d, id)| (d, id, ()))
                        .collect();
                    let forced = drive(&mut ex, async move {
                        ConfigMirror::force_adopt(reps, &d0_doc, 0).await
                    })
                    .expect("force_adopt");
                    assert_eq!(forced.seqno(), 3);
                    start
                }
            };
            ex.step_count() - step_start
        };
        assert!(total_steps >= 3, "mode {mode}: expected multi-step op");

        let tear_masks: &[fn(u64) -> bool] = &[
            |_| false,
            |s| s % 2 == 0,
            |s| s % 2 == 1,
            |s| s % 8 < 4,
            |s| s % 8 >= 4,
            |_| true,
        ];

        for cut in 0..=total_steps {
            for (mask_idx, &keep) in tear_masks.iter().enumerate() {
                let devs = make_devs(seed, 3);
                let mut ex = SimExecutor::from_seed(seed);
                let mut mirror = drive(
                    &mut ex,
                    ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
                )
                .expect("format");

                let init_snaps: Vec<Vec<u8>> = devs.iter().map(|d| d.durable_snapshot()).collect();

                let _hold = match mode {
                    0 | 1 => {
                        for d in &devs {
                            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                        }
                        let m_rc = SimMirror::new(mirror);
                        let m_ref = m_rc.clone();
                        let _ = drive(&mut ex, async move {
                            m_ref
                                .update(|m| {
                                    m.array_name =
                                        PoolName::new("failed-seq2").expect("valid pool name")
                                })
                                .await
                        });
                        for d in &devs {
                            d.clear_faults();
                        }
                        mirror = m_rc.into_inner();
                        if mode == 1 {
                            mirror.set_replicas(replicas(&devs, &init_meta));
                        }
                        let m_rc = SimMirror::new(mirror);
                        let m_ref = m_rc.clone();
                        let nm = new_meta.clone();
                        ex.spawn(async move {
                            let _ = m_ref.update(|m| *m = nm).await;
                        });
                        Some(m_rc)
                    }
                    _ => {
                        mirror.retain_replicas(|i| i == 0);
                        let m_rc = SimMirror::new(mirror);
                        let m_ref = m_rc.clone();
                        let nm = new_meta.clone();
                        let s2 = drive(&mut ex, async move { m_ref.update(|m| *m = nm).await })
                            .expect("disk 0 commits seqno 2");
                        assert_eq!(s2, 2);
                        drop(m_rc);

                        let d0_doc = drive(&mut ex, {
                            let d = devs[0].clone();
                            async move { read_best(&d, Some(&array_guid)).await }
                        })
                        .unwrap()
                        .unwrap();
                        let reps: Vec<_> = replicas(&devs, &init_meta)
                            .into_iter()
                            .map(|(d, id)| (d, id, ()))
                            .collect();
                        ex.spawn(async move {
                            let _ = ConfigMirror::force_adopt(reps, &d0_doc, 0).await;
                        });
                        None
                    }
                };

                for _ in 0..cut {
                    ex.step();
                }
                ex.clear_tasks();
                drop(_hold);

                for d in &devs {
                    d.power_cut_deterministic(keep);
                }

                let check_disks: &[usize] = if mode == 2 { &[1, 2] } else { &[0, 1, 2] };
                for &di in check_disks {
                    let dev = devs[di].clone();
                    let best = drive(&mut ex, async move {
                        read_best_with_slot(&dev, Some(&array_guid)).await
                    })
                    .expect("read_best_with_slot ok");

                    let (doc, live_slot) = best.unwrap_or_else(|| {
                        panic!(
                            "mode {mode} cut {cut} mask {mask_idx} disk {di}: live slot clobbered!"
                        )
                    });
                    match doc.seqno {
                        1 => {
                            assert_eq!(live_slot, 1);
                            assert_eq!(doc.meta, init_meta);
                        }
                        3 => {
                            assert_eq!(
                                live_slot, 0,
                                "mode {mode} cut {cut} mask {mask_idx} disk {di}: seqno 3 MUST land in slot 0 (1 - 1)"
                            );
                            assert_eq!(doc.meta, new_meta);
                        }
                        other => panic!("unexpected seqno {other}"),
                    }

                    let slot1_start = CONFIG_SLOT_BYTES as usize;
                    let slot1_end = CONFIG_MIN_BYTES as usize;
                    let after_snap = devs[di].durable_snapshot();
                    assert_eq!(
                        &after_snap[slot1_start..slot1_end],
                        &init_snaps[di][slot1_start..slot1_end],
                        "mode {mode} cut {cut} mask {mask_idx} disk {di}: slot 1 was overwritten!"
                    );
                }
            }
        }
    }
}

// ============================================================================
// 3. Zombie ejected disks: write-trapped & cannot resurrect even as majority
// ============================================================================

#[test]
fn zombie_ejected_disks_never_written_and_never_resurrect() {
    let _seed = sim_test_seed("zombie_ejected_disks_never_written_and_never_resurrect");
    for case_idx in 0..32u64 {
        let seed = _seed.derived(case_idx);
        let mut rng = substream(seed, "zombie_chaos");
        let n_disks: usize = rng.random_range(4..=7);
        let devs = make_devs(seed, n_disks);
        let init_meta = make_initial_meta(seed, n_disks - 1, 1);
        let array_guid = init_meta.array_guid;

        let mut ex = SimExecutor::from_seed(seed);
        let mut mirror = drive(
            &mut ex,
            ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
        )
        .expect("format");

        // Eject a strict MAJORITY of disks at staggered historical seqnos so that
        // zombies outnumber live disks (e.g., 5 zombies vs 1 or 2 live disks).
        let n_zombies = rng.random_range((n_disks / 2 + 1)..n_disks);
        let mut live: Vec<usize> = (0..n_disks).collect();
        let mut zombies: Vec<usize> = Vec::new();
        let mut edit_id = 1u64;

        for z_step in 0..n_zombies {
            let bumps: usize = rng.random_range(1..=2);
            for _ in 0..bumps {
                edit_id += 1;
                let mut next = mirror.current();
                next.array_name =
                    PoolName::new(format!("pool-z{z_step}-e{edit_id}")).expect("valid pool name");
                let m_rc = SimMirror::new(mirror);
                let m_ref = m_rc.clone();
                drive(&mut ex, async move { m_ref.update(|m| *m = next).await }).expect("update");
                mirror = m_rc.into_inner();
            }

            let pick_pos = rng.random_range(0..live.len());
            let disk_idx = live.remove(pick_pos);
            zombies.push(disk_idx);
            mirror.retain_replicas(|i| i != pick_pos);

            let ejected_guid = init_meta.members[disk_idx].part_uuid;
            let m_rc = SimMirror::new(mirror);
            let m_ref = m_rc.clone();
            drive(&mut ex, async move {
                m_ref
                    .update(|m| {
                        if let Some(mm) = m.members.iter_mut().find(|x| x.part_uuid == ejected_guid)
                        {
                            mm.state = MemberState::Failed;
                        }
                        m.array_name = PoolName::new(format!("after-eject-{z_step}"))
                            .expect("valid pool name");
                    })
                    .await
            })
            .expect("mark failed");
            mirror = m_rc.into_inner();
        }

        // Leave one live disk (if >= 2 live) behind by 1 committed seqno to force real roll-forward.
        if live.len() >= 2 {
            mirror.retain_replicas(|i| i + 1 < live.len());
            let m_rc = SimMirror::new(mirror);
            let m_ref = m_rc.clone();
            drive(&mut ex, async move {
                m_ref
                    .update(|m| {
                        m.array_name = PoolName::new("torn-live-final").expect("valid pool name")
                    })
                    .await
            })
            .expect("commit on live[0..len-1]");
            mirror = m_rc.into_inner();
        }
        let expected_seqno = mirror.seqno();
        drop(mirror);

        let zombie_snaps: Vec<(usize, Vec<u8>)> = zombies
            .iter()
            .map(|&z| {
                arm_write_trap(&devs[z]);
                (z, devs[z].durable_snapshot())
            })
            .collect();

        for &l in &live {
            arm_write_trap(&devs[l]);
        }

        let mut order: Vec<usize> = (0..n_disks).collect();
        for i in (1..order.len()).rev() {
            let j = rng.random_range(0..=i);
            order.swap(i, j);
        }

        let reps = replicas_by_indices(&devs, &init_meta, &order);
        let mut assembled = drive(&mut ex, async move {
            ConfigMirror::read_agree(reps, Some(&array_guid)).await
        })
        .unwrap_or_else(|e| panic!("seed {seed}: read_agree failed: {e}"));

        assert_eq!(
            assembled.seqno(),
            expected_seqno,
            "seed {seed}: stale zombie majority must never out-vote newer live disk"
        );
        for d in &devs {
            assert_eq!(
                d.fault_fires().fatal_eio,
                0,
                "seed {seed}: read_agree issued a write/flush"
            );
        }

        // Un-trap ONLY live disks; zombies remain write-trapped through `roll_forward`
        // EVEN WITHOUT `retain_replicas`, proving `read_agree_tagged` ignores retired disks!
        for &l in &live {
            clear_write_trap(&devs[l]);
        }

        let m_rc = SimMirror::new(assembled);
        let m_ref = m_rc.clone();
        let report = drive(&mut ex, async move { m_ref.roll_forward().await })
            .unwrap_or_else(|e| panic!("seed {seed}: roll_forward failed: {e}"));
        assembled = m_rc.into_inner();
        assert_eq!(report.adopted_seqno, expected_seqno);
        if live.len() >= 2 {
            assert!(report.torn_adopted);
            assert_eq!(report.repropagated.len(), 1);
        }

        // `read_agree` already excluded retired/failed zombie disks from the
        // mirror, so `disk_count()` / `total_replicas()` only cover `live` and
        // a direct post-assembly `update()` never touches zombie disks.
        assert_eq!(assembled.disk_count(), live.len());
        assert_eq!(assembled.total_replicas(), live.len());
        let m_rc = SimMirror::new(assembled);
        let m_ref = m_rc.clone();
        let post_seq = drive(&mut ex, async move {
            m_ref
                .update(|m| {
                    m.array_name = PoolName::new("post-assembly-ok").expect("valid pool name")
                })
                .await
        })
        .expect("post-assembly update");
        assert_eq!(post_seq, expected_seqno + 1);
        drop(m_rc);

        for (z, snap) in zombie_snaps {
            assert_eq!(
                devs[z].fault_fires().fatal_eio,
                0,
                "seed {seed}: write trap fired on excluded zombie disk {z}!"
            );
            assert_eq!(
                devs[z].durable_snapshot(),
                snap,
                "seed {seed}: zombie disk {z} durable image changed!"
            );
        }
    }
}

// ============================================================================
// 4. True split-brain detection (`ConfigStoreError::Diverged`)
// ============================================================================

#[test]
fn split_brain_partitions_detected_as_diverged() {
    let _seed = sim_test_seed("split_brain_partitions_detected_as_diverged");
    for case_idx in 0..24u64 {
        let seed = _seed.derived(case_idx);
        let mut rng = substream(seed, "split_brain");
        let n_disks: usize = rng.random_range(4..=7);
        let split = rng.random_range(1..n_disks);
        let devs = make_devs(seed, n_disks);
        let init_meta = make_initial_meta(seed, n_disks - 1, 1);
        let array_guid = init_meta.array_guid;

        let mut ex = SimExecutor::from_seed(seed);
        let _ = drive(
            &mut ex,
            ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
        )
        .expect("format");

        let pa_reps = replicas_range(&devs, &init_meta, 0..split);
        let part_a = drive(&mut ex, async move {
            ConfigMirror::read_agree(pa_reps, Some(&array_guid)).await
        })
        .expect("part A agree");
        let pb_reps = replicas_range(&devs, &init_meta, split..n_disks);
        let part_b = drive(&mut ex, async move {
            ConfigMirror::read_agree(pb_reps, Some(&array_guid)).await
        })
        .expect("part B agree");

        let steps: usize = rng.random_range(1..=4);
        let a_rc = SimMirror::new(part_a);
        let b_rc = SimMirror::new(part_b);

        for k in 0..steps {
            let mut meta_a = a_rc.current();
            let mut meta_b = b_rc.current();
            match (case_idx + k as u64) % 3 {
                0 => {
                    meta_a.array_name =
                        PoolName::new(format!("brain-A-{seed}-{k}")).expect("valid pool name");
                    meta_b.array_name =
                        PoolName::new(format!("brain-B-{seed}-{k}")).expect("valid pool name");
                }
                1 => {
                    meta_a.members[0].state = MemberState::Failed;
                    meta_b.members[1].state = MemberState::Failed;
                }
                _ => {
                    meta_a.members[0].usable_bytes += 4096;
                    meta_b.members[1].usable_bytes += 8192;
                }
            }
            let ar = a_rc.clone();
            let br = b_rc.clone();
            let sa = drive(&mut ex, async move { ar.update(|m| *m = meta_a).await }).unwrap();
            let sb = drive(&mut ex, async move { br.update(|m| *m = meta_b).await }).unwrap();
            assert_eq!(sa, sb);
        }
        let conflict_seqno = a_rc.seqno();
        drop(a_rc);
        drop(b_rc);

        for d in &devs {
            arm_write_trap(d);
        }
        let all_p = replicas(&devs, &init_meta);
        let res = drive(&mut ex, async move {
            ConfigMirror::read_agree(all_p, Some(&array_guid)).await
        });
        match res {
            Err(ConfigStoreError::Diverged { seqno, replicas }) => {
                assert_eq!(seqno, conflict_seqno, "seed {seed}: wrong diverged seqno");
                assert_eq!(replicas.len(), n_disks);
            }
            Ok(_) => panic!("seed {seed}: split brain MUST return Diverged, not Ok"),
            Err(other) => panic!("seed {seed}: expected Diverged, got {other:?}"),
        }
        for d in &devs {
            assert_eq!(d.fault_fires().fatal_eio, 0, "read_agree wrote on Diverged");
            clear_write_trap(d);
        }
    }

    // Contrast: two partitions that independently committed IDENTICAL content at
    // equal seqno (even with different SealedPage epochs) are NOT diverged!
    let seed = _seed.derived(0x100);
    let devs = make_devs(seed, 4);
    let init_meta = make_initial_meta(seed, 3, 1);
    let array_guid = init_meta.array_guid;
    let mut ex = SimExecutor::from_seed(seed);
    let _ = drive(
        &mut ex,
        ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
    )
    .expect("format");

    let mut same_next = init_meta.clone();
    same_next.array_name = PoolName::new("identical-content").expect("valid pool name");

    let pa_reps = replicas_range(&devs, &init_meta, 0..2);
    let pa = SimMirror::new(
        drive(&mut ex, async move {
            ConfigMirror::read_agree(pa_reps, Some(&array_guid)).await
        })
        .unwrap(),
    );
    let pb_reps = replicas_range(&devs, &init_meta, 2..4);
    let pb = SimMirror::new(
        drive(&mut ex, async move {
            ConfigMirror::read_agree(pb_reps, Some(&array_guid)).await
        })
        .unwrap(),
    );
    let n1 = same_next.clone();
    let n2 = same_next.clone();
    let pa2 = pa.clone();
    let pb2 = pb.clone();
    drive(&mut ex, async move { pa2.update(|m| *m = n1).await }).unwrap();
    drive(&mut ex, async move { pb2.update(|m| *m = n2).await }).unwrap();
    drop(pa);
    drop(pb);

    let all_p = replicas(&devs, &init_meta);
    let agreed = drive(&mut ex, async move {
        ConfigMirror::read_agree(all_p, Some(&array_guid)).await
    })
    .expect("identical content at equal seqno must agree");
    assert_eq!(agreed.seqno(), 2);
    assert_eq!(agreed.current(), same_next);
}

// ============================================================================
// 5. Exhaustive power-cut crash sweeps mid-update() & mid-roll_forward()
// ============================================================================

#[test]
fn exhaustive_power_cut_sweep_mid_update_and_mid_roll_forward() {
    let _seed = sim_test_seed("exhaustive_power_cut_sweep_mid_update_and_mid_roll_forward");
    let seed = _seed.get();
    let init_meta = make_initial_meta(seed, 3, 1);
    let array_guid = init_meta.array_guid;

    let mut next_meta = init_meta.clone();
    next_meta.array_name =
        PoolName::new(format!("sweep-{}", "Q".repeat(32))).expect("valid pool name");

    // --- Part A: Exhaustive mid-update() crash sweep ---
    let update_steps = {
        let devs = make_devs(seed, 4);
        let mut ex = SimExecutor::from_seed(seed);
        let m = SimMirror::new(
            drive(
                &mut ex,
                ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
            )
            .unwrap(),
        );
        let start = ex.step_count();
        let m2 = m.clone();
        let nm = next_meta.clone();
        drive(&mut ex, async move { m2.update(|x| *x = nm).await }).unwrap();
        ex.step_count() - start
    };
    assert!(update_steps >= 4);

    let mut saw_old = 0usize;
    let mut saw_new = 0usize;
    let mut saw_torn_adopted = 0usize;

    for cut in 0..=update_steps {
        let devs = make_devs(seed ^ cut.wrapping_mul(0x9E37), 4);
        let mut ex = SimExecutor::from_seed(seed);
        let m = SimMirror::new(
            drive(
                &mut ex,
                ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
            )
            .unwrap(),
        );
        {
            let m2 = m.clone();
            let nm = next_meta.clone();
            ex.spawn(async move {
                let _ = m2.update(|x| *x = nm).await;
            });
        }
        for _ in 0..cut {
            ex.step();
        }
        ex.clear_tasks();
        drop(m);

        for d in &devs {
            d.power_cut();
        }

        let all_p = replicas(&devs, &init_meta);
        let (assembled, report) = drive(&mut ex, async move {
            ConfigMirror::assemble(all_p, Some(&array_guid)).await
        })
        .unwrap_or_else(|e| panic!("mid-update cut {cut}: assemble failed: {e}"));

        match assembled.seqno() {
            1 => {
                assert_eq!(assembled.current(), init_meta);
                saw_old += 1;
            }
            2 => {
                assert_eq!(assembled.current(), next_meta);
                saw_new += 1;
                if report.torn_adopted {
                    saw_torn_adopted += 1;
                }
            }
            other => panic!("mid-update cut {cut}: unexpected seqno {other}"),
        }

        let expected_seq = assembled.seqno();
        let expected_meta = assembled.current();
        for (i, d) in devs.iter().enumerate() {
            let dev = d.clone();
            let doc = drive(
                &mut ex,
                async move { read_best(&dev, Some(&array_guid)).await },
            )
            .unwrap()
            .unwrap_or_else(|| panic!("cut {cut} disk {i}: missing config after assemble"));
            assert_eq!(doc.seqno, expected_seq);
            assert_eq!(doc.meta, expected_meta);
        }
    }
    assert!(saw_old > 0 && saw_new > 0 && saw_torn_adopted > 0);

    // --- Part B: Exhaustive mid-roll_forward() crash-during-recovery sweep ---
    let setup_torn_state = |run_seed: u64| -> (Vec<SimDev>, SimExecutor) {
        let devs = make_devs(run_seed, 4);
        let mut ex = SimExecutor::from_seed(run_seed);
        let mut mirror = drive(
            &mut ex,
            ConfigMirror::format(replicas(&devs, &init_meta), init_meta.clone()),
        )
        .unwrap();
        // Commit seqno 2 on disk 0 only so disks 1..4 remain at seqno 1 (slot 1 live).
        mirror.retain_replicas(|i| i == 0);
        let m = SimMirror::new(mirror);
        let m2 = m.clone();
        let nm = next_meta.clone();
        assert_eq!(
            drive(&mut ex, async move { m2.update(|x| *x = nm).await }).unwrap(),
            2
        );
        drop(m);
        (devs, ex)
    };

    let rf_steps = {
        let (devs, mut ex) = setup_torn_state(seed);
        let all_p = replicas(&devs, &init_meta);
        let m = SimMirror::new(
            drive(&mut ex, async move {
                ConfigMirror::read_agree(all_p, Some(&array_guid)).await
            })
            .unwrap(),
        );
        assert_eq!(m.seqno(), 2);
        let start = ex.step_count();
        let m2 = m.clone();
        let rep = drive(&mut ex, async move { m2.roll_forward().await }).unwrap();
        assert_eq!(rep.repropagated, vec![1, 2, 3]);
        ex.step_count() - start
    };
    assert!(rf_steps > 3);

    for cut in 0..=rf_steps {
        let (devs, mut ex) = setup_torn_state(seed ^ cut.wrapping_mul(0x517C));
        let all_p = replicas(&devs, &init_meta);
        let m = SimMirror::new(
            drive(&mut ex, async move {
                ConfigMirror::read_agree(all_p, Some(&array_guid)).await
            })
            .unwrap(),
        );
        {
            let m2 = m.clone();
            ex.spawn(async move {
                let _ = m2.roll_forward().await;
            });
        }
        for _ in 0..cut {
            ex.step();
        }
        ex.clear_tasks();
        drop(m);

        for d in &devs {
            d.power_cut();
        }

        for (i, d) in devs.iter().enumerate() {
            let dev = d.clone();
            let pre = drive(
                &mut ex,
                async move { read_best(&dev, Some(&array_guid)).await },
            )
            .unwrap()
            .unwrap_or_else(|| panic!("rf cut {cut} disk {i}: lost sole valid slot!"));
            assert!(
                pre.seqno == 1 || pre.seqno == 2,
                "rf cut {cut} disk {i}: unexpected seqno {}",
                pre.seqno
            );
        }

        let all_p = replicas(&devs, &init_meta);
        let (final_m, _) = drive(&mut ex, async move {
            ConfigMirror::assemble(all_p, Some(&array_guid)).await
        })
        .unwrap_or_else(|e| panic!("rf cut {cut}: recovery reboot failed: {e}"));
        assert_eq!(
            final_m.seqno(),
            2,
            "rf cut {cut}: seqno must never roll back"
        );
        assert_eq!(final_m.current(), next_meta);

        for (i, d) in devs.iter().enumerate() {
            let dev = d.clone();
            let post = drive(
                &mut ex,
                async move { read_best(&dev, Some(&array_guid)).await },
            )
            .unwrap()
            .unwrap_or_else(|| panic!("rf cut {cut} disk {i}: missing post-assemble"));
            assert_eq!(post.seqno, 2);
            assert_eq!(post.meta, next_meta);
        }
    }
}
