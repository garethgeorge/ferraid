//! Deterministic simulation tests for the 1-phase monotonic A/B mirrored config
//! store (`ferraid_core::config_store`) and [`inspect_config_device`].
//!
//! These drive the real [`DecodedConfigPage`] / [`AbSlot`] / [`ConfigMirror`]
//! protocol over `128 KiB` [`SimDev`]s on the seeded [`SimExecutor`]. The signature
//! tests are the crash ones: a torn slot write (executor crash-point sweep +
//! per-sector torn power cut) must always fall back to a fully-valid previous
//! doc or roll the new one forward — never a mixed/invalid doc — and assembly
//! must re-propagate the adopted doc to every stale active replica (roll-forward,
//! never roll-back).
//!
//! All randomness comes from `substream(master, label)`; no wall clock.

use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, DecodedConfigPage, ReplicaId,
    canonical_meta_hash, read_best, read_both_slots, write_slot,
};
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, SlotInspectStatus, inspect_config_device,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{IntentParams, encode_intent_header_page};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MemberMeta, MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{SimMirror, drive as run_to};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};

/// Unified 2-slot A/B config device length (`128 KiB`).
const DEV_LEN: u64 = CONFIG_MIN_BYTES;

// ---- rig helpers ---------------------------------------------------------

fn guid(seed: u8) -> Guid {
    Guid([seed; 16])
}

fn payload_uuid(seed: u8) -> ferraid_core::meta::PayloadPartUuid {
    ferraid_core::meta::PayloadPartUuid::try_new(guid(seed)).expect("non-zero payload part uuid")
}

fn meta_uuid(seed: u8) -> ferraid_core::meta::MetaPartUuid {
    ferraid_core::meta::MetaPartUuid::try_new(guid(seed)).expect("non-zero meta part uuid")
}

fn pool_guid(seed: u8) -> PoolGuid {
    PoolGuid::try_new(guid(seed)).expect("non-zero pool guid")
}

fn meta_with_members(n_disks: usize) -> ArrayMeta {
    assert!(n_disks >= 2);
    let mut members = Vec::with_capacity(n_disks);
    for i in 0..n_disks - 1 {
        members.push(MemberMeta::new_data(
            payload_uuid((i as u8) + 1),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            2 << 20,
            Some(meta_uuid((i as u8) + 0x41)),
        ));
    }
    members.push(MemberMeta::new_parity(
        payload_uuid(n_disks as u8),
        ParityKind::P,
        MemberState::Ok,
        2 << 20,
        0,
        Some(meta_uuid((n_disks as u8) + 0x40)),
        None,
    ));
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: pool_guid(0xAA),
        array_name: PoolName::new("tank").expect("valid pool name"),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members,
    }
}

fn base_meta() -> ArrayMeta {
    meta_with_members(2)
}

fn make_disks(master: u64, n: usize) -> Vec<SimDev> {
    (0..n)
        .map(|i| SimDev::new(DEV_LEN, substream(master, &format!("cfg-disk-{i}"))))
        .collect()
}

/// Tagged disk replica set over clones of `devs` (SimDev clones share state, so
/// originals stay usable for inspection and crashes). Uses `meta_with_members`'s
/// exact `meta_part_uuid` (`meta_uuid(offset + i + 0x41)`) for each disk.
fn mirror_set_from(devs: &[SimDev], offset: usize) -> Vec<(SimDev, ReplicaId)> {
    devs.iter()
        .enumerate()
        .map(|(i, d)| {
            (
                d.clone(),
                ReplicaId::Disk(meta_uuid(((offset + i) as u8) + 0x41)),
            )
        })
        .collect()
}

fn mirror_set(devs: &[SimDev]) -> Vec<(SimDev, ReplicaId)> {
    mirror_set_from(devs, 0)
}

/// `read_best` on one disk, driven to completion on `ex`.
fn best_of(ex: &mut SimExecutor, dev: &SimDev) -> Option<DecodedConfigPage> {
    let d = dev.clone();
    run_to(ex, async move { read_best(&d, None).await }).expect("read_best is IO-error free here")
}

// ---------------------------------------------------------------------------

/// Test 1: format at seqno 1 on 2 disks, read it back on each, update twice
/// (seqnos 2 and 3), and verify both the best pick and that the seqno-2 doc
/// still validates in its own slot (slot alternation: 3 lives in slot 1,
/// 2 in slot 0 — writing 3 never touched 2).
#[test]
fn slot_roundtrip_and_best_pick() {
    let _seed = sim_test_seed("slot_roundtrip_and_best_pick");
    let master = _seed.get();
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    let mirror = SimMirror::new(
        run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::format(set, base_meta()).await }
        })
        .expect("format succeeds"),
    );
    assert_eq!(mirror.seqno(), 1);
    for (i, dev) in devs.iter().enumerate() {
        let doc = best_of(&mut ex, dev).unwrap_or_else(|| panic!("disk {i} has a doc"));
        assert_eq!(doc.seqno, 1, "disk {i} at seqno 1");
        assert_eq!(doc.meta, base_meta(), "disk {i} content roundtrips");
    }

    // Two committed updates: seqno 2 then 3.
    {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| d.array_name = PoolName::new("tank-v2").expect("valid pool name"))
                .await
        })
        .expect("update to 2");
        assert_eq!(s, 2);
    }
    {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| d.array_name = PoolName::new("tank-v3").expect("valid pool name"))
                .await
        })
        .expect("update to 3");
        assert_eq!(s, 3);
    }
    assert_eq!(mirror.seqno(), 3);
    assert_eq!(mirror.current().array_name, "tank-v3");

    for (i, dev) in devs.iter().enumerate() {
        let doc = best_of(&mut ex, dev).expect("doc present");
        assert_eq!(doc.seqno, 3, "disk {i} best is the newest");
        assert_eq!(doc.meta.array_name, "tank-v3");

        // Slot alternation preserved: seqno 2 (slot 0) is intact while seqno 3 is in slot 1.
        let d = dev.clone();
        let slots = run_to(&mut ex, async move { read_both_slots(&d, None).await })
            .expect("read_both_slots");
        let old = slots[0]
            .as_ref()
            .expect("previous doc still valid in slot 0");
        assert_eq!(old.seqno, 2, "disk {i} slot 0 holds seqno 2");
        assert_eq!(old.meta.array_name, "tank-v2");
    }
}

/// Test 2 (signature): crash-point sweep over a torn update. Baseline seqno 1
/// is durable on 2 disks; an update to seqno 2 is crashed after k executor
/// steps (dropped tasks + per-sector torn power cut, seeded per k). Assembly
/// must adopt EITHER the old doc (1) or the new doc (2), never anything
/// mixed/invalid, and afterwards every disk must read_best the adopted doc.
#[test]
fn torn_slot_write_falls_back() {
    let _seed = sim_test_seed("torn_slot_write_falls_back");
    let master = _seed.get();

    // Measure how many steps a full update takes (one representative run).
    let total_steps = {
        let devs = make_disks(master, 2);
        let mut ex = SimExecutor::from_seed(master);
        let mirror = run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::format(set, base_meta()).await }
        })
        .expect("format");
        let before = ex.step_count();
        let m = SimMirror::new(mirror);
        run_to(&mut ex, async move {
            m.update(|d| d.array_name = PoolName::new("renamed").expect("valid pool name"))
                .await
                .unwrap();
        });
        (ex.step_count() - before) as usize
    };
    assert!(total_steps > 0, "update takes at least one step");

    let mut saw_old = 0usize;
    let mut saw_new = 0usize;

    for k in 0..=total_steps + 2 {
        let seed = master ^ ((k as u64) << 16);
        let devs = make_disks(seed, 2);

        {
            let mut ex = SimExecutor::from_seed(seed);
            let mirror = run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, base_meta()).await }
            })
            .expect("format");
            let m = SimMirror::new(mirror);
            ex.spawn(async move {
                let _ = m
                    .update(|d| d.array_name = PoolName::new("renamed").expect("valid pool name"))
                    .await;
            });
            for _ in 0..k {
                if ex.is_idle() {
                    break;
                }
                ex.step();
            }
            ex.clear_tasks();
            for dev in &devs {
                dev.power_cut();
            }
        }

        let mut ex = SimExecutor::from_seed(seed ^ 0xFF);
        let (mirror, report) = run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::assemble(set, None).await }
        })
        .unwrap_or_else(|e| panic!("k={k}: assemble failed: {e}"));

        let adopted = mirror.current();
        match report.adopted_seqno {
            1 => {
                assert_eq!(adopted.array_name, "tank", "k={k}: old doc is intact");
                saw_old += 1;
            }
            2 => {
                assert_eq!(adopted.array_name, "renamed", "k={k}: new doc is whole");
                saw_new += 1;
            }
            s => panic!("k={k}: impossible adopted seqno {s}"),
        }
        assert_eq!(
            adopted.array_guid,
            pool_guid(0xAA),
            "k={k}: never a foreign doc"
        );

        for (i, dev) in devs.iter().enumerate() {
            let doc = best_of(&mut ex, dev).expect("doc after assemble");
            assert_eq!(
                doc.seqno, report.adopted_seqno,
                "k={k}: disk {i} converged to the adopted seqno"
            );
            assert_eq!(doc.meta, adopted, "k={k}: disk {i} has the adopted content");
        }
    }

    assert!(saw_old > 0, "some crash points fall back to seqno 1");
    assert!(saw_new > 0, "some crash points roll seqno 2 forward");
}

/// Test 3: a disk that missed a single committed update (`S` vs `S+1` with
/// matching `parent_hash`) is rolled forward automatically.
#[test]
fn roll_forward_of_stale_disk() {
    let _seed = sim_test_seed("roll_forward_of_stale_disk");
    let master = _seed.get();
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(3);
    let init_hash = canonical_meta_hash(&init).unwrap();

    run_to(&mut ex, {
        let set = mirror_set(&devs);
        let m = init.clone();
        async move { ConfigMirror::format(set, m).await }
    })
    .expect("format");

    let mut edited = init;
    edited.array_name = PoolName::new("tank-v2").expect("valid pool name");
    for (i, dev) in devs.iter().take(2).enumerate() {
        let d = dev.clone();
        let m = edited.clone();
        run_to(&mut ex, async move {
            write_slot(&d, 0, 2, 3 + i as u64, init_hash, &m).await
        })
        .expect("manual seqno-2 write");
    }

    let (mirror, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("assemble");

    assert_eq!(report.adopted_seqno, 2);
    assert_eq!(
        report.repropagated,
        vec![2],
        "only the stale disk rewritten"
    );
    assert!(report.torn_adopted, "adopted seqno was not on every disk");
    assert_eq!(mirror.current(), edited);

    let doc = best_of(&mut ex, &devs[2]).expect("disk 2 has a doc");
    assert_eq!(doc.seqno, 2, "stale disk rolled forward");
    assert_eq!(doc.meta, edited);
}

/// Test 4: single `parent_hash` & retired-disk rules:
/// - An active (`Ok`) disk lagging by `>= 2` seqnos (seqno 1 vs seqno 5) is
///   refused with `LineageDiverged` (requiring operator `--accept-replica` /
///   `force_adopt`), never silently overriding the newer disks.
/// - A retired (`Failed`) disk lagging by `>= 2` seqnos is ignored directly
///   inside `read_agree_tagged` and never overrides the live disks.
#[test]
fn stale_disk_never_overrides() {
    let _seed = sim_test_seed("stale_disk_never_overrides");
    let master = _seed.get();
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(3);

    // Live pair: disks 0 and 1, updated to seqno 5 (disk 2 still Ok -> lag >= 2).
    let mirror = SimMirror::new(
        run_to(&mut ex, {
            let set = mirror_set(&devs[..2]);
            let m = init.clone();
            async move { ConfigMirror::format(set, m).await }
        })
        .expect("format"),
    );
    for v in 2..=5u64 {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| {
                d.array_name = PoolName::new(format!("tank-v{v}")).expect("valid pool name")
            })
            .await
        })
        .expect("update");
        assert_eq!(s, v);
    }

    // Stale disk 2 only ever saw seqno 1.
    {
        let d = devs[2].clone();
        let m = init.clone();
        run_to(&mut ex, async move {
            write_slot(&d, 0, 1, 1, Hash128::ZERO, &m).await
        })
        .expect("stale format");
    }

    // 1. Active disk lagging by 4 seqnos -> refused with LineageDiverged (never overrides).
    let err = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .err()
    .expect("active disk lagging by >= 2 must fail closed");
    assert!(
        matches!(
            err,
            ConfigStoreError::LineageDiverged {
                older_seq: 1,
                newer_seq: 5,
                ref replicas,
            } if replicas.len() == 3
        ),
        "expected LineageDiverged(1, 5), got {err:?}"
    );

    // 2. Mark disk 2 Failed on live pair (seqno 6) -> stale retired disk 2 is ignored cleanly!
    {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| {
                d.array_name = PoolName::new("tank-v6").expect("valid pool name");
                d.members[2].state = MemberState::Failed;
            })
            .await
        })
        .expect("mark disk 2 failed");
        assert_eq!(s, 6);
    }
    let committed = mirror.current();
    drop(mirror);

    let (assembled, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("retired stale disk must be ignored cleanly");
    assert_eq!(report.adopted_seqno, 6);
    assert!(
        report.repropagated.is_empty(),
        "retired disk 2 must not be rewritten"
    );
    assert_eq!(assembled.current(), committed);
    assert_eq!(best_of(&mut ex, &devs[2]).unwrap().seqno, 1);
}

/// Test 5: two disks presenting the SAME seqno with DIFFERENT content is
/// split brain — assembly refuses with Diverged and structured ReplicaSummary.
#[test]
fn diverged_same_seqno_rejected() {
    let _seed = sim_test_seed("diverged_same_seqno_rejected");
    let master = _seed.get();
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);
    let init = base_meta();
    let init_hash = canonical_meta_hash(&init).unwrap();

    run_to(&mut ex, {
        let set = mirror_set(&devs);
        let m = init.clone();
        async move { ConfigMirror::format(set, m).await }
    })
    .expect("format");

    for (i, dev) in devs.iter().enumerate() {
        let mut m = init.clone();
        m.array_name = PoolName::new(format!("brain-{i}")).expect("valid pool name");
        let d = dev.clone();
        run_to(&mut ex, async move {
            write_slot(&d, 0, 2, 3 + i as u64, init_hash, &m).await
        })
        .expect("divergent write");
    }

    let err = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .err()
    .expect("assemble must fail");
    assert!(
        matches!(
            err,
            ConfigStoreError::Diverged {
                seqno: 2,
                ref replicas
            } if replicas.len() == 2
        ),
        "expected Diverged at seqno 2 with 2 replica summaries, got {err:?}"
    );
}

/// Test 6: fresh blank disks hold no valid slot anywhere -> NoValidConfig.
#[test]
fn no_valid_config_errors() {
    let _seed = sim_test_seed("no_valid_config_errors");
    let master = _seed.get();
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    let err = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .err()
    .expect("blank disks cannot assemble");
    assert!(
        matches!(err, ConfigStoreError::NoValidConfig),
        "expected NoValidConfig, got {err:?}"
    );
}

/// Test 7: `inspect_config_device` roundtrip across Slot A / Slot B; a blank
/// disk reports `Blank`, a bit-flipped page reports `ChecksumMismatch`, and a
/// valid `SealedFrame` of the WRONG `PageRole` (`IntentHeader`) at Slot A
/// reports `Invalid`.
#[test]
fn inspect_config_device_roundtrip_and_rejections() {
    let _seed = sim_test_seed("inspect_config_device_roundtrip_and_rejections");
    let master = _seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let dev = SimDev::new(DEV_LEN, substream(master, "inspect-dev"));
    let meta = base_meta();

    {
        let d = dev.clone();
        let m = meta.clone();
        run_to(&mut ex, async move {
            ConfigMirror::format(vec![(d, ReplicaId::Disk(meta_uuid(0x41)))], m).await
        })
        .expect("format");
    }
    {
        let d = dev.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert!(matches!(
            rep.slots[0],
            SlotInspectStatus::Valid(ref d) if d.seqno == 1 && d.epoch == 1
        ));
        assert!(matches!(
            rep.slots[1],
            SlotInspectStatus::Valid(ref d) if d.seqno == 1 && d.epoch == 2
        ));
    }

    let blank = SimDev::new(DEV_LEN, substream(master, "inspect-blank"));
    {
        let d = blank.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert_eq!(rep.slots[0], SlotInspectStatus::Blank);
        assert_eq!(rep.slots[1], SlotInspectStatus::Blank);
    }

    let mut corrupt_rng = substream(master, "inspect-corruptor");
    dev.corrupt_durable(40, 1, &mut corrupt_rng);
    {
        let d = dev.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert_eq!(rep.slots[0], SlotInspectStatus::ChecksumMismatch);
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(_)));
    }

    let imposter = SimDev::new(DEV_LEN, substream(master, "inspect-imposter"));
    {
        let w = imposter.clone();
        let params = IntentParams::new(guid(0xAA).0, guid(0xAB).0, 16384, 8);
        let bytes = encode_intent_header_page(&params, 1, true).unwrap();
        run_to(&mut ex, async move {
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            buf.as_mut_slice().copy_from_slice(&bytes);
            w.write_at(0, &buf).await.unwrap();
            w.flush().await.unwrap();
        });
        let d = imposter.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert!(
            matches!(rep.slots[0], SlotInspectStatus::Invalid { .. }),
            "non-Config SealedFrame must be rejected by role check: {:?}",
            rep.slots[0]
        );
        assert_eq!(rep.slots[1], SlotInspectStatus::Blank);
    }
}

/// Test 8: a crashed update is not fatal — assembly rolls whichever version
/// won forward, and a fresh update() then lands at adopted+1 on every disk.
#[test]
fn update_survives_crash_then_retry() {
    let _seed = sim_test_seed("update_survives_crash_then_retry");
    let master = _seed.get();

    for k in [1usize, 3, 5, 8] {
        let seed = master ^ ((k as u64) << 20);
        let devs = make_disks(seed, 2);

        {
            let mut ex = SimExecutor::from_seed(seed);
            let mirror = run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, base_meta()).await }
            })
            .expect("format");
            let m = SimMirror::new(mirror);
            ex.spawn(async move {
                let _ = m
                    .update(|d| {
                        d.array_name = PoolName::new("crashed-edit").expect("valid pool name")
                    })
                    .await;
            });
            for _ in 0..k {
                if ex.is_idle() {
                    break;
                }
                ex.step();
            }
            ex.clear_tasks();
            for dev in &devs {
                dev.power_cut();
            }
        }

        let mut ex = SimExecutor::from_seed(seed ^ 0xAB);
        let (mirror, report) = run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::assemble(set, None).await }
        })
        .unwrap_or_else(|e| panic!("k={k}: assemble failed: {e}"));
        let adopted = report.adopted_seqno;
        assert!(
            adopted == 1 || adopted == 2,
            "k={k}: adopted an impossible seqno {adopted}"
        );

        let mirror = SimMirror::new(mirror);
        let new_seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("post-crash").expect("valid pool name"))
                    .await
            })
            .unwrap_or_else(|e| panic!("k={k}: retry update failed: {e}"))
        };
        assert_eq!(new_seq, adopted + 1, "k={k}: retry lands at adopted + 1");
        assert_eq!(mirror.seqno(), new_seq);

        for (i, dev) in devs.iter().enumerate() {
            let doc = best_of(&mut ex, dev).expect("doc");
            assert_eq!(doc.seqno, new_seq, "k={k}: disk {i} at the new seqno");
            assert_eq!(doc.meta.array_name, "post-crash", "k={k}: disk {i} content");
        }
    }
}

/// An `InDoubt` partial update that writes seqno N into disk 0's volatile cache
/// before failing flush MUST NOT reuse seqno N on a subsequent update on the
/// surviving replicas — reusing seqno N creates a same-seqno `Diverged`
/// split-brain even when disk 0 is marked `Failed` in the follow-up commit.
#[test]
fn partial_update_failure_then_different_edit_no_diverged() {
    let _seed = sim_test_seed("partial_update_failure_then_different_edit_no_diverged");
    let master = _seed.get();
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(3);

    let mut mirror = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, init).await }
    })
    .expect("format");
    assert_eq!(mirror.seqno(), 1);

    // Scenario A: `InDoubt` on disk 0 (write succeeds, flush fails) while disks 1 & 2
    // fail write -> RAM stays at 1, `next_seqno` advances to 3.
    devs[0].set_fault_all(OpKind::Flush, FaultAction::ErrIo { transient: false });
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    devs[2].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (mut mirror, out) = run_to(&mut ex, async move {
        let r = mirror
            .update_reporting_failed(|d| {
                d.array_name = PoolName::new("indoubt-A").expect("valid pool name")
            })
            .await;
        (mirror, r)
    });
    assert!(
        matches!(out, ConfigUpdateOutcome::InDoubt { seqno: 2, .. }),
        "expected InDoubt {{ seqno: 2 }}, got {out:?}"
    );
    for d in &devs {
        d.clear_faults();
    }

    // Prune dead disk 0 and commit edit_B marking member 0 Failed on [disk 1, disk 2].
    // Must allocate seqno 3 (never reusing 2), so full reassemble ignores retired disk 0!
    mirror.set_replicas(mirror_set_from(&devs[1..3], 1));
    let seq_b = run_to(&mut ex, async move {
        mirror
            .update(|d| {
                d.array_name = PoolName::new("edit-B").expect("valid pool name");
                d.members[0].state = MemberState::Failed;
            })
            .await
    })
    .expect("edit_B succeeds on [disk 1, disk 2]");
    assert!(seq_b >= 3, "edit_B must allocate seqno >= 3, got {seq_b}");

    let (assembled, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("reopen with retired disk 0 at InDoubt(2) must not return Diverged");
    assert_eq!(report.adopted_seqno, seq_b);
    assert_eq!(assembled.current().array_name, "edit-B");
    for dev in &devs[1..3] {
        let doc = best_of(&mut ex, dev).expect("doc");
        assert_eq!(doc.seqno, seq_b);
        assert_eq!(doc.meta.array_name, "edit-B");
    }
}

/// A/B slot discipline after a skipped seqno: after an aborted update burns
/// seqno 2 (leaving disks holding ONLY seqno 1 in slot 1), the next commit at
/// odd seqno 3 MUST write to slot 0 (`1 - live_slot`), NOT `3 % 2 == 1` —
/// otherwise a torn write destroys a disk's sole valid config copy.
#[test]
fn skipped_seqno_preserves_ab_fallback() {
    let _seed = sim_test_seed("skipped_seqno_preserves_ab_fallback");
    let master = _seed.get();

    // Part 1: clean commit after burned seqno 2 preserves slot 1 (seqno 1) on both disks.
    {
        let devs = make_disks(master, 2);
        let mut ex = SimExecutor::from_seed(master);
        let mirror = SimMirror::new(
            run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, base_meta()).await }
            })
            .expect("format"),
        );

        // Fail BOTH disks on Write -> Aborted (seqno stays 1 in slot 1, next_seqno = 3).
        for d in &devs {
            d.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        }
        {
            let m = mirror.clone();
            let res = run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("burned-seq2").expect("valid pool name"))
                    .await
            });
            assert!(
                matches!(
                    res,
                    Err(ConfigStoreError::Dev(DevError::Io {
                        transient: false,
                        ..
                    }))
                ),
                "expected fatal ConfigStoreError::Dev, got {res:?}"
            );
        }
        for d in &devs {
            d.clear_fault_all(OpKind::Write);
        }

        // Next update MUST skip seqno 2 (>= 3) AND preserve slot 1 fallback.
        let seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("seq3-safe").expect("valid pool name"))
                    .await
            })
            .expect("retry update succeeds")
        };
        assert_eq!(seq, 3, "failed seqno 2 must not be reused, got {seq}");

        let slots = {
            let d = devs[1].clone();
            run_to(&mut ex, async move { read_both_slots(&d, None).await })
                .expect("read_both_slots")
        };
        let d1_slot1 = slots[1]
            .as_ref()
            .expect("disk 1 slot 1 (seqno 1 fallback) must remain intact");
        assert_eq!(d1_slot1.seqno, 1);
        assert_eq!(d1_slot1.meta.array_name, "tank");
        let d1_slot0 = slots[0]
            .as_ref()
            .expect("disk 1 slot 0 must hold the new skipped-seqno doc");
        assert_eq!(d1_slot0.seqno, seq);
        assert_eq!(d1_slot0.meta.array_name, "seq3-safe");
    }

    // Part 2: crash-point sweep tearing the skipped-seqno commit on disk 1.
    for k in 1..=16usize {
        let seed = master ^ ((k as u64) << 16);
        let devs = make_disks(seed, 2);
        let mut ex = SimExecutor::from_seed(seed);
        let mirror = SimMirror::new(
            run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, base_meta()).await }
            })
            .expect("format"),
        );

        for d in &devs {
            d.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        }
        {
            let m = mirror.clone();
            let _ = run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("burned-seq2").expect("valid pool name"))
                    .await
            });
        }
        for d in &devs {
            d.clear_fault_all(OpKind::Write);
        }

        let m = mirror.clone();
        ex.spawn(async move {
            let _ = m
                .update(|d| d.array_name = PoolName::new("seq3-torn").expect("valid pool name"))
                .await;
        });
        for _ in 0..k {
            if ex.is_idle() {
                break;
            }
            ex.step();
        }
        ex.clear_tasks();
        for dev in &devs {
            dev.power_cut();
        }

        let mut ex2 = SimExecutor::from_seed(seed ^ 0x55);
        for (i, dev) in devs.iter().enumerate() {
            let best = best_of(&mut ex2, dev);
            assert!(
                best.is_some(),
                "k={k}: disk {i} lost its sole valid config slot on skipped-seqno tear!"
            );
        }
    }
}

/// Two-phase assembly (`read_agree` -> `roll_forward`) inspects all disks
/// strictly read-only AND directly marks `Failed`/retired disks `Ignore` so a
/// stale `Failed` disk returning fatal `ErrIo` on write never wedges assembly
/// or gets mutated — even if the caller did not manually prune it.
#[test]
fn read_agree_skips_roll_forward_on_failed_disk() {
    let _seed = sim_test_seed("read_agree_skips_roll_forward_on_failed_disk");
    let master = _seed.get();
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(3);

    let mut mirror = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, init).await }
    })
    .expect("format");

    // Advance only disk 0 to seqno 2 (marking member 1 Failed), leaving disk 1
    // (Failed) and disk 2 (stale Ok) at seqno 1.
    mirror.set_replicas(mirror_set(&devs[0..1]));
    let seq2 = run_to(&mut ex, async move {
        mirror
            .update(|d| {
                d.array_name = PoolName::new("degraded-v2").expect("valid pool name");
                d.members[1].state = MemberState::Failed;
            })
            .await
    })
    .expect("update disk 0 to seqno 2");
    assert_eq!(seq2, 2);

    // Arm disk 1 (the Failed member) with a sticky fatal write error and
    // snapshot its durable image: assembly must never attempt a write to it.
    let d1_before = devs[1].durable_snapshot();
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    // Phase 1: strictly read-only agreement over all 3 disks.
    let mut agreed = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::read_agree(set, None).await }
    })
    .expect("read_agree must succeed read-only even with a write-faulted disk");
    assert_eq!(agreed.seqno(), 2);
    assert_eq!(agreed.current().array_name, "degraded-v2");
    assert_eq!(
        devs[1].fault_fires().fatal_eio,
        0,
        "read_agree must issue zero writes"
    );

    // `read_agree` already excluded retired Failed disk 1, leaving active disks 0 and 2.
    assert_eq!(agreed.total_replicas(), 2);
    assert_eq!(agreed.disk_count(), 2);

    // Even WITHOUT calling `retain_replicas`, `roll_forward` only covers active disks
    // and rolls stale disk 2 (now index 1 in the filtered active mirror) forward to seqno 2!
    let (_agreed, report) = run_to(&mut ex, async move {
        let r = agreed.roll_forward().await;
        (agreed, r)
    });
    let report = report.expect("roll_forward must skip retired Failed disk 1");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.torn_adopted);
    assert_eq!(
        report.repropagated,
        vec![1],
        "only active disk 2 (mirror index 1 after excluding retired disk 1) rolls forward"
    );
    assert_eq!(best_of(&mut ex, &devs[2]).expect("d2 doc").seqno, 2);

    assert_eq!(
        devs[1].fault_fires().fatal_eio,
        0,
        "retired Failed disk 1 must receive zero writes during roll_forward"
    );
    assert_eq!(devs[1].volatile_sector_count(), 0);
    assert_eq!(
        devs[1].durable_snapshot(),
        d1_before,
        "retired Failed disk 1 must remain byte-identical"
    );
    assert_eq!(best_of(&mut ex, &devs[1]).expect("d1 doc").seqno, 1);

    let d2_doc = best_of(&mut ex, &devs[2]).expect("d2 doc");
    assert_eq!(d2_doc.seqno, 2);
    assert_eq!(d2_doc.meta.array_name, "degraded-v2");
}

/// Regression (sim-bytes seed `0xc6e6b7ff658eae6a`): a warm restart after a
/// `Flush` EIO observes `seqno 2` in volatile cache, marks the replica `Clean`,
/// and must still flush `Clean` replicas in `roll_forward()` so a subsequent
/// power cut + 1-step host OS snapshot rollback cannot lose seqno 2.
#[test]
fn warm_roll_forward_flushes_clean_replicas_before_power_cut() {
    let master = 0xC6E6_B7FF;
    let disks = make_disks(master, 2);
    let host = SimDev::new(DEV_LEN, substream(master, "host-0"));
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(2);
    let pg = init.array_guid;

    let tagged = || {
        vec![
            (disks[0].clone(), ReplicaId::Disk(meta_uuid(0x41))),
            (disks[1].clone(), ReplicaId::Disk(meta_uuid(0x42))),
            (host.clone(), ReplicaId::Host(0)),
        ]
    };

    let mut mirror = run_to(&mut ex, {
        let set = tagged();
        async move { ConfigMirror::format(set, init).await }
    })
    .expect("format");
    let host_snap = host.snapshot();

    // Fail `Flush` on every replica after `write_at(seqno 2)` lands in volatile cache.
    for d in disks.iter().chain(std::iter::once(&host)) {
        d.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
    }
    let (_, res) = run_to(&mut ex, async move {
        let r = mirror
            .update_reporting_failed(|doc| {
                doc.array_name = PoolName::new("warm-v2").expect("valid pool name");
            })
            .await;
        (mirror, r)
    });
    assert!(
        matches!(res, ConfigUpdateOutcome::InDoubt { seqno: 2, .. }),
        "expected InDoubt on all-flush EIO, got {res:?}"
    );
    for d in disks.iter().chain(std::iter::once(&host)) {
        d.clear_faults();
    }

    // Warm restart (no power cut): `read_agree` sees seqno 2 in cache and marks
    // all replicas `Clean`. `roll_forward` must flush them so seqno 2 is durable.
    let mut warm = run_to(&mut ex, {
        let set = tagged();
        async move { ConfigMirror::read_agree(set, Some(&pg)).await }
    })
    .expect("warm read_agree");
    assert_eq!(warm.seqno(), 2);
    let (_warm, report) = run_to(&mut ex, async move {
        let r = warm.roll_forward().await;
        (warm, r)
    });
    let report = report.expect("warm roll_forward");
    assert_eq!(report.adopted_seqno, 2);

    // Power cut + 1-step host OS snapshot rollback must NOT lose seqno 2.
    for d in disks.iter().chain(std::iter::once(&host)) {
        d.power_cut();
    }
    host.restore(&host_snap);

    let (after_cut, _) = run_to(&mut ex, {
        let set = tagged();
        async move { ConfigMirror::assemble(set, Some(&pg)).await }
    })
    .expect("post-cut assemble");
    assert_eq!(after_cut.seqno(), 2, "seqno 2 must survive power cut");
    assert_eq!(after_cut.current().array_name, "warm-v2");
}

/// Regression: after `write_at` succeeds and `flush()` fails on a 1-replica
/// `ConfigMirror`, keeping `rep.ab` at the last confirmed-durable slot ensures
/// a subsequent update (`seqno 4`) targets the same volatile slot (`1 - live_slot`)
/// rather than clobbering the sole durable copy (`seqno 2`). If the subsequent
/// write tears across a power cut, assembly must never roll back to `seqno 1`
/// or return `NoValidConfig`.
#[test]
fn flush_eio_then_torn_update_and_power_cut_never_clobbers_sole_durable_slot() {
    let run_once = |seed: u64, deterministic_tear: bool| {
        let dev = SimDev::new(DEV_LEN, substream(seed, "single-host"));
        let mut ex = SimExecutor::from_seed(seed);
        // 10 members spans > 1 512 B sector so alternating-sector power cuts
        // genuinely tear the frame payload mid-write.
        let init = meta_with_members(10);
        let pg = init.array_guid;

        let mut mirror = run_to(&mut ex, {
            let d = dev.clone();
            async move { ConfigMirror::format(vec![(d, ReplicaId::Host(0))], init).await }
        })
        .expect("format");

        // Commit seqno 2 durably on Slot 0 (`live_slot = 0`; Slot 1 still holds seqno 1).
        let (mut mirror, s2) = run_to(&mut ex, async move {
            let r = mirror
                .update(|doc| {
                    doc.array_name = PoolName::new("durable-v2").expect("valid pool name");
                })
                .await;
            (mirror, r)
        });
        assert_eq!(s2.expect("commit seqno 2"), 2);
        let slot0_durable_before = dev.durable_snapshot()[..PAGE_SIZE].to_vec();

        // Update seqno 3: `write_at` lands in volatile Slot 1, `flush()` fails -> InDoubt(3).
        dev.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
        let (mut mirror, out3) = run_to(&mut ex, async move {
            let r = mirror
                .update_reporting_failed(|doc| {
                    doc.array_name = PoolName::new("indoubt-v3").expect("valid pool name");
                })
                .await;
            (mirror, r)
        });
        assert!(
            matches!(out3, ConfigUpdateOutcome::InDoubt { seqno: 3, .. }),
            "expected InDoubt(3), got {out3:?}"
        );

        // Subsequent update seqno 4: must target Slot 1 again (NOT durable Slot 0),
        // then suffer a flush failure + torn power cut.
        dev.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
        let (mirror, out4) = run_to(&mut ex, async move {
            let r = mirror
                .update_reporting_failed(|doc| {
                    doc.array_name = PoolName::new("torn-v4").expect("valid pool name");
                })
                .await;
            (mirror, r)
        });
        assert!(
            matches!(out4, ConfigUpdateOutcome::InDoubt { seqno: 4, .. }),
            "expected InDoubt(4), got {out4:?}"
        );
        drop(mirror);

        if deterministic_tear {
            // Keep alternating 512 B sectors so every volatile 4 KiB page tears mid-write.
            dev.power_cut_deterministic(|sec| sec % 2 == 0);
        } else {
            dev.power_cut();
        }

        // Durable Slot 0 (`seqno 2`) must NEVER have been overwritten by seqno 4.
        assert_eq!(
            &dev.durable_snapshot()[..PAGE_SIZE],
            slot0_durable_before.as_slice(),
            "durable Slot 0 (seqno 2) was clobbered after flush EIO"
        );

        let (assembled, _) = run_to(&mut ex, {
            let d = dev.clone();
            async move { ConfigMirror::assemble(vec![(d, ReplicaId::Host(0))], Some(&pg)).await }
        })
        .expect("sole durable seqno 2 must survive torn update + power cut");
        if deterministic_tear {
            assert_eq!(assembled.seqno(), 2);
            assert_eq!(assembled.current().array_name, "durable-v2");
        } else {
            assert!(
                assembled.seqno() == 2 || assembled.seqno() == 4,
                "must recover durable seqno 2 or torn-free seqno 4 (never rollback to 1), got {}",
                assembled.seqno()
            );
        }
    };

    run_once(0xA5A5_0001, true);
    for i in 0..16u64 {
        run_once(0xA5A5_1000 + i, false);
    }
}

/// Regression: during `roll_forward_reporting_failed` on an uninitialized (`ab = None`)
/// replica, if Slot 0 flushes durably and Slot 1 fails `flush()`, keeping
/// `rep.ab = Some(live_slot = 0)` guarantees that a subsequent retry writes only
/// Slot 1 and never clobbers durable Slot 0 across a torn write + power cut.
#[test]
fn roll_forward_retry_after_slot1_flush_eio_preserves_durable_slot0() {
    let seed = 0xB6B6_0001;
    let d0 = SimDev::new(DEV_LEN, substream(seed, "d0"));
    let d1 = SimDev::new(DEV_LEN, substream(seed, "d1"));
    let mut ex = SimExecutor::from_seed(seed);
    // 10 members spans > 1 512 B sector so alternating-sector power cuts
    // genuinely tear the frame payload mid-write.
    let init = meta_with_members(10);
    let pg = init.array_guid;

    let mut fmt =
        run_to(&mut ex, {
            let dev0 = d0.clone();
            async move {
                ConfigMirror::format(vec![(dev0, ReplicaId::Disk(meta_uuid(0x41)))], init).await
            }
        })
        .expect("format d0");
    let (fmt, s2) = run_to(&mut ex, async move {
        let r = fmt
            .update(|doc| doc.array_name = PoolName::new("rf-v2").expect("valid pool name"))
            .await;
        (fmt, r)
    });
    assert_eq!(s2.expect("update d0 to seqno 2"), 2);
    drop(fmt);

    // `d1` is blank (`ab = None`, `repair = Commit`).
    let mut mirror = run_to(&mut ex, {
        let dev0 = d0.clone();
        let dev1 = d1.clone();
        async move {
            ConfigMirror::read_agree(
                vec![
                    (dev0, ReplicaId::Disk(meta_uuid(0x41))),
                    (dev1, ReplicaId::Disk(meta_uuid(0x42))),
                ],
                Some(&pg),
            )
            .await
        }
    })
    .expect("read_agree");
    assert_eq!(mirror.seqno(), 2);

    // Allow Slot 0 flush on `d1` (`DelaySteps(0)`), then fail Slot 1 flush with EIO.
    d1.push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
    d1.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });

    let (mut mirror, res1) = run_to(&mut ex, async move {
        let r = mirror.roll_forward_reporting_failed().await;
        (mirror, r)
    });
    let err = res1.expect_err("Slot 1 flush EIO must fail roll_forward");
    assert_eq!(err.0.map(|f| f.index), Some(1));

    // Slot 0 on `d1` is now durably committed at seqno 2.
    let slot0_durable = d1.durable_snapshot()[..PAGE_SIZE].to_vec();
    assert!(
        DecodedConfigPage::decode_slot(&slot0_durable, Some(pg))
            .is_ok_and(|p| p.seqno == 2 && p.meta.array_name == "rf-v2"),
        "Slot 0 on d1 must already hold durable seqno 2"
    );

    // Retry `roll_forward_reporting_failed` while `d1` fails flush again, then
    // tear every volatile page with `power_cut_deterministic`: Slot 0 MUST stay
    // untouched and durable (retry must target Slot 1 only).
    d1.push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
    let (mut mirror, res2) = run_to(&mut ex, async move {
        let r = mirror.roll_forward_reporting_failed().await;
        (mirror, r)
    });
    let err2 = res2.expect_err("retry with flush EIO must fail");
    assert_eq!(err2.0.map(|f| f.index), Some(1));

    d1.power_cut_deterministic(|sec| sec % 2 == 0);
    assert_eq!(
        &d1.durable_snapshot()[..PAGE_SIZE],
        slot0_durable.as_slice(),
        "retry after Slot 1 flush EIO must NOT overwrite durable Slot 0"
    );
    let best_d1 = run_to(&mut ex, {
        let dev1 = d1.clone();
        async move { read_best(&dev1, Some(&pg)).await }
    })
    .expect("read_best d1")
    .expect("d1 must keep durable seqno 2 in Slot 0 across torn retry");
    assert_eq!(best_d1.seqno, 2);

    // Clearing faults lets the final retry complete Slot 1 cleanly.
    d1.clear_faults();
    let (_mirror, res3) = run_to(&mut ex, async move {
        let r = mirror.roll_forward_reporting_failed().await;
        (mirror, r)
    });
    let report = res3.expect("final roll_forward retry must succeed");
    assert_eq!(report.adopted_seqno, 2);
    let slots_d1 = run_to(&mut ex, {
        let dev1 = d1.clone();
        async move { read_both_slots(&dev1, Some(&pg)).await }
    })
    .expect("read_both_slots d1");
    assert_eq!(slots_d1[0].as_ref().map(|p| p.seqno), Some(2));
    assert_eq!(slots_d1[1].as_ref().map(|p| p.seqno), Some(2));
}
