//! Deterministic simulation tests for the unified 2PC mirrored config store
//! (`ferraid_core::config_store`) and [`inspect_config_device`].
//!
//! These drive the real v2 [`ConfigPage`] / [`AbPair`] / [`ConfigMirror`]
//! protocol over `8 KiB` [`SimDev`]s on the seeded [`SimExecutor`]. The signature
//! tests are the crash ones: a torn slot write (executor crash-point sweep +
//! per-sector torn power cut) must always fall back to a fully-valid previous
//! doc or roll the new one forward — never a mixed/invalid doc — and assembly
//! must re-propagate the adopted doc to every stale replica (roll-forward,
//! never roll-back).
//!
//! All randomness comes from `substream(master, label)`; no wall clock.

use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, DecodedConfigPage, ReplicaId,
    canonical_meta_hash, read_best, read_both_slots, write_slot,
};
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::format::sealed::{PAGE_SIZE, SealedPage};
use ferraid_core::intent::{IntentHeaderPage, IntentParams};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MemberMeta, MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{SimMirror, drive as run_to};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};

const PAGE: u64 = PAGE_SIZE as u64;
/// Unified 2-page A/B slot config device length (`8 KiB`).
const DEV_LEN: u64 = 2 * PAGE;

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
        config_placement: ConfigPlacement::All,
        array_guid: pool_guid(0xAA),
        array_name: PoolName::new("tank").expect("valid pool name"),
        granule_size: 4096,
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members,
        lineage: vec![],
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
/// exact `meta_part_uuid` (`part_uuid(offset + i + 0x41)`) for each disk.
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

    // Sweep every crash point, with slack past completion (a "crash" after
    // the update finished must always yield seqno 2).
    for k in 0..=total_steps + 2 {
        let seed = master ^ ((k as u64) << 16);
        let devs = make_disks(seed, 2);

        // Durable baseline at seqno 1, then an update crashed at step k.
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
            ex.clear_tasks(); // drop the in-flight future (the crash)
            for dev in &devs {
                dev.power_cut(); // per-sector 50/50 torn cut, seeded
            }
        }

        // Reopen: assembly must find a fully-valid doc and agree everywhere.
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

        // After assemble (roll-forward), every disk agrees on the adopted doc.
        for (i, dev) in devs.iter().enumerate() {
            let doc = best_of(&mut ex, dev).expect("doc after assemble");
            assert_eq!(
                doc.seqno, report.adopted_seqno,
                "k={k}: disk {i} converged to the adopted seqno"
            );
            assert_eq!(doc.meta, adopted, "k={k}: disk {i} has the adopted content");
        }
    }

    // The sweep must span the transition.
    assert!(saw_old > 0, "some crash points fall back to seqno 1");
    assert!(saw_new > 0, "some crash points roll seqno 2 forward");
}

/// Test 3: a disk that missed a committed update is rolled forward. 3 disks
/// at seqno 1; seqno 2 lands on disks 0 and 1 only (same edited doc, via
/// `write_slot` directly). Assembly adopts 2, reports the torn adoption, and
/// repropagates to disk 2.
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
            write_slot(
                &d,
                0,
                2,
                3 + i as u64,
                CommitPhase::Committed,
                init_hash,
                &m,
            )
            .await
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

/// Test 4: max-not-quorum — a single stale disk (still at seqno 1) can never
/// override the committed seqno 5 held by the live pair; it gets rolled
/// forward instead.
#[test]
fn stale_disk_never_overrides() {
    let _seed = sim_test_seed("stale_disk_never_overrides");
    let master = _seed.get();
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);
    let init = meta_with_members(3);

    // Live pair: disks 0 and 1, updated to seqno 5.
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
    let committed = mirror.current();
    assert_eq!(committed.array_name, "tank-v5");

    // The stale disk only ever saw the original seqno-1 doc.
    {
        let d = devs[2].clone();
        run_to(&mut ex, async move {
            write_slot(&d, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &init).await
        })
        .expect("stale format");
    }

    let (mirror, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("assemble");

    assert_eq!(report.adopted_seqno, 5, "newest committed doc wins");
    assert_eq!(
        report.repropagated,
        vec![2],
        "the stale disk is repropagated"
    );
    assert_eq!(mirror.current(), committed, "content is the committed doc");
    let doc = best_of(&mut ex, &devs[2]).expect("doc");
    assert_eq!((doc.seqno, doc.meta), (5, committed));
}

/// Test 5: two disks presenting the SAME seqno with DIFFERENT content is
/// split brain — assembly refuses with Diverged and never guesses.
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
            write_slot(
                &d,
                0,
                2,
                3 + i as u64,
                CommitPhase::Committed,
                init_hash,
                &m,
            )
            .await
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
        matches!(err, ConfigStoreError::Diverged { seqno: 2 }),
        "expected Diverged at seqno 2, got {err:?}"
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
/// disk reports `Empty`, a bit-flipped page reports `Invalid`, and a valid
/// `SealedPage` of the WRONG `PageRole` (e.g. `IntentHeader`) at Slot A reports
/// `Invalid` (never decodes as a `ConfigPage`).
#[test]
fn inspect_config_device_roundtrip_and_rejections() {
    let _seed = sim_test_seed("inspect_config_device_roundtrip_and_rejections");
    let master = _seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let dev = SimDev::new(DEV_LEN, substream(master, "inspect-dev"));
    let meta = base_meta();

    // Format puts seqno 1 into both Slot A (epoch 1) and Slot B (epoch 2).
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
            SlotInspectStatus::Valid(ref d)
                if d.seqno == 1 && d.epoch == 1 && d.phase == CommitPhase::Committed
        ));
        assert!(matches!(
            rep.slots[1],
            SlotInspectStatus::Valid(ref d)
                if d.seqno == 1 && d.epoch == 2 && d.phase == CommitPhase::Committed
        ));
    }

    // Blank disk -> both slots Blank.
    let blank = SimDev::new(DEV_LEN, substream(master, "inspect-blank"));
    {
        let d = blank.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert_eq!(rep.slots[0], SlotInspectStatus::Blank);
        assert_eq!(rep.slots[1], SlotInspectStatus::Blank);
    }

    // One flipped bit in Slot A -> ChecksumMismatch, while Slot B remains Valid.
    let mut corrupt_rng = substream(master, "inspect-corruptor");
    dev.corrupt_durable(40, 1, &mut corrupt_rng);
    {
        let d = dev.clone();
        let rep =
            run_to(&mut ex, async move { inspect_config_device(&d).await }).expect("inspect io");
        assert_eq!(rep.slots[0], SlotInspectStatus::ChecksumMismatch);
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(_)));
    }

    // A valid SealedPage of the WRONG role (`IntentHeader`) in Slot A reports Invalid.
    let imposter = SimDev::new(DEV_LEN, substream(master, "inspect-imposter"));
    {
        let w = imposter.clone();
        let hdr = IntentHeaderPage::new(
            &IntentParams::new(guid(0xAA).0, guid(0xAB).0, 16384, 8),
            1,
            true,
        );
        let bytes = SealedPage::seal_to_bytes(&hdr);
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
            "non-Config SealedPage must be rejected by role check: {:?}",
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

    for k in [1usize, 4, 8, 13] {
        let seed = master ^ ((k as u64) << 20);
        let devs = make_disks(seed, 2);

        // Baseline seqno 1, then crash an update after k steps.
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

        // Assemble adopts whichever version won...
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

        // ...and a fresh committed update lands strictly past adopted everywhere.
        let mirror = SimMirror::new(mirror);
        let new_seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("post-crash").expect("valid pool name"))
                    .await
            })
            .unwrap_or_else(|e| panic!("k={k}: retry update failed: {e}"))
        };
        assert!(
            new_seq > adopted && new_seq <= adopted + 2,
            "k={k}: retry lands strictly past adopted ({adopted}) without reusing a discarded tentative seqno, got {new_seq}"
        );
        assert_eq!(mirror.seqno(), new_seq);

        for (i, dev) in devs.iter().enumerate() {
            let doc = best_of(&mut ex, dev).expect("doc");
            assert_eq!(doc.seqno, new_seq, "k={k}: disk {i} at the new seqno");
            assert_eq!(doc.meta.array_name, "post-crash", "k={k}: disk {i} content");
        }
    }
}

/// Regression (#8.2): a partial `update(edit_A)` that writes seqno N to some
/// disks before failing on another disk MUST NOT reuse seqno N on a subsequent
/// `update(edit_B)` — reusing seqno N with different content creates a
/// permanent `ConfigStoreError::Diverged` split-brain when all disks are later
/// assembled together.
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

    // Scenario A: edit_A writes seqno 2 to disk 0 and disk 1, then fails on
    // disk 2. Drop disk 2, then run edit_B on [disk 0, disk 1], failing on
    // disk 1 mid-update (simulating crash/IO failure before disk 1 is updated).
    devs[2].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (mut mirror, res) = run_to(&mut ex, async move {
        let r = mirror
            .update(|d| d.array_name = PoolName::new("edit-A").expect("valid pool name"))
            .await;
        (mirror, r)
    });
    assert!(
        matches!(
            res,
            Err(ConfigStoreError::Dev(DevError::Io {
                transient: false,
                ..
            }))
        ),
        "edit_A must fail on disk 2: {res:?}"
    );
    devs[2].clear_fault_all(OpKind::Write);

    // Drop the failed disk 2 and attempt edit_B on [disk 0, disk 1] with a
    // failure on disk 1 so disk 0 gets edit_B while disk 1 still holds edit_A.
    mirror.set_replicas(mirror_set(&devs[0..2]));
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (_mirror, res) = run_to(&mut ex, async move {
        let r = mirror
            .update(|d| d.array_name = PoolName::new("edit-B").expect("valid pool name"))
            .await;
        (mirror, r)
    });
    assert!(
        matches!(
            res,
            Err(ConfigStoreError::Dev(DevError::Io {
                transient: false,
                ..
            }))
        ),
        "edit_B must fail on disk 1: {res:?}"
    );
    devs[1].clear_fault_all(OpKind::Write);

    // Verify edit_B allocated a strictly higher seqno (>= 3) in disk 0's
    // slot 0 (never reusing edit_A's seqno 2).
    {
        let d0 = devs[0].clone();
        let slots =
            run_to(&mut ex, async move { read_both_slots(&d0, None).await }).expect("read slot 0");
        let s0 = slots[0]
            .as_ref()
            .expect("disk 0 slot 0 holds edit-B tentative");
        assert!(
            s0.seqno >= 3,
            "edit_B must allocate seqno >= 3, got {}",
            s0.seqno
        );
        assert_eq!(s0.phase, CommitPhase::Tentative);
        assert_eq!(s0.meta.array_name, "edit-B");
    }

    // Reopen all three disks together: must NEVER return Diverged. Under 2PC
    // Row 2, both edit_A and edit_B aborted in Phase 1 while all members of
    // seqno 1 are present -> cleanly discards uncommitted tentatives back to
    // Committed(1) and advances next_seqno past 3.
    let (assembled, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("reopen after partial edit_A + partial edit_B must not return Diverged");
    assert_eq!(report.adopted_seqno, 1);
    assert!(report.tentative_discarded);
    assert_eq!(assembled.current().array_name, "tank");
    for (i, dev) in devs.iter().enumerate() {
        let doc = best_of(&mut ex, dev).expect("doc");
        assert_eq!(
            doc.seqno, report.adopted_seqno,
            "disk {i} at adopted committed seqno"
        );
        assert_eq!(doc.meta.array_name, "tank", "disk {i} content");
    }

    // Scenario B: partial edit_C writes disk 0 then fails on disk 1; disk 0 is
    // then dropped and edit_D commits cleanly to [disk 1, disk 2]. Reopening
    // all three disks must adopt edit_D without Diverged.
    let mut mirror = assembled;
    let base_seq = mirror.seqno();
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (mut mirror, res) = run_to(&mut ex, async move {
        let r = mirror
            .update(|d| d.array_name = PoolName::new("edit-C").expect("valid pool name"))
            .await;
        (mirror, r)
    });
    assert!(
        matches!(
            res,
            Err(ConfigStoreError::Dev(DevError::Io {
                transient: false,
                ..
            }))
        ),
        "edit_C must fail on disk 1: {res:?}"
    );
    devs[1].clear_fault_all(OpKind::Write);

    mirror.set_replicas(mirror_set_from(&devs[1..3], 1));
    let seq_d = run_to(&mut ex, async move {
        mirror
            .update(|d| d.array_name = PoolName::new("edit-D").expect("valid pool name"))
            .await
    })
    .expect("edit_D succeeds on [disk 1, disk 2]");
    assert!(
        seq_d >= base_seq + 2,
        "edit_D must skip edit_C's seqno ({base_seq}+1), got {seq_d}"
    );

    let (final_m, final_rep) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, None).await }
    })
    .expect("reopen after dropped disk 0 must not return Diverged");
    assert_eq!(final_rep.adopted_seqno, seq_d);
    assert_eq!(final_m.current().array_name, "edit-D");
}

/// Regression (#8.2 / #24 A/B slot discipline): after a partial failure burns
/// seqno 2 (leaving disk 1 holding ONLY seqno 1 in slot 1), the next commit at
/// seqno 3 MUST write to disk 1's inactive slot (slot 0), NOT `3 % 2 == 1` —
/// otherwise a torn write on disk 1 destroys its sole valid config copy.
#[test]
fn skipped_seqno_preserves_ab_fallback() {
    let _seed = sim_test_seed("skipped_seqno_preserves_ab_fallback");
    let master = _seed.get();

    // Part 1: clean commit after skipped seqno preserves slot 1 (seqno 1) on disk 1.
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

        // Fail disk 1 on the first update (burns seqno 2; disk 0 gets Tentative(2)
        // in slot 0, disk 1 keeps seqno 1 in slot 1).
        devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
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
        devs[1].clear_fault_all(OpKind::Write);

        // Next update MUST skip seqno 2 (>= 3) AND preserve disk 1's slot 1 fallback.
        let seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("seq3-safe").expect("valid pool name"))
                    .await
            })
            .expect("retry update succeeds")
        };
        assert!(seq >= 3, "failed seqno 2 must not be reused, got {seq}");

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
    // Disk 1 alone MUST always retain at least one valid config slot (seqno 1
    // or seqno 3), never `NoValidConfig`.
    for k in 1..=26usize {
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

        devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        {
            let m = mirror.clone();
            let _ = run_to(&mut ex, async move {
                m.update(|d| d.array_name = PoolName::new("burned-seq2").expect("valid pool name"))
                    .await
            });
        }
        devs[1].clear_fault_all(OpKind::Write);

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

/// Regression (#17.6): two-phase assembly (`read_agree` -> `retain_replicas`
/// -> `roll_forward`) must inspect all disks strictly read-only so callers can
/// exclude `Failed`/ejected disks before rolling forward; a stale `Failed`
/// disk returning fatal `ErrIo` on write must never wedge assembly or be
/// mutated.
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

    // Exclude Failed disk 1 before phase 2 roll-forward; active stale disk 2
    // rolls forward cleanly to seqno 2 while disk 1 stays completely untouched.
    agreed.retain_replicas(|idx| idx != 1);
    let (_agreed, report) = run_to(&mut ex, async move {
        let r = agreed.roll_forward().await;
        (agreed, r)
    });
    let report = report.expect("roll_forward must succeed on retained active disks");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.torn_adopted);
    assert_eq!(
        report.repropagated,
        vec![1],
        "retained index 1 (original disk 2) must roll forward"
    );

    assert_eq!(
        devs[1].fault_fires().fatal_eio,
        0,
        "excluded Failed disk 1 must receive zero writes during roll_forward"
    );
    assert_eq!(devs[1].volatile_sector_count(), 0);
    assert_eq!(
        devs[1].durable_snapshot(),
        d1_before,
        "excluded Failed disk 1 must remain byte-identical"
    );
    assert_eq!(best_of(&mut ex, &devs[1]).expect("d1 doc").seqno, 1);

    let d2_doc = best_of(&mut ex, &devs[2]).expect("d2 doc");
    assert_eq!(d2_doc.seqno, 2);
    assert_eq!(d2_doc.meta.array_name, "degraded-v2");
}

/// Regression (sim-bytes seed `0xc6e6b7ff658eae6a`): a warm restart after a
/// Phase-2 `Flush` EIO observes `Committed(S)` in volatile cache, marks the
/// replica `Clean`, and previously skipped flushing it — losing `S` on a later
/// power cut + host OS snapshot rollback. `roll_forward` must flush `Clean`
/// replicas so convergence guarantees durability.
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

    // Let Phase 1 (`Tentative`) flush succeed, then fail Phase 2 `Flush` on
    // every replica after `write_at(Committed(2))` lands in volatile cache.
    for d in disks.iter().chain(std::iter::once(&host)) {
        d.push_fault(OpKind::Flush, FaultAction::DelaySteps(1));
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
        "expected Phase-2 InDoubt on all-flush EIO, got {res:?}"
    );
    for d in disks.iter().chain(std::iter::once(&host)) {
        d.clear_faults();
    }

    // Warm restart (no power cut): `read_agree` sees `Committed(2)` in cache
    // and marks all replicas `Clean`. `roll_forward` must still flush them.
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

    // Power cut + host OS snapshot rollback must NOT lose seqno 2.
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
