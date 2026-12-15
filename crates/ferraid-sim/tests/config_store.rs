//! Deterministic simulation tests for the on-disk mirrored config store
//! (`ferraid_core::config_store`) and the member anchor page
//! (`ferraid_core::meta_region`).
//!
//! These drive the real slot codec / mirror protocol over [`SimDev`]s on the
//! seeded [`SimExecutor`]. The signature tests are the crash ones: a torn
//! slot write (executor crash-point sweep + per-sector torn power cut) must
//! always fall back to a fully-valid previous doc or roll the new one
//! forward — never a mixed/invalid doc — and assembly must re-propagate the
//! adopted doc to every stale disk (roll-forward, never roll-back).
//!
//! All randomness comes from `substream(master, label)`; no wall clock.

use std::rc::Rc;

use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, ConfigStoreError, NoHost, SlotDoc, read_best, read_slot, write_next,
};
use ferraid_core::format::svp::{PAGE_SIZE, PageRole, seal_page};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_core::meta_region::{Anchor, MetaGeometry, MetaParams, probe_anchor};
use ferraid_sim::testkit::drive as run_to;
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
/// A 1-page slot has zero blob capacity (the header takes the whole page),
/// so sim slots are 2 pages: 1 header page + 1 blob page.
const SLOT_BYTES: u64 = 2 * PAGE;
/// Dedicated Partition 2 device length at sim scale.
const DEV_LEN: u64 = 64 * 1024;

// ---- rig helpers ---------------------------------------------------------

fn guid(seed: u8) -> Guid {
    Guid([seed; 32])
}

fn base_meta() -> ArrayMeta {
    let g = geom();
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid: guid(0xAA),
        array_name: "tank".into(),
        granule_size: 4096,
        region_size: 16384,
        members: vec![
            MemberMeta {
                guid: guid(1),
                name: "d0".into(),
                role: MemberRole::Data,
                state: MemberState::Ok,
                usable_bytes: 2 << 20,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(g),
                identity: None,
            },
            MemberMeta {
                guid: guid(2),
                name: "p0".into(),
                role: MemberRole::Parity,
                state: MemberState::Ok,
                usable_bytes: 2 << 20,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(g),
                identity: None,
            },
        ],
        replacements: vec![],
        lineage: vec![],
    }
}

/// Sim-scale dedicated Partition 2 geometry (the formula is the contract;
/// these constants are just scale).
fn geom() -> MetaGeometry {
    MetaGeometry::for_data(
        DEV_LEN,
        MetaParams {
            config_slot_bytes: SLOT_BYTES,
        },
    )
    .unwrap()
}

fn make_disks(master: u64, n: usize) -> Vec<SimDev> {
    (0..n)
        .map(|i| SimDev::new(DEV_LEN, substream(master, &format!("cfg-disk-{i}"))))
        .collect()
}

/// `(disk, geometry)` mirror set over clones of `devs` (SimDev clones share
/// state, so the originals stay usable for inspection and crashes).
fn mirror_set(devs: &[SimDev]) -> Vec<(SimDev, MetaGeometry)> {
    devs.iter().map(|d| (d.clone(), geom())).collect()
}

/// `read_best` on one disk, driven to completion on `ex`.
fn best_of(ex: &mut SimExecutor, dev: &SimDev) -> Option<SlotDoc> {
    let d = dev.clone();
    let g = geom();
    run_to(ex, async move { read_best(&d, &g, None).await })
        .expect("read_best is IO-error free here")
}

// ---------------------------------------------------------------------------

/// Test 1: format at seqno 1 on 2 disks, read it back on each, update twice
/// (seqnos 2 and 3), and verify both the best pick and that the seqno-2 doc
/// still validates in its own slot (slot alternation: 3 lives in slot 1,
/// 2 in slot 0 — writing 3 never touched 2).
#[test]
fn slot_roundtrip_and_best_pick() {
    let master = 0xC0F1_6001;
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    let mirror = Rc::new(
        run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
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
            m.update(|d| d.array_name = "tank-v2".into()).await
        })
        .expect("update to 2");
        assert_eq!(s, 2);
    }
    {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| d.array_name = "tank-v3".into()).await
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

        // Slot alternation preserved: seqno 2 (slot 2 % 2 == 0) is intact.
        let d = dev.clone();
        let g = geom();
        let old = run_to(&mut ex, async move {
            let win = g.config_slot(&d, 0).unwrap();
            read_slot(&win, None).await
        })
        .expect("slot read")
        .expect("previous doc still valid in its own slot");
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
    let master = 0x7042_5107;

    // Measure how many steps a full update takes (one representative run).
    let total_steps = {
        let devs = make_disks(master, 2);
        let mut ex = SimExecutor::from_seed(master);
        let mirror = run_to(&mut ex, {
            let set = mirror_set(&devs);
            async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
        })
        .expect("format");
        let before = ex.step_count();
        let m = Rc::new(mirror);
        run_to(&mut ex, async move {
            m.update(|d| d.array_name = "renamed".into()).await.unwrap();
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
                async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
            })
            .expect("format");
            let m = Rc::new(mirror);
            ex.spawn(async move {
                let _ = m.update(|d| d.array_name = "renamed".into()).await;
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
            async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
        assert_eq!(adopted.array_guid, guid(0xAA), "k={k}: never a foreign doc");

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
/// write_next directly). Assembly adopts 2, reports the torn adoption, and
/// repropagates to disk 2.
#[test]
fn roll_forward_of_stale_disk() {
    let master = 0x5741_1E01;
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);

    run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
    })
    .expect("format");

    let mut edited = base_meta();
    edited.array_name = "tank-v2".into();
    for (i, dev) in devs.iter().take(2).enumerate() {
        let d = dev.clone();
        let g = geom();
        let m = edited.clone();
        run_to(&mut ex, async move {
            write_next(&d, &g, 2, 2 + i as u64, &m).await
        })
        .expect("manual seqno-2 write");
    }

    let (mirror, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
    let master = 0x57A1_E005;
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);

    // Live pair: disks 0 and 1, updated to seqno 5.
    let mirror = Rc::new(
        run_to(&mut ex, {
            let set = mirror_set(&devs[..2]);
            async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
        })
        .expect("format"),
    );
    for v in 2..=5u64 {
        let m = mirror.clone();
        let s = run_to(&mut ex, async move {
            m.update(|d| d.array_name = format!("tank-v{v}")).await
        })
        .expect("update");
        assert_eq!(s, v);
    }
    let committed = mirror.current();
    assert_eq!(committed.array_name, "tank-v5");

    // The stale disk only ever saw the original seqno-1 doc.
    {
        let d = devs[2].clone();
        let g = geom();
        run_to(&mut ex, async move {
            write_next(&d, &g, 1, 1, &base_meta()).await
        })
        .expect("stale format");
    }

    let (mirror, report) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
    let master = 0xD1_5EA5E;
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
    })
    .expect("format");

    for (i, dev) in devs.iter().enumerate() {
        let mut m = base_meta();
        m.array_name = format!("brain-{i}");
        let d = dev.clone();
        let g = geom();
        run_to(&mut ex, async move {
            write_next(&d, &g, 2, 2 + i as u64, &m).await
        })
        .expect("divergent write");
    }

    let err = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
    let master = 0xB1A2_2006;
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    let err = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
    })
    .err()
    .expect("blank disks cannot assemble");
    assert!(
        matches!(err, ConfigStoreError::NoValidConfig),
        "expected NoValidConfig, got {err:?}"
    );
}

/// Test 7: anchor write/probe roundtrip on both geometries; a blank disk, a
/// bit-flipped anchor, and a wrong-role SVP page at the anchor offset all
/// probe None (never a wrong decode).
#[test]
fn anchor_probe_roundtrip() {
    let master = 0xA2C4_0207;
    let mut ex = SimExecutor::from_seed(master);

    // Data-member dedicated Partition 2 disk.
    let data_dev = SimDev::new(DEV_LEN, substream(master, "anchor-data"));
    let data_geom = geom();
    let data_anchor = Anchor::new(
        guid(0xAA),
        guid(0x11),
        MemberRole::Data,
        data_geom.meta_len(),
        data_geom.config_slot_bytes(),
    );
    {
        let d = data_dev.clone();
        run_to(&mut ex, async move {
            data_geom
                .write_anchor(&d, guid(0xAA), guid(0x11), MemberRole::Data)
                .await
        })
        .expect("write data anchor");
    }
    {
        let d = data_dev.clone();
        let got = run_to(&mut ex, async move { probe_anchor(&d).await })
            .expect("probe io")
            .expect("data anchor found");
        assert_eq!(got, data_anchor);
    }

    // Parity-member dedicated Partition 2 disk (sim-scale MetaParams).
    let parity_dev = SimDev::new(28 * 1024, substream(master, "anchor-parity"));
    let parity_geom = MetaGeometry::for_parity(
        parity_dev.len_bytes(),
        256 * 1024,
        64 * 1024,
        MetaParams {
            config_slot_bytes: 4096,
        },
    )
    .unwrap();
    let parity_anchor = Anchor::new(
        guid(0xAA),
        guid(0x22),
        MemberRole::Parity,
        parity_geom.meta_len(),
        parity_geom.config_slot_bytes(),
    );
    {
        let d = parity_dev.clone();
        run_to(&mut ex, async move {
            parity_geom
                .write_anchor(&d, guid(0xAA), guid(0x22), MemberRole::Parity)
                .await
        })
        .expect("write parity anchor");
    }
    {
        let d = parity_dev.clone();
        let got = run_to(&mut ex, async move { probe_anchor(&d).await })
            .expect("probe io")
            .expect("parity anchor found");
        assert_eq!(got, parity_anchor);
        assert_eq!(got.role, MemberRole::Parity);
        assert_eq!(got.meta_len, parity_geom.meta_len());
    }

    // A blank disk probes None.
    let blank = SimDev::new(DEV_LEN, substream(master, "anchor-blank"));
    {
        let d = blank.clone();
        let got = run_to(&mut ex, async move { probe_anchor(&d).await }).expect("probe io");
        assert_eq!(got, None, "blank disk is not a member");
    }

    // One durable flipped bit anywhere in the anchor page -> the SVP hash
    // fails and the probe reports None, never a wrong decode.
    let mut corrupt_rng = substream(master, "anchor-corruptor");
    data_dev.corrupt_durable(data_geom.anchor_off() + 40, 1, &mut corrupt_rng);
    {
        let d = data_dev.clone();
        let got = run_to(&mut ex, async move { probe_anchor(&d).await }).expect("probe io");
        assert_eq!(got, None, "bit-flipped anchor must not decode");
    }

    // A valid SVP page of the WRONG role at the anchor offset (e.g. an
    // intent-log page happening to sit in the last page of a raw disk)
    // probes None: the role check rejects it before any anchor decode.
    let imposter = SimDev::new(DEV_LEN, substream(master, "anchor-imposter"));
    {
        let w = imposter.clone();
        run_to(&mut ex, async move {
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            seal_page(
                PageRole::IntentBitmap,
                &guid(0xAA).uuid16(),
                1,
                &[0u8; 96],
                buf.as_mut_slice(),
            )
            .unwrap();
            w.write_at(DEV_LEN - PAGE, &buf).await.unwrap();
            w.flush().await.unwrap();
        });
        let d = imposter.clone();
        let got = run_to(&mut ex, async move { probe_anchor(&d).await }).expect("probe io");
        assert_eq!(got, None, "non-anchor SVP page must not probe as an anchor");
    }
}

/// Test 8: a crashed update is not fatal — assembly rolls whichever version
/// won forward, and a fresh update() then lands at adopted+1 on every disk.
#[test]
fn update_survives_crash_then_retry() {
    let master = 0x2E71_2408;

    // A few distinct mid-flight crash points (per-sector tearing is seeded,
    // so each k is deterministic but explores a different partial state).
    for k in [1usize, 4, 8, 13] {
        let seed = master ^ ((k as u64) << 20);
        let devs = make_disks(seed, 2);

        // Baseline seqno 1, then crash an update after k steps.
        {
            let mut ex = SimExecutor::from_seed(seed);
            let mirror = run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
            })
            .expect("format");
            let m = Rc::new(mirror);
            ex.spawn(async move {
                let _ = m.update(|d| d.array_name = "crashed-edit".into()).await;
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
            async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
        })
        .unwrap_or_else(|e| panic!("k={k}: assemble failed: {e}"));
        let adopted = report.adopted_seqno;
        assert!(
            adopted == 1 || adopted == 2,
            "k={k}: adopted an impossible seqno {adopted}"
        );

        // ...and a fresh committed update lands at adopted+1 everywhere.
        let mirror = Rc::new(mirror);
        let new_seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = "post-crash".into()).await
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
    let master = 0x2E71_2409;
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);

    let mirror = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
    })
    .expect("format");
    assert_eq!(mirror.seqno(), 1);

    // Scenario A: edit_A writes seqno 2 to disk 0 and disk 1, then fails on
    // disk 2. Drop disk 2, then run edit_B on [disk 0, disk 1], failing on
    // disk 1 mid-update (simulating crash/IO failure before disk 1 is updated).
    devs[2].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (mut mirror, res) = run_to(&mut ex, async move {
        let r = mirror.update(|d| d.array_name = "edit-A".into()).await;
        (mirror, r)
    });
    assert!(res.is_err(), "edit_A must fail on disk 2");
    devs[2].clear_fault_all(OpKind::Write);

    // Drop the failed disk 2 and attempt edit_B on [disk 0, disk 1] with a
    // failure on disk 1 so disk 0 gets edit_B while disk 1 still holds edit_A.
    mirror.set_disks(mirror_set(&devs[0..2]));
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (_mirror, res) = run_to(&mut ex, async move {
        let r = mirror.update(|d| d.array_name = "edit-B".into()).await;
        (mirror, r)
    });
    assert!(res.is_err(), "edit_B must fail on disk 1");
    devs[1].clear_fault_all(OpKind::Write);

    // Verify edit_B allocated a strictly higher seqno (>= 3) in disk 0's
    // tentative slot (never reusing edit_A's seqno 2).
    {
        let d0 = devs[0].clone();
        let g = geom();
        let s0 = run_to(&mut ex, async move {
            let win = g.config_slot(&d0, 0).unwrap();
            read_slot(&win, None).await
        })
        .expect("read slot 0")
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
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
    let mirror = assembled;
    let base_seq = mirror.seqno();
    devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (mut mirror, res) = run_to(&mut ex, async move {
        let r = mirror.update(|d| d.array_name = "edit-C".into()).await;
        (mirror, r)
    });
    assert!(res.is_err(), "edit_C must fail on disk 1");
    devs[1].clear_fault_all(OpKind::Write);

    mirror.set_disks(mirror_set(&devs[1..3]));
    let seq_d = run_to(&mut ex, async move {
        mirror.update(|d| d.array_name = "edit-D".into()).await
    })
    .expect("edit_D succeeds on [disk 1, disk 2]");
    assert!(
        seq_d >= base_seq + 2,
        "edit_D must skip edit_C's seqno ({base_seq}+1), got {seq_d}"
    );

    let (final_m, final_rep) = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::assemble(set, Vec::<NoHost>::new(), None).await }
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
    let master = 0x2E71_240A;

    // Part 1: clean commit after skipped seqno preserves slot 1 (seqno 1) on disk 1.
    {
        let devs = make_disks(master, 2);
        let mut ex = SimExecutor::from_seed(master);
        let mirror = Rc::new(
            run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
            })
            .expect("format"),
        );

        // Fail disk 1 on the first update (burns seqno 2; disk 0 gets seqno 2 in
        // slot 0, disk 1 still only has seqno 1 in slot 1).
        devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        {
            let m = mirror.clone();
            let res = run_to(&mut ex, async move {
                m.update(|d| d.array_name = "burned-seq2".into()).await
            });
            assert!(res.is_err());
        }
        devs[1].clear_fault_all(OpKind::Write);

        // Next update MUST skip seqno 2 (>= 3) AND preserve disk 1's slot 1 fallback.
        let seq = {
            let m = mirror.clone();
            run_to(&mut ex, async move {
                m.update(|d| d.array_name = "seq3-safe".into()).await
            })
            .expect("retry update succeeds")
        };
        assert!(seq >= 3, "failed seqno 2 must not be reused, got {seq}");

        let d1_slot1 = {
            let d = devs[1].clone();
            let g = geom();
            run_to(&mut ex, async move {
                let win = g.config_slot(&d, 1).unwrap();
                read_slot(&win, None).await
            })
            .expect("read slot 1")
            .expect("disk 1 slot 1 (seqno 1 fallback) must remain intact")
        };
        assert_eq!(d1_slot1.seqno, 1);
        assert_eq!(d1_slot1.meta.array_name, "tank");
        let d1_slot0 = {
            let d = devs[1].clone();
            let g = geom();
            run_to(&mut ex, async move {
                let win = g.config_slot(&d, 0).unwrap();
                read_slot(&win, None).await
            })
            .expect("read slot 0")
            .expect("disk 1 slot 0 must hold the new skipped-seqno doc")
        };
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
        let mirror = Rc::new(
            run_to(&mut ex, {
                let set = mirror_set(&devs);
                async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
            })
            .expect("format"),
        );

        devs[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        {
            let m = mirror.clone();
            let _ = run_to(&mut ex, async move {
                m.update(|d| d.array_name = "burned-seq2".into()).await
            });
        }
        devs[1].clear_fault_all(OpKind::Write);

        let m = mirror.clone();
        ex.spawn(async move {
            let _ = m.update(|d| d.array_name = "seq3-torn".into()).await;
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

/// Regression (#17.6): two-phase assembly (`read_agree` -> `retain_disks` ->
/// `roll_forward`) must inspect all disks strictly read-only so callers can
/// exclude `Failed`/ejected disks before rolling forward; a stale `Failed`
/// disk returning fatal `ErrIo` on write must never wedge assembly or be
/// mutated.
#[test]
fn read_agree_skips_roll_forward_on_failed_disk() {
    let master = 0x2E71_240B;
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);

    let mut mirror = run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, Vec::<NoHost>::new(), base_meta()).await }
    })
    .expect("format");

    // Advance only disk 0 to seqno 2 (marking member 1 Failed), leaving disk 1
    // (Failed) and disk 2 (stale Ok) at seqno 1.
    mirror.set_disks(mirror_set(&devs[0..1]));
    let seq2 = run_to(&mut ex, async move {
        mirror
            .update(|d| {
                d.array_name = "degraded-v2".into();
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
        async move { ConfigMirror::read_agree(set, Vec::<NoHost>::new(), None).await }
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
    agreed.retain_disks(|idx| idx != 1);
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
