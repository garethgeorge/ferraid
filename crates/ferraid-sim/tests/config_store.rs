//! Deterministic simulation tests for the on-disk mirrored config store
//! (`ferraid_common::config_store`) and the member anchor page
//! (`ferraid_common::meta_region`).
//!
//! These drive the real slot codec / mirror protocol over [`SimDev`]s on the
//! seeded [`SimExecutor`]. The signature tests are the crash ones: a torn
//! slot write (executor crash-point sweep + per-sector torn power cut) must
//! always fall back to a fully-valid previous doc or roll the new one
//! forward — never a mixed/invalid doc — and assembly must re-propagate the
//! adopted doc to every stale disk (roll-forward, never roll-back).
//!
//! All randomness comes from `substream(master, label)`; no wall clock.

use std::cell::RefCell;
use std::future::Future;
use std::rc::Rc;

use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::config_store::{
    ConfigMirror, ConfigStoreError, SlotDoc, read_best, read_slot, write_next,
};
use ferraid_common::format::svp::{PAGE_SIZE, PageRole, seal_page};
use ferraid_common::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState};
use ferraid_common::meta_region::{Anchor, MetaGeometry, MetaParams, probe_anchor};
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
/// A 1-page slot has zero blob capacity (the header takes the whole page),
/// so sim slots are 2 pages: 1 header page + 1 blob page.
const SLOT_BYTES: u64 = 2 * PAGE;
/// Data-disk tail region at sim scale: anchor page + two 2-page slots.
const META_LEN: u64 = PAGE + 2 * SLOT_BYTES;
const DEV_LEN: u64 = 64 * 1024;

// ---- rig helpers ---------------------------------------------------------

/// Drive a `'static` future to completion on `ex`, returning its output.
fn run_to<T: 'static>(ex: &mut SimExecutor, fut: impl Future<Output = T> + 'static) -> T {
    let out = Rc::new(RefCell::new(None));
    let sink = out.clone();
    ex.spawn(async move {
        let v = fut.await;
        *sink.borrow_mut() = Some(v);
    });
    let probe = out.clone();
    let outcome = ex.run_until(move || probe.borrow().is_some(), 10_000_000);
    assert_eq!(outcome, RunOutcome::PredicateMet, "future did not complete");
    out.borrow_mut().take().unwrap()
}

fn guid(seed: u8) -> Guid {
    Guid([seed; 32])
}

fn base_meta() -> ArrayMeta {
    ArrayMeta {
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
            },
            MemberMeta {
                guid: guid(2),
                name: "p0".into(),
                role: MemberRole::Parity,
                state: MemberState::Ok,
            },
        ],
        replacements: vec![],
    }
}

/// Sim-scale DATA-disk tail geometry (the formula is the contract; these
/// constants are just scale). Verified by `MetaGeometry::data`'s validation.
fn geom() -> MetaGeometry {
    MetaGeometry::data(DEV_LEN, META_LEN, SLOT_BYTES).unwrap()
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
            async move { ConfigMirror::format(set, base_meta()).await }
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
                async move { ConfigMirror::format(set, base_meta()).await }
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
        async move { ConfigMirror::format(set, base_meta()).await }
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
    let master = 0x57A1_E005;
    let devs = make_disks(master, 3);
    let mut ex = SimExecutor::from_seed(master);

    // Live pair: disks 0 and 1, updated to seqno 5.
    let mirror = Rc::new(
        run_to(&mut ex, {
            let set = mirror_set(&devs[..2]);
            async move { ConfigMirror::format(set, base_meta()).await }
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
    let master = 0xD1_5EA5E;
    let devs = make_disks(master, 2);
    let mut ex = SimExecutor::from_seed(master);

    run_to(&mut ex, {
        let set = mirror_set(&devs);
        async move { ConfigMirror::format(set, base_meta()).await }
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
    let master = 0xB1A2_2006;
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

/// Test 7: anchor write/probe roundtrip on both geometries; a blank disk, a
/// bit-flipped anchor, and a wrong-role SVP page at the anchor offset all
/// probe None (never a wrong decode).
#[test]
fn anchor_probe_roundtrip() {
    let master = 0xA2C4_0207;
    let mut ex = SimExecutor::from_seed(master);

    // Data-geometry disk.
    let data_dev = SimDev::new(DEV_LEN, substream(master, "anchor-data"));
    let data_geom = geom();
    let data_anchor = Anchor {
        array_guid: guid(0xAA),
        disk_guid: guid(0x11),
        meta_len: data_geom.meta_len(),
        role: MemberRole::Data,
    };
    {
        let d = data_dev.clone();
        run_to(&mut ex, async move {
            data_geom.write_anchor(&d, &data_anchor).await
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

    // Parity-geometry disk (sim-scale MetaParams).
    let parity_dev = SimDev::new(256 * 1024, substream(master, "anchor-parity"));
    let parity_geom = MetaGeometry::parity(
        parity_dev.len_bytes(),
        64 * 1024,
        MetaParams {
            config_slot_bytes: 4096,
            headroom: 0,
            align: 4096,
        },
    )
    .unwrap();
    let parity_anchor = Anchor {
        array_guid: guid(0xAA),
        disk_guid: guid(0x22),
        meta_len: parity_geom.meta_len(),
        role: MemberRole::Parity,
    };
    {
        let d = parity_dev.clone();
        run_to(&mut ex, async move {
            parity_geom.write_anchor(&d, &parity_anchor).await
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
                async move { ConfigMirror::format(set, base_meta()).await }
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
            async move { ConfigMirror::assemble(set, None).await }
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
        assert_eq!(new_seq, adopted + 1, "k={k}: retry lands at adopted+1");
        assert_eq!(mirror.seqno(), new_seq);

        for (i, dev) in devs.iter().enumerate() {
            let doc = best_of(&mut ex, dev).expect("doc");
            assert_eq!(doc.seqno, new_seq, "k={k}: disk {i} at the new seqno");
            assert_eq!(doc.meta.array_name, "post-crash", "k={k}: disk {i} content");
        }
    }
}
