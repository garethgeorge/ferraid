//! Sim-backed persistence tests for the write-intent log.
//!
//! These drive [`IntentLog`] over a [`SimDev`] SSD on the deterministic
//! [`SimExecutor`]. The signature tests are the durability ones: a completed
//! `mark_dirty` survives a power cut that keeps *no* volatile sectors (the
//! flush-before-return guarantee), and two concurrent marks of the same region
//! both imply durability regardless of the seeded interleaving.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::blockdev::BlockDev;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE};
use ferraid_sim::testkit::drive as run_to;
use ferraid_sim::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, sim_test_seed, substream};

const REGION_SIZE: u64 = 64 * 1024 * 1024;

/// Single-pair geometry (4096 regions -> one bitmap pair).
fn params_1pair() -> IntentParams {
    IntentParams::new([0xA5; 16], [0x5A; 16], REGION_SIZE, 4096)
}

/// Two-pair geometry (40000 regions -> pair 0 full, pair 1 partial).
fn params_2pair() -> IntentParams {
    IntentParams::new([0xA5; 16], [0x5A; 16], REGION_SIZE, 40000)
}

fn make_dev(master: u64, params: &IntentParams) -> SimDev {
    SimDev::new(params.device_len_required(), substream(master, "ssd"))
}

fn open_dirty(master: u64, dev: &SimDev) -> Vec<u64> {
    let mut ex = SimExecutor::from_seed(master);
    let log = Rc::new(run_to(&mut ex, IntentLog::open(dev.clone())).unwrap());
    log.dirty_regions()
}

// ---------------------------------------------------------------------------

/// Test 1: create -> mark several ranges -> reopen -> the dirty set is
/// identical, and the reopened log reports an unclean shutdown.
#[test]
fn mark_ranges_persist_across_reopen() {
    let _seed = sim_test_seed("mark_ranges_persist_across_reopen");
    let master = _seed.get();
    let params = params_2pair();
    let dev = make_dev(master, &params);

    let mut ex = SimExecutor::from_seed(master);
    let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());
    assert!(log.was_clean_shutdown(), "fresh log is clean");

    {
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(10..13).await.unwrap();
            l.mark_dirty(100..101).await.unwrap();
            l.mark_dirty(4000..4096).await.unwrap();
            // A range straddling into the second bitmap pair.
            l.mark_dirty((REGIONS_PER_PAGE - 5)..(REGIONS_PER_PAGE + 5))
                .await
                .unwrap();
        });
    }
    let expected = log.dirty_regions();
    assert!(
        !log.was_clean_shutdown(),
        "first mark clears the clean flag"
    );
    drop(log);

    // Reopen from a fresh executor: durability, not RAM.
    assert_eq!(
        open_dirty(master + 1, &dev),
        expected,
        "dirty set survives reopen"
    );

    let mut ex = SimExecutor::from_seed(master + 2);
    let log = run_to(&mut ex, IntentLog::open(dev.clone())).unwrap();
    assert!(
        !log.was_clean_shutdown(),
        "reopened log knows the shutdown was unclean"
    );
    assert_eq!(log.params(), &params, "geometry survives reopen");
}

/// Test 2 (signature): a completed `mark_dirty` is durable even when the power
/// cut keeps *no* volatile sectors — proving the flush happened before the call
/// returned.
#[test]
fn completed_mark_is_durable_through_power_cut() {
    let _seed = sim_test_seed("completed_mark_is_durable_through_power_cut");
    let master = _seed.get();
    let params = params_1pair();
    let dev = make_dev(master, &params);

    let mut ex = SimExecutor::from_seed(master);
    let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());

    // Run the mark to full completion, THEN lose all volatile state.
    {
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(42..43).await.unwrap();
        });
    }
    drop(log);
    dev.power_cut_deterministic(|_| false); // keep-none

    assert_eq!(
        open_dirty(master + 1, &dev),
        vec![42],
        "flush-before-return makes the mark survive a keep-none power cut"
    );
}

/// Test 3 (the race): task A and task B both `mark_dirty(r)`, interleaved by the
/// seeded executor. After BOTH complete, a keep-none power cut must still leave
/// `r` dirty — B's completion implies durability too. Swept across many seeds to
/// explore interleavings; the pair does exactly one persist and at least one
/// elision (B waited / joined, never re-persisted).
#[test]
fn concurrent_marks_of_same_region_are_all_durable() {
    let region = 7u64;
    let _seed = sim_test_seed("concurrent_marks_of_same_region_are_all_durable");
    for seed in 0..64u64 {
        let master = _seed.derived(seed);
        let params = params_1pair();
        let dev = make_dev(master, &params);

        let mut ex = SimExecutor::from_seed(master);
        let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());

        // Two tasks race to mark the same region.
        let done = Rc::new(RefCell::new(0u32));
        for _ in 0..2 {
            let l = log.clone();
            let d = done.clone();
            ex.spawn(async move {
                l.mark_dirty(region..region + 1).await.unwrap();
                *d.borrow_mut() += 1;
            });
        }
        {
            let d = done.clone();
            let out = ex.run_until(move || *d.borrow() == 2, 10_000_000);
            assert_eq!(
                out,
                RunOutcome::PredicateMet,
                "seed {seed}: both marks completed"
            );
        }

        let stats = log.stats();
        assert_eq!(
            stats.marks_persisted, 1,
            "seed {seed}: exactly one persist for a single region"
        );
        assert!(
            stats.marks_elided >= 1,
            "seed {seed}: the other mark elided (waited/joined), no re-persist"
        );
        drop(log);

        // Both marks are complete; keep-none must still preserve durability.
        dev.power_cut_deterministic(|_| false);
        assert_eq!(
            open_dirty(master ^ 0xFF, &dev),
            vec![region],
            "seed {seed}: region durable after both marks + keep-none cut"
        );
    }
}

/// Test 4: crash at a sweep of points during a `clear_dirty`; the region reads
/// back either still dirty (stale, safe) or clean, never a corrupt log — open
/// always succeeds via the A/B fallback, and no spurious regions appear.
#[test]
fn crash_mid_clear_is_never_corrupt() {
    let _seed = sim_test_seed("crash_mid_clear_is_never_corrupt");
    let master = _seed.get();
    let params = params_1pair();
    let region = 5u64;

    let mut saw_dirty = 0usize;
    let mut saw_clean = 0usize;

    for k in 0..14u64 {
        let dev = make_dev(master ^ k, &params);

        // Durable baseline: region marked dirty.
        {
            let mut ex = SimExecutor::from_seed(master);
            let log =
                Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());
            let l = log.clone();
            run_to(&mut ex, async move {
                l.mark_dirty(region..region + 1).await.unwrap();
            });
        }
        assert_eq!(open_dirty(master + 1, &dev), vec![region], "baseline dirty");

        // Start a clear, step k times, then cut power (random per-k tear).
        {
            let mut ex = SimExecutor::from_seed(master + 100 + k);
            let log = Rc::new(run_to(&mut ex, IntentLog::open(dev.clone())).unwrap());
            let l = log.clone();
            ex.spawn(async move {
                let _ = l.clear_dirty(&[region]).await;
            });
            for _ in 0..k {
                ex.step();
            }
            dev.power_cut();
        }

        // Reopen: the log must open, and the region is dirty-or-clean only.
        let dirty = open_dirty(master + 200 + k, &dev);
        assert!(
            dirty.is_empty() || dirty == vec![region],
            "k={k}: log corrupt / spurious regions: {dirty:?}"
        );
        if dirty.is_empty() {
            saw_clean += 1;
        } else {
            saw_dirty += 1;
        }
    }

    // The sweep must span the transition (some cuts before, some after).
    assert!(
        saw_dirty > 0,
        "some cut points keep the region dirty (clear lost)"
    );
    assert!(saw_clean > 0, "some cut points land the clear");
}

/// Test 5: clean-shutdown roundtrip. Mark, clear all, record clean shutdown,
/// reopen -> clean with no dirty; then mark again, reopen -> flag is false.
#[test]
fn clean_shutdown_roundtrip() {
    let _seed = sim_test_seed("clean_shutdown_roundtrip");
    let master = _seed.get();
    let params = params_1pair();
    let dev = make_dev(master, &params);

    {
        let mut ex = SimExecutor::from_seed(master);
        let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(1..4).await.unwrap();
            l.clear_dirty(&[1, 2, 3]).await.unwrap();
            assert_eq!(l.stats().dirty_count, 0, "all cleared");
            l.set_clean_shutdown().await.unwrap();
        });
    }

    {
        let mut ex = SimExecutor::from_seed(master + 1);
        let log = run_to(&mut ex, IntentLog::open(dev.clone())).unwrap();
        assert!(
            log.was_clean_shutdown(),
            "reopen sees the recorded clean shutdown"
        );
        assert!(log.dirty_regions().is_empty(), "no dirty regions");
    }

    // A mark after a clean shutdown must clear the flag durably.
    {
        let mut ex = SimExecutor::from_seed(master + 2);
        let log = Rc::new(run_to(&mut ex, IntentLog::open(dev.clone())).unwrap());
        assert!(log.was_clean_shutdown());
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(9..10).await.unwrap();
        });
        assert!(!log.was_clean_shutdown(), "mark clears the RAM flag");
    }
    {
        let mut ex = SimExecutor::from_seed(master + 3);
        let log = run_to(&mut ex, IntentLog::open(dev.clone())).unwrap();
        assert!(!log.was_clean_shutdown(), "clean flag durably cleared");
        assert_eq!(log.dirty_regions(), vec![9]);
    }
}

/// Test 6: a bitmap write error fails the mark and leaves the region Clean in
/// RAM; a retry after the (one-shot) fault clears succeeds and persists.
#[test]
fn write_error_leaves_region_clean_then_retry_succeeds() {
    let _seed = sim_test_seed("write_error_leaves_region_clean_then_retry_succeeds");
    let master = _seed.get();
    let params = params_1pair();
    let dev = make_dev(master, &params);

    let mut ex = SimExecutor::from_seed(master);
    let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());

    // One-shot write error hits the first bitmap page write.
    dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let l = log.clone();
        let res = run_to(&mut ex, async move { l.mark_dirty(3..4).await });
        assert!(
            matches!(res, Err(IntentError::Dev(_))),
            "expected Dev error, got {res:?}"
        );
    }
    assert!(!log.is_dirty(3), "failed mark reverts the region to Clean");
    assert_eq!(log.stats().marks_persisted, 0, "nothing persisted");

    // Fault consumed; retry succeeds.
    {
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(3..4).await.unwrap();
        });
    }
    assert!(log.is_dirty(3), "retry marks the region dirty");
    drop(log);

    // And it is durable.
    assert_eq!(open_dirty(master + 1, &dev), vec![3], "retry persisted");
}

/// Test 6b (M2): the exact create/mark/crash/reopen flow of tests 1–2, but
/// over a sliced [`SimDev`] tail metadata window — where an on-disk log lives
/// (one per parity disk). Proves offset-shifted operation is identical, that a
/// power cut of the UNDERLYING disk tears the sliced log exactly like a
/// dedicated device, and that the log never scribbles outside its slice (the
/// parity-data prefix stays untouched).
#[test]
fn windowed_tail_log_survives_underlying_power_cut() {
    let _seed = sim_test_seed("windowed_tail_log_survives_underlying_power_cut");
    let master = _seed.get();
    const REGION: u64 = 64 * 1024;

    let params = IntentParams::new([0xA5; 16], [0x5A; 16], REGION, 8);
    let intent_len = params.device_len_required();
    let dev = SimDev::new(1 << 20, substream(master, "parity-disk"));
    let usable_u64 = dev.len_bytes() - intent_len;
    let usable = usable_u64 as usize;

    // Create + mark over the dedicated tail intent slice.
    {
        let mut ex = SimExecutor::from_seed(master);
        let window = dev.slice(usable_u64, intent_len).unwrap();
        let log = Rc::new(run_to(&mut ex, IntentLog::create(window, params.clone())).unwrap());
        let l = log.clone();
        run_to(&mut ex, async move {
            l.mark_dirty(2..5).await.unwrap();
        });
    }

    // Tear the UNDERLYING disk with a keep-none power cut: the sliced log
    // must survive purely on its durable (flushed) pages, exactly as a
    // dedicated device would.
    dev.power_cut_deterministic(|_| false);

    // The log never wrote below its slice: the parity-data prefix is
    // untouched (still zero).
    let snap = dev.durable_snapshot();
    assert!(
        snap[..usable].iter().all(|&b| b == 0),
        "intent log scribbled on the parity-data prefix"
    );

    // Reopen through a fresh slice over the same disk.
    let mut ex = SimExecutor::from_seed(master + 1);
    let window = dev.slice(usable_u64, intent_len).unwrap();
    let log = run_to(&mut ex, IntentLog::open(window)).unwrap();
    assert_eq!(log.dirty_regions(), vec![2, 3, 4], "dirty set survives");
    assert_eq!(log.params(), &params, "geometry survives");
    assert!(!log.was_clean_shutdown(), "mark cleared the clean flag");
}

/// Test 7: the same master seed reproduces the exact durable image; a different
/// seed diverges. A wide mark (two bitmap pages + the header clear) is cut
/// mid-flight, so which sectors survive is seed-sensitive.
#[test]
fn same_seed_reproduces_durable_image() {
    fn run(master: u64) -> Vec<u8> {
        let params = params_2pair();
        let dev = make_dev(master, &params);
        let mut ex = SimExecutor::from_seed(master);
        let log = Rc::new(run_to(&mut ex, IntentLog::create(dev.clone(), params.clone())).unwrap());

        // Mark every region: writes both bitmap pages plus the clean-shutdown
        // header clear — many sectors in flight at once.
        let rc = params.region_count();
        let l = log.clone();
        ex.spawn(async move {
            let _ = l.mark_dirty(0..rc).await;
        });
        // Cut power once all three pages are in the volatile cache but before
        // the final flush lands, so per-sector survival is seed-sensitive.
        for _ in 0..4 {
            ex.step();
        }
        dev.power_cut();
        dev.durable_snapshot()
    }

    let seed = sim_test_seed("same_seed_reproduces_durable_image");
    assert_eq!(
        run(seed.get()),
        run(seed.get()),
        "same master seed is byte-identical"
    );
    assert_ne!(
        run(seed.get()),
        run(seed.derived(1)),
        "different seed diverges"
    );
}
