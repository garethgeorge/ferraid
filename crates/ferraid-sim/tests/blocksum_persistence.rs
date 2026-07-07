//! Sim-backed persistence tests for the blocksum store.
//!
//! These drive [`BlocksumStore`] over a [`SimDev`] SSD on the deterministic
//! [`SimExecutor`]. The signature test is `crash_mid_flush_never_mixes`: it
//! power-cuts at a sweep of points during a flush and proves every table page
//! reads back as *all-old*, *all-new*, or *all-UNKNOWN* — never a validating
//! page carrying a mix of pre- and post-crash entries.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::rc::Rc;

use ferraid_common::blocksum::{
    BlocksumError, BlocksumParams, BlocksumStore, DiskRef, ENTRIES_PER_PAGE, GranuleHash,
    HASH_UNKNOWN,
};
use ferraid_sim::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

/// A read-back cell: which disk/granule, and the hash it returned.
type Cell = (DiskRef, u64, GranuleHash);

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

/// Suggested small geometry: 2 data + 1 parity disks, 64 granules each.
fn small_params() -> BlocksumParams {
    BlocksumParams::new(
        [0x5a; 16],
        0x1234_5678,
        65536,
        vec![
            (DiskRef::Data(0), 64),
            (DiskRef::Data(1), 64),
            (DiskRef::Parity(0), 64),
        ],
    )
}

/// Every `(disk, granule)` cell of the geometry, in a stable order.
fn all_cells(params: &BlocksumParams) -> Vec<(DiskRef, u64)> {
    let mut v = Vec::new();
    for &(disk, gc) in params.disks() {
        for g in 0..gc {
            v.push((disk, g));
        }
    }
    v
}

fn disk_key(disk: DiskRef) -> (u8, u32) {
    match disk {
        DiskRef::Data(i) => (0, i),
        DiskRef::Parity(i) => (1, i),
    }
}

/// A distinct, non-zero hash for `(tag, disk, granule)`. Different `tag`s (e.g.
/// old=1, new=2) never collide, and no value is [`HASH_UNKNOWN`].
fn mk_hash(tag: u8, disk: DiskRef, g: u64) -> GranuleHash {
    let (role, idx) = disk_key(disk);
    let mut h = [0u8; 16];
    h[0] = tag;
    h[1] = role;
    h[2..6].copy_from_slice(&idx.to_le_bytes());
    h[6..14].copy_from_slice(&g.to_le_bytes());
    h
}

/// Read every cell from a store into an ordered vector.
fn read_all(
    ex: &mut SimExecutor,
    store: &Rc<BlocksumStore<SimDev>>,
    cells: &[(DiskRef, u64)],
) -> Vec<Cell> {
    let out = Rc::new(RefCell::new(Vec::new()));
    let sink = out.clone();
    let s = store.clone();
    let cells = cells.to_vec();
    run_to(ex, async move {
        for &(disk, g) in &cells {
            let h = s.get(disk, g).await.unwrap();
            sink.borrow_mut().push((disk, g, h));
        }
    });
    Rc::try_unwrap(out).unwrap().into_inner()
}

// ---------------------------------------------------------------------------

/// Test 1: create -> put every cell -> flush -> drop -> open -> read back.
#[test]
fn roundtrip_persists_every_cell() {
    let master = 0xF00D;
    let params = small_params();
    let cells = all_cells(&params);
    let dev = SimDev::new(params.device_len_required(), substream(master, "ssd"));

    let mut ex = SimExecutor::from_seed(master);
    let store =
        Rc::new(run_to(&mut ex, BlocksumStore::create(dev.clone(), params.clone())).unwrap());
    {
        let s = store.clone();
        let cells = cells.clone();
        let n = run_to(&mut ex, async move {
            for &(disk, g) in &cells {
                s.put(disk, g, mk_hash(7, disk, g)).await.unwrap();
            }
            s.flush_dirty().await.unwrap()
        });
        // One table page per disk in this geometry.
        assert_eq!(n, 3, "flushed one page per disk");
    }
    drop(store);

    // Reopen from a fresh executor: durability, not cache.
    let mut ex = SimExecutor::from_seed(master + 1);
    let store = Rc::new(run_to(&mut ex, BlocksumStore::open(dev.clone())).unwrap());
    assert_eq!(store.params(), &params, "geometry survives reopen");
    for (disk, g, got) in read_all(&mut ex, &store, &cells) {
        assert_eq!(got, mk_hash(7, disk, g), "cell {disk:?}/{g}");
    }
    assert_eq!(store.cache_stats().invalid_pages_encountered, 0);
}

/// Test 2 (signature): crash at a sweep of points during a flush; every page
/// reads back all-old, all-new, or all-UNKNOWN, and the superblock always opens.
#[test]
fn crash_mid_flush_never_mixes() {
    let master = 0x00C0_FFEE;
    let params = small_params();
    let cells = all_cells(&params);
    let epp = ENTRIES_PER_PAGE as u64;

    let mut saw_old = 0usize;
    let mut saw_new = 0usize;
    let mut saw_unknown = 0usize;

    // For each cut point k, build an independent all-old durable baseline, then
    // overwrite with new, flush for exactly k executor steps, cut power (with a
    // per-k tear pattern), reopen, and classify.
    for k in 0..16u64 {
        let dev = SimDev::new(params.device_len_required(), substream(master ^ k, "ssd"));

        // Baseline: create + old hashes + full flush -> durable.
        {
            let mut ex = SimExecutor::from_seed(master);
            let store = Rc::new(
                run_to(&mut ex, BlocksumStore::create(dev.clone(), params.clone())).unwrap(),
            );
            let s = store.clone();
            let cells2 = cells.clone();
            run_to(&mut ex, async move {
                for &(disk, g) in &cells2 {
                    s.put(disk, g, mk_hash(1, disk, g)).await.unwrap();
                }
                s.flush_dirty().await.unwrap();
            });
        }

        // Overwrite with new, then partial-flush + power cut.
        {
            let mut ex = SimExecutor::from_seed(master + 100 + k);
            let store = Rc::new(run_to(&mut ex, BlocksumStore::open(dev.clone())).unwrap());
            let s = store.clone();
            let cells2 = cells.clone();
            run_to(&mut ex, async move {
                for &(disk, g) in &cells2 {
                    s.put(disk, g, mk_hash(2, disk, g)).await.unwrap();
                }
            });
            let flushing = store.clone();
            ex.spawn(async move {
                let _ = flushing.flush_dirty().await;
            });
            for _ in 0..k {
                ex.step();
            }
            dev.power_cut();
        }

        // Reopen (proves the A/B superblock survives) and classify each page.
        let mut ex = SimExecutor::from_seed(master + 200 + k);
        let store = Rc::new(run_to(&mut ex, BlocksumStore::open(dev.clone())).unwrap());
        let results = read_all(&mut ex, &store, &cells);

        // Group cells by physical page = (disk, granule / ENTRIES_PER_PAGE).
        let mut groups: BTreeMap<(u8, u32, u64), Vec<Cell>> = BTreeMap::new();
        for (disk, g, h) in results {
            let (role, idx) = disk_key(disk);
            groups
                .entry((role, idx, g / epp))
                .or_default()
                .push((disk, g, h));
        }
        for (key, page_cells) in groups {
            let all_old = page_cells.iter().all(|&(d, g, h)| h == mk_hash(1, d, g));
            let all_new = page_cells.iter().all(|&(d, g, h)| h == mk_hash(2, d, g));
            let all_unknown = page_cells.iter().all(|&(_, _, h)| h == HASH_UNKNOWN);
            assert!(
                all_old || all_new || all_unknown,
                "k={k} page {key:?} mixes old/new/unknown entries: {page_cells:?}"
            );
            if all_old {
                saw_old += 1;
            } else if all_new {
                saw_new += 1;
            } else {
                saw_unknown += 1;
            }
        }
    }

    // The sweep must actually span the transition (before, and fully after).
    assert!(saw_old > 0, "some cut points must keep the old page");
    assert!(saw_new > 0, "some cut points must land the new page");
    let _ = saw_unknown; // torn pages are tear-luck dependent, not required
}

/// Test 3: a write error aborts the flush leaving the page dirty; a retry after
/// the (one-shot) fault clears succeeds and the value persists.
#[test]
fn write_error_keeps_page_dirty_then_retry_succeeds() {
    let master = 0x0000_BEEF;
    let params = small_params();
    let dev = SimDev::new(params.device_len_required(), substream(master, "ssd"));
    let mut ex = SimExecutor::from_seed(master);
    let store =
        Rc::new(run_to(&mut ex, BlocksumStore::create(dev.clone(), params.clone())).unwrap());

    let target = DiskRef::Data(0);
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            s.put(target, 0, mk_hash(3, target, 0)).await.unwrap();
        });
    }
    assert_eq!(store.cache_stats().dirty_pages, 1);

    // One-shot write error -> flush returns Dev error, page stays dirty.
    dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let s = store.clone();
        let res = run_to(&mut ex, async move { s.flush_dirty().await });
        assert!(
            matches!(res, Err(BlocksumError::Dev(_))),
            "expected Dev error, got {res:?}"
        );
    }
    assert_eq!(
        store.cache_stats().dirty_pages,
        1,
        "page still dirty after write error"
    );

    // Fault consumed; retry succeeds and clears the dirty set.
    {
        let s = store.clone();
        let n = run_to(&mut ex, async move { s.flush_dirty().await }).unwrap();
        assert!(n >= 1);
    }
    assert_eq!(
        store.cache_stats().dirty_pages,
        0,
        "clean after successful flush"
    );
    drop(store);

    // The value is durable.
    let mut ex = SimExecutor::from_seed(master + 1);
    let store = Rc::new(run_to(&mut ex, BlocksumStore::open(dev.clone())).unwrap());
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            assert_eq!(s.get(target, 0).await.unwrap(), mk_hash(3, target, 0));
        });
    }
}

/// Test 4: the same master seed reproduces the exact durable image; a different
/// seed diverges.
#[test]
fn same_seed_reproduces_durable_image() {
    fn run(master: u64) -> Vec<u8> {
        let params = small_params();
        let cells = all_cells(&params);
        let dev = SimDev::new(params.device_len_required(), substream(master, "ssd"));
        let mut ex = SimExecutor::from_seed(master);
        let store =
            Rc::new(run_to(&mut ex, BlocksumStore::create(dev.clone(), params.clone())).unwrap());
        let s = store.clone();
        run_to(&mut ex, async move {
            for &(disk, g) in &cells {
                s.put(disk, g, mk_hash(2, disk, g)).await.unwrap();
            }
        });
        // Partial flush then power cut: which sectors survive depends on the
        // per-seed device RNG, so the durable image is seed-sensitive.
        let flushing = store.clone();
        ex.spawn(async move {
            let _ = flushing.flush_dirty().await;
        });
        for _ in 0..4 {
            ex.step();
        }
        dev.power_cut();
        dev.durable_snapshot()
    }

    assert_eq!(run(1), run(1), "same master seed is byte-identical");
    assert_ne!(run(1), run(2), "different seed diverges");
}

/// Test 5: budget accounting — dirty pages are pinned (budget may be exceeded),
/// clean pages are trimmed LRU, and evicted pages reload from disk correctly.
/// Also exercises the "don't evict the page being loaded" guard.
#[test]
fn eviction_pins_dirty_and_reloads_clean() {
    let master = 0x00E7_1C71;
    let params = small_params();
    let dev = SimDev::new(params.device_len_required(), substream(master, "ssd"));
    let mut ex = SimExecutor::from_seed(master);
    let store =
        Rc::new(run_to(&mut ex, BlocksumStore::create(dev.clone(), params.clone())).unwrap());
    store.set_max_resident(1);

    let d0 = DiskRef::Data(0);
    let d1 = DiskRef::Data(1);
    let p0 = DiskRef::Parity(0);

    // Two dirty pages are both pinned; the budget of 1 is exceeded.
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            s.put(d0, 0, mk_hash(1, d0, 0)).await.unwrap();
            s.put(d1, 0, mk_hash(1, d1, 0)).await.unwrap();
        });
    }
    assert_eq!(store.cache_stats().dirty_pages, 2);
    assert_eq!(
        store.cache_stats().resident_pages,
        2,
        "dirty pages exceed budget"
    );

    // Reading a third page while both others are dirty must not evict the page
    // being read: it is the only clean page and would otherwise vanish.
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            assert_eq!(s.get(p0, 0).await.unwrap(), HASH_UNKNOWN);
        });
    }
    assert_eq!(
        store.cache_stats().resident_pages,
        3,
        "read page pinned during its load"
    );

    // Flush clears dirt; trimming the budget then evicts clean LRU pages.
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            s.flush_dirty().await.unwrap();
        });
    }
    store.set_max_resident(1);
    assert_eq!(
        store.cache_stats().resident_pages,
        1,
        "clean pages trimmed to budget"
    );

    // Evicted pages reload from durable storage with the right values.
    {
        let s = store.clone();
        run_to(&mut ex, async move {
            assert_eq!(s.get(d0, 0).await.unwrap(), mk_hash(1, d0, 0));
            assert_eq!(s.get(d1, 0).await.unwrap(), mk_hash(1, d1, 0));
        });
    }
    assert_eq!(store.cache_stats().resident_pages, 1);
    assert_eq!(store.cache_stats().invalid_pages_encountered, 0);
}
