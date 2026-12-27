//! `arbitrary::Unstructured`-driven simulation fuzz drivers for coverage-guided
//! libFuzzer (`fuzz_config_2pc`, `fuzz_sync_reentrant`, `fuzz_array_core`) and
//! direct host unit testing (`F7`).
//!
//! Determinism: strictly `ChaCha8Rng` via [`crate::substream`]; zero wall
//! clock, zero OS entropy, zero `SmallRng`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::pin;
use std::rc::Rc;
use std::task::{Context, Waker};

use arbitrary::Unstructured;
use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, ReplicaId, read_best};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_core::sync::async_mutex::AsyncMutex;
use ferraid_core::sync::range_lock::RangeLockTable;

use crate::exec::yield_now;
use crate::fuzz::Failure;
use crate::parser_fuzz::{panic_payload_message, rand_bytes};
use crate::testkit::{
    self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimIntentMode, drive,
};
use crate::{FaultAction, OpKind, SimDev, SimExecutor, substream};
use rand::Rng;

const CFG_DEV_BYTES: u64 = 2 * (PAGE_SIZE as u64);

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    Guid(b)
}

/// `Unstructured`-driven short 1-phase uniform config-mirror op interpreter
/// (`ConfigMirror::{format, update_reporting_failed, read_agree, roll_forward,
/// force_adopt, retain_replicas}` + `SimDev` faults, power cuts, and snapshot
/// rollback).
pub fn fuzz_config_2pc_bytes(data: &[u8]) {
    let mut u = Unstructured::new(data);
    let seed: u64 = u.arbitrary().unwrap_or(0x20C1_0001);
    let placement = if u.arbitrary().unwrap_or(true) {
        ConfigPlacement::OnDisk
    } else {
        ConfigPlacement::Host
    };
    let n_data = u.int_in_range(1..=2usize).unwrap_or(2);
    let n_parity = u.int_in_range(1..=2usize).unwrap_or(1);
    let adopt_first_data =
        matches!(placement, ConfigPlacement::OnDisk) && u.arbitrary().unwrap_or(false);

    let mut members = Vec::with_capacity(n_data + n_parity);
    let mut disk_ids = Vec::new();
    for i in 0..n_data {
        let meta_id = (matches!(placement, ConfigPlacement::OnDisk)
            && !(adopt_first_data && i == 0))
            .then(|| MetaPartUuid::try_new(make_guid(0xF0, i as u8, seed)).expect("non-zero"));
        if let Some(id) = meta_id {
            disk_ids.push(id);
        }
        members.push(MemberMeta::new_data(
            PayloadPartUuid::try_new(make_guid(0xD0, i as u8, seed)).expect("non-zero"),
            DataSlot::new(i as u8).expect("valid slot"),
            MemberState::Ok,
            64 * 1024,
            meta_id,
        ));
    }
    for j in 0..n_parity {
        let meta_id = matches!(placement, ConfigPlacement::OnDisk)
            .then(|| MetaPartUuid::try_new(make_guid(0xF8, j as u8, seed)).expect("non-zero"));
        if let Some(id) = meta_id {
            disk_ids.push(id);
        }
        members.push(MemberMeta::new_parity(
            PayloadPartUuid::try_new(make_guid(0xE0, j as u8, seed)).expect("non-zero"),
            ParityKind::try_from(j as u8).expect("valid parity"),
            MemberState::Ok,
            64 * 1024,
            0,
            meta_id,
            None,
        ));
    }
    let has_host = match placement {
        ConfigPlacement::Host => true,
        ConfigPlacement::OnDisk => disk_ids.len() == 1 || u.arbitrary().unwrap_or(true),
    };
    let pool_guid = PoolGuid::try_new(make_guid(0xAA, 0, seed)).expect("non-zero");
    let init_name = PoolName::new("fuzz-init").expect("valid name");
    let init_meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: placement,
        array_guid: pool_guid,
        array_name: init_name.clone(),
        granule_size: 4096,
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };

    let disks: Vec<SimDev> = (0..disk_ids.len())
        .map(|i| SimDev::new(CFG_DEV_BYTES, substream(seed, &format!("d-{i}"))))
        .collect();
    let host: Option<SimDev> = has_host.then(|| SimDev::new(CFG_DEV_BYTES, substream(seed, "h-0")));

    let tagged = || -> Vec<(SimDev, ReplicaId)> {
        let mut out: Vec<(SimDev, ReplicaId)> = disks
            .iter()
            .zip(&disk_ids)
            .map(|(d, &id)| (d.clone(), ReplicaId::Disk(id)))
            .collect();
        if let Some(ref h) = host {
            out.push((h.clone(), ReplicaId::Host(0)));
        }
        out
    };

    let reentrant: bool = u.arbitrary().unwrap_or(true);
    let mut ex = SimExecutor::from_seed(seed);
    ex.set_reentrant(reentrant);
    let mut mirror = drive(&mut ex, ConfigMirror::format(tagged(), init_meta))
        .expect("initial config format succeeds");
    let mut model: BTreeMap<u64, PoolName> = BTreeMap::new();
    model.insert(1, init_name);
    let mut committed_seq = 1u64;
    let mut saved_host = host.as_ref().map(|h| (1u64, h.snapshot()));
    let mut edit = 1u64;

    let check_converged = |ex: &mut SimExecutor,
                           model: &BTreeMap<u64, PoolName>,
                           committed_seq: u64|
     -> ConfigMirror<SimDev> {
        let reps = tagged();
        let (m_out, _) = drive(ex, async move {
            ConfigMirror::assemble(reps, Some(&pool_guid)).await
        })
        .expect("assemble succeeds");
        let seq = m_out.seqno();
        assert!(
            seq >= committed_seq,
            "seqno regressed {seq} < {committed_seq}"
        );
        let want = model.get(&seq).expect("converged seqno recorded in model");
        assert_eq!(&m_out.current().array_name, want);
        let active_disk_uuids: std::collections::BTreeSet<MetaPartUuid> = m_out
            .current()
            .members
            .iter()
            .filter(|m| m.state == MemberState::Ok)
            .filter_map(|m| m.meta_part_uuid)
            .collect();
        for (d, id) in tagged() {
            if let ReplicaId::Disk(mpu) = id
                && !active_disk_uuids.contains(&mpu)
            {
                continue;
            }
            let best = drive(ex, async move { read_best(&d, Some(&pool_guid)).await })
                .expect("read_best ok")
                .expect("slot present");
            assert_eq!(best.seqno, seq);
        }
        m_out
    };

    let ops = u.int_in_range(1..=12usize).unwrap_or(4);
    for step in 0..ops {
        let mut all_devs: Vec<SimDev> = disks.clone();
        if let Some(ref h) = host {
            all_devs.push(h.clone());
        }
        match u.int_in_range(0..=5u8).unwrap_or(0) {
            // Clean update.
            0 => {
                if let Some(ref h) = host {
                    saved_host = Some((committed_seq, h.snapshot()));
                }
                edit += 1;
                let name = PoolName::new(format!("u-{step}-{edit}")).expect("valid name");
                let n = name.clone();
                let (m_out, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update(|doc| doc.array_name = n).await;
                    (m, r)
                });
                mirror = m_out;
                let s = res.expect("clean update succeeds");
                assert!(s > committed_seq, "seqno must advance");
                committed_seq = s;
                model.insert(s, name);
            }
            // Faulted update + clear + re-assemble/roll_forward.
            1..=2 => {
                edit += 1;
                let name = PoolName::new(format!("f-{step}-{edit}")).expect("valid name");
                let victim = u.int_in_range(0..=(all_devs.len() - 1)).unwrap_or(0);
                let op_kind = if u.arbitrary().unwrap_or(true) {
                    OpKind::Write
                } else {
                    OpKind::Flush
                };
                let transient = u.arbitrary().unwrap_or(true);
                all_devs[victim].push_fault(op_kind, FaultAction::ErrIo { transient });
                model.insert(mirror.next_seqno(), name.clone());
                let n = name.clone();
                let (surv, _res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update_reporting_failed(|doc| doc.array_name = n).await;
                    (m, r)
                });
                for d in &all_devs {
                    d.clear_faults();
                }
                committed_seq = committed_seq.max(surv.seqno());
                let reps = tagged();
                let ro = drive(&mut ex, async move {
                    ConfigMirror::read_agree(reps, Some(&pool_guid)).await
                })
                .expect("post-fault read_agree converges");
                let (m_out, rf) = drive(&mut ex, async move {
                    let mut m = ro;
                    let r = m.roll_forward().await;
                    (m, r)
                });
                rf.expect("post-fault roll_forward succeeds");
                mirror = m_out;
                committed_seq = committed_seq.max(mirror.seqno());
                model
                    .entry(mirror.seqno())
                    .or_insert_with(|| mirror.current().array_name);
            }
            // Mid-update power cut + optional host OS snapshot rollback.
            3..=4 => {
                if let Some(ref h) = host {
                    saved_host = Some((committed_seq, h.snapshot()));
                }
                edit += 1;
                let name = PoolName::new(format!("c-{step}-{edit}")).expect("valid name");
                model.insert(mirror.next_seqno(), name.clone());
                {
                    let n = name.clone();
                    let mut m = mirror;
                    ex.spawn(async move {
                        let _ = m.update(|doc| doc.array_name = n).await;
                    });
                }
                let steps = u.int_in_range(1..=20usize).unwrap_or(5);
                for _ in 0..steps {
                    ex.step();
                }
                ex.clear_tasks();
                for d in &all_devs {
                    d.power_cut();
                }
                let mut rolled_seq: Option<u64> = None;
                if matches!(placement, ConfigPlacement::OnDisk)
                    && u.arbitrary().unwrap_or(false)
                    && let (Some(h), Some((s, snap))) = (&host, &saved_host)
                {
                    h.restore(snap);
                    rolled_seq = Some(*s);
                }
                let reps = tagged();
                mirror = match drive(&mut ex, async move {
                    ConfigMirror::assemble(reps, Some(&pool_guid)).await
                }) {
                    Ok((m_out, _)) => m_out,
                    Err(ConfigStoreError::LineageDiverged {
                        older_seq,
                        newer_seq,
                        ..
                    }) if rolled_seq == Some(older_seq)
                        && newer_seq.saturating_sub(older_seq) >= 2 =>
                    {
                        let mut best_doc = None;
                        for d in &disks {
                            if let Some(doc) = drive(&mut ex, {
                                let dc = d.clone();
                                async move { read_best(&dc, Some(&pool_guid)).await }
                            })
                            .expect("read_best ok")
                                && best_doc.as_ref().is_none_or(
                                    |b: &ferraid_core::config_store::DecodedConfigPage| {
                                        doc.seqno > b.seqno
                                    },
                                )
                            {
                                best_doc = Some(doc);
                            }
                        }
                        let doc = best_doc.expect("at least one readable disk");
                        let chosen = doc.meta.array_name.clone();
                        let reps: Vec<_> =
                            tagged().into_iter().map(|(d, id)| (d, id, ())).collect();
                        let forced = drive(&mut ex, async move {
                            ConfigMirror::force_adopt(reps, &doc, 0).await
                        })
                        .expect("force_adopt succeeds");
                        model.insert(forced.seqno(), chosen);
                        forced
                    }
                    Err(e) => panic!("post-cut assemble failed unexpectedly: {e}"),
                };
                committed_seq = committed_seq.max(mirror.seqno());
                model
                    .entry(mirror.seqno())
                    .or_insert_with(|| mirror.current().array_name);
            }
            // Converged-state consistency check across every replica.
            _ => {
                mirror = check_converged(&mut ex, &model, committed_seq);
            }
        }
    }

    // Always verify final converged state across every replica.
    let _ = mirror;
    let _ = check_converged(&mut ex, &model, committed_seq);
}

/// `Unstructured`-driven fuzzer for `RangeLockTable` and `AsyncMutex` running
/// under `SimExecutor` with randomized inline re-entrant waking (`P0-4`).
/// Verifies strict mutual exclusion / non-overlapping range grants,
/// cancel-drop safety, and zero `BorrowMutError` panics.
pub fn fuzz_sync_reentrant_bytes(data: &[u8]) {
    let mut u = Unstructured::new(data);
    let seed: u64 = u.arbitrary().unwrap_or(0x51C0_0001);
    let max_granule = u.int_in_range(2..=12u64).unwrap_or(6);
    let n_tasks = u.int_in_range(2..=10usize).unwrap_or(5);

    let table = Rc::new(RangeLockTable::new());
    let mutex = Rc::new(AsyncMutex::new());
    let active_ranges: Rc<RefCell<Vec<(u64, u64)>>> = Rc::new(RefCell::new(Vec::new()));
    let mutex_held = Rc::new(RefCell::new(false));
    let completed = Rc::new(RefCell::new(0usize));

    let reentrant: bool = u.arbitrary().unwrap_or(true);
    let mut ex = SimExecutor::from_seed(seed);
    ex.set_reentrant(reentrant);

    for _ in 0..n_tasks {
        let mode = u.int_in_range(0..=4u8).unwrap_or(0);
        let start = u.int_in_range(0..=(max_granule - 1)).unwrap_or(0);
        let len = u
            .int_in_range(1..=(max_granule - start).min(4))
            .unwrap_or(1);
        let end = start + len;
        let hold_yields = u.int_in_range(0..=3usize).unwrap_or(1);
        let cancel_yields = u.int_in_range(0..=3usize).unwrap_or(1);
        let drop_early = u.arbitrary().unwrap_or(false);

        let table = table.clone();
        let mutex = mutex.clone();
        let active_ranges = active_ranges.clone();
        let mutex_held = mutex_held.clone();
        let completed = completed.clone();

        ex.spawn(async move {
            match mode {
                0..=1 => {
                    if drop_early {
                        // Poll once (registering a waiter if contended), optionally yield so
                        // later tasks queue behind us or wake us, then drop to test mid-queue
                        // and post-wake cancel-safety.
                        {
                            let mut fut = pin!(table.lock(start..end));
                            let mut cx = Context::from_waker(Waker::noop());
                            let maybe_guard = fut.as_mut().poll(&mut cx);
                            if maybe_guard.is_pending() {
                                for _ in 0..cancel_yields {
                                    yield_now().await;
                                }
                            }
                            drop(maybe_guard);
                        }
                    }
                    let _guard = table.lock(start..end).await;
                    {
                        let mut cur = active_ranges.borrow_mut();
                        for &(s, e) in cur.iter() {
                            assert!(
                                end <= s || start >= e,
                                "RangeLockTable overlap: held {s}..{e}, acquired {start}..{end}"
                            );
                        }
                        cur.push((start, end));
                    }
                    for _ in 0..hold_yields {
                        yield_now().await;
                    }
                    {
                        let mut cur = active_ranges.borrow_mut();
                        if let Some(pos) = cur.iter().position(|&r| r == (start, end)) {
                            cur.remove(pos);
                        }
                    }
                }
                2 => {
                    if drop_early {
                        // Poll once (registering a waiter if contended) then drop to test cancel-safety.
                        let mut cx = Context::from_waker(Waker::noop());
                        let _ = pin!(mutex.lock()).as_mut().poll(&mut cx);
                    }
                    let _guard = mutex.lock().await;
                    assert!(
                        !*mutex_held.borrow(),
                        "AsyncMutex mutual exclusion violated!"
                    );
                    *mutex_held.borrow_mut() = true;
                    for _ in 0..hold_yields {
                        yield_now().await;
                    }
                    *mutex_held.borrow_mut() = false;
                }
                3 => {
                    // Dedicated mid-queue / post-wake waiter cancellation task:
                    // parks a wide or arbitrary range, yields while other tasks
                    // queue behind it (or release ahead of it), then cancels
                    // without acquiring so `LockFuture::drop` must hand off wakeups.
                    {
                        let mut fut = pin!(table.lock(start..end));
                        let mut cx = Context::from_waker(Waker::noop());
                        let maybe_guard = fut.as_mut().poll(&mut cx);
                        for _ in 0..cancel_yields {
                            yield_now().await;
                        }
                        drop(maybe_guard);
                    }
                }
                _ => {
                    // Acquire RangeLock then AsyncMutex in consistent order.
                    let _rg = table.lock(start..end).await;
                    let _mg = mutex.lock().await;
                    assert!(!*mutex_held.borrow(), "AsyncMutex overlap inside RangeLock");
                    *mutex_held.borrow_mut() = true;
                    yield_now().await;
                    *mutex_held.borrow_mut() = false;
                }
            }
            *completed.borrow_mut() += 1;
        });
    }

    let c = completed.clone();
    let out = ex.run_until(move || *c.borrow() == n_tasks, 100_000);
    assert_eq!(
        out,
        crate::RunOutcome::PredicateMet,
        "sync reentrant fuzz stalled/deadlocked: {out:?}"
    );
    assert!(active_ranges.borrow().is_empty(), "range locks leaked");
    assert!(!*mutex_held.borrow(), "mutex leaked");
}

/// `Unstructured`-driven compact `ArrayCore<SimDev>` op interpreter verifying
/// shadow read-back consistency and durable parity across writes, flushes,
/// settles, `clear_idle`, degraded failures/absences, power cuts + `recover`,
/// `scrub`, and `verify`.
pub fn fuzz_array_core_bytes(data: &[u8]) {
    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;
    const DISK_LEN: u64 = 2 * REGION;
    const UUID: [u8; 16] = [0xAC; 16];

    let mut u = Unstructured::new(data);
    let seed: u64 = u.arbitrary().unwrap_or(0xA44A_0001);
    let n_data = u.int_in_range(2..=3usize).unwrap_or(2);
    let n_par = u.int_in_range(1..=2usize).unwrap_or(1);
    let use_external = u.arbitrary().unwrap_or(false);
    let params = RigParams::new(GRANULE, REGION, UUID);

    let data_devs: Vec<SimDev> = (0..n_data)
        .map(|i| SimDev::with_atomic_unit(DISK_LEN, 512, substream(seed, &format!("d-{i}"))))
        .collect();
    let par_devs: Vec<SimDev> = (0..n_par)
        .map(|j| SimDev::with_atomic_unit(DISK_LEN, 512, substream(seed, &format!("p-{j}"))))
        .collect();
    let intent_devs: Vec<SimDev> = (0..n_par)
        .map(|j| {
            let rc = DISK_LEN.div_ceil(REGION);
            SimDev::new(
                ferraid_core::intent::device_len_required(rc),
                substream(seed, &format!("i-{j}")),
            )
        })
        .collect();

    let build_core = |d_devs: &[SimDev],
                      p_devs: &[SimDev],
                      i_devs: &[SimDev],
                      absent_d: &[usize],
                      failed_p: &[usize],
                      init_mode: IntentInitMode| {
        let d_specs: Vec<DataSlotSpec> = d_devs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if absent_d.contains(&i) {
                    DataSlotSpec::absent(DISK_LEN, 512)
                } else {
                    DataSlotSpec::healthy(d.clone())
                }
            })
            .collect();
        let p_specs: Vec<ParitySlotSpec> = p_devs
            .iter()
            .zip(i_devs)
            .enumerate()
            .map(|(j, (p, i))| {
                if failed_p.contains(&j) {
                    ParitySlotSpec::failed(DISK_LEN, 512)
                } else if use_external {
                    ParitySlotSpec::healthy_with_mode(
                        p.clone(),
                        i.clone(),
                        init_mode,
                        SimIntentMode::External(ExternalIntentErrorPolicy::DegradeIntent),
                    )
                } else {
                    ParitySlotSpec::healthy(p.clone(), i.clone(), init_mode)
                }
            })
            .collect();
        testkit::assemble_sim_core(params, d_specs, p_specs)
    };

    let reentrant: bool = u.arbitrary().unwrap_or(true);
    let mut ex = SimExecutor::from_seed(seed);
    ex.set_reentrant(reentrant);
    let mut core = drive(
        &mut ex,
        build_core(
            &data_devs,
            &par_devs,
            &intent_devs,
            &[],
            &[],
            IntentInitMode::CreateClean,
        ),
    )
    .expect("assemble array core");

    let mut shadow = vec![vec![0u8; DISK_LEN as usize]; n_data];
    let mut absent_data: Vec<usize> = Vec::new();
    let mut failed_parity: Vec<usize> = Vec::new();
    let mut tick = 0u64;

    let ops = u.int_in_range(1..=16usize).unwrap_or(6);
    for _ in 0..ops {
        let op = u.int_in_range(0..=10u8).unwrap_or(0);
        match op {
            // Write aligned chunk to a healthy data vdev.
            0..=2 => {
                let v = u.int_in_range(0..=(n_data - 1)).unwrap_or(0);
                if absent_data.contains(&v) {
                    continue;
                }
                let max_slots = (DISK_LEN / 512) as usize;
                let slot = u.int_in_range(0..=(max_slots - 1)).unwrap_or(0);
                let len_slots = u.int_in_range(1..=(max_slots - slot).min(8)).unwrap_or(1);
                let off = (slot * 512) as u64;
                let len = len_slots * 512;
                let fill: u8 = u.arbitrary().unwrap_or(0x55);
                let mut payload = vec![fill; len];
                let raw_take = u.int_in_range(0..=len.min(16).min(u.len())).unwrap_or(0);
                if let Ok(raw) = u.bytes(raw_take) {
                    payload[..raw_take].copy_from_slice(raw);
                }
                let c = core.clone();
                let p = payload.clone();
                let res = drive(&mut ex, async move {
                    let mut buf = AlignedBuf::new(p.len());
                    buf.as_mut_slice().copy_from_slice(&p);
                    c.write(v, off, &buf).await
                });
                if absent_data.is_empty() && failed_parity.is_empty() {
                    res.expect("healthy write succeeds");
                    shadow[v][off as usize..off as usize + len].copy_from_slice(&payload);
                } else if res.is_ok() {
                    shadow[v][off as usize..off as usize + len].copy_from_slice(&payload);
                }
            }
            // Read and verify against shadow.
            3 => {
                let v = u.int_in_range(0..=(n_data - 1)).unwrap_or(0);
                let slot = u
                    .int_in_range(0..=((DISK_LEN / 512) as usize - 1))
                    .unwrap_or(0);
                let off = (slot * 512) as u64;
                let len = 512usize;
                let c = core.clone();
                let got = drive(&mut ex, async move {
                    let mut buf = AlignedBuf::new(len);
                    c.read(v, off, &mut buf)
                        .await
                        .map(|()| buf.as_slice().to_vec())
                });
                if absent_data.contains(&v) && absent_data.len() + failed_parity.len() > n_par {
                    assert!(got.is_err(), "beyond-tolerance absent read succeeded");
                } else if absent_data.len() + failed_parity.len() <= n_par {
                    let bytes = got.expect("within-tolerance read succeeds");
                    assert_eq!(bytes, &shadow[v][off as usize..off as usize + len]);
                } else if let Ok(bytes) = got {
                    assert_eq!(bytes, &shadow[v][off as usize..off as usize + len]);
                }
            }
            // Flush one vdev.
            4 => {
                let v = u.int_in_range(0..=(n_data - 1)).unwrap_or(0);
                let c = core.clone();
                let res = drive(&mut ex, async move { c.flush(v).await });
                if absent_data.is_empty() && failed_parity.is_empty() {
                    res.expect("healthy flush succeeds");
                }
            }
            // Settle + verify shadow + parity audit when healthy.
            5 => {
                let c = core.clone();
                let res = drive(&mut ex, async move { c.settle().await });
                if absent_data.is_empty() && failed_parity.is_empty() {
                    res.expect("healthy settle succeeds");
                    let lens = vec![DISK_LEN; n_data];
                    let sh = shadow.clone();
                    let c = core.clone();
                    drive(&mut ex, async move {
                        testkit::verify_all(&c, &lens, &sh, GRANULE).await
                    })
                    .expect("verify_all ok");
                    let shadow_refs: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                    testkit::check_parity_against_images(
                        &shadow_refs,
                        &par_devs,
                        512,
                        n_par as u32,
                        GRANULE,
                        None,
                    )
                    .expect("parity matches shadow after settle");
                }
            }
            // clear_idle.
            6 => {
                tick = tick.saturating_add(u.int_in_range(0..=100u64).unwrap_or(0));
                let dwell = u.int_in_range(0..=50u64).unwrap_or(0);
                let c = core.clone();
                let res = drive(&mut ex, async move { c.clear_idle(tick, dwell).await });
                if absent_data.is_empty() && failed_parity.is_empty() {
                    res.expect("healthy clear_idle succeeds");
                }
            }
            // Power cut + reopen + recover (keeping within-tolerance degraded state).
            7 => {
                let c = core.clone();
                let flush_res = drive(&mut ex, async move { c.flush_all().await });
                if absent_data.is_empty() && failed_parity.is_empty() {
                    flush_res.expect("healthy flush_all succeeds");
                }
                for d in data_devs.iter().chain(&par_devs).chain(&intent_devs) {
                    d.power_cut();
                }
                core = drive(
                    &mut ex,
                    build_core(
                        &data_devs,
                        &par_devs,
                        &intent_devs,
                        &absent_data,
                        &failed_parity,
                        IntentInitMode::OpenOrRecreate,
                    ),
                )
                .expect("reopen after power_cut");
                let c = core.clone();
                let rep = drive(&mut ex, async move { c.recover().await }).expect("recover ok");
                if absent_data.len() + failed_parity.len() <= n_par {
                    assert_eq!(rep.unrecoverable_granules, 0);
                }
            }
            // Scrub / verify (when all healthy).
            8 => {
                if absent_data.is_empty()
                    && failed_parity.is_empty()
                    && core.health().iter().all(|(_, h)| *h == DiskHealth::Healthy)
                {
                    let c = core.clone();
                    if u.arbitrary().unwrap_or(false) {
                        let rep = drive(&mut ex, async move { c.verify_step(4).await })
                            .expect("healthy verify_step succeeds");
                        assert_eq!(rep.mismatched_granules, 0, "healthy verify saw mismatches");
                        let _ = core.cancel_verify();
                    } else {
                        let rep = drive(&mut ex, async move { c.scrub_step(4).await })
                            .expect("healthy scrub_step succeeds");
                        assert_eq!(rep.repaired_parity, 0, "healthy scrub repaired parity");
                        let _ = core.cancel_scrub();
                    }
                }
            }
            // Mark a data disk absent (staying within parity tolerance).
            9 => {
                if absent_data.len() + failed_parity.len() < n_par {
                    let v = u.int_in_range(0..=(n_data - 1)).unwrap_or(0);
                    if !absent_data.contains(&v) {
                        core.mark_absent(DiskRef::Data(v as u32));
                        absent_data.push(v);
                    }
                }
            }
            // Mark a parity disk absent/failed (staying within parity tolerance).
            _ => {
                if absent_data.len() + failed_parity.len() < n_par {
                    let j = u.int_in_range(0..=(n_par - 1)).unwrap_or(0);
                    if !failed_parity.contains(&j) {
                        core.mark_absent(DiskRef::Parity(j as u32));
                        failed_parity.push(j);
                    }
                }
            }
        }
    }

    // Final settle & verify if all disks healthy.
    if absent_data.is_empty() && failed_parity.is_empty() {
        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).expect("final settle");
        let shadow_refs: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
        testkit::check_parity_against_images(
            &shadow_refs,
            &par_devs,
            512,
            n_par as u32,
            GRANULE,
            None,
        )
        .expect("final parity audit");
    }
}

/// Run one seeded deterministic host fuzz iteration feeding arbitrary byte
/// streams into [`fuzz_config_2pc_bytes`], [`fuzz_sync_reentrant_bytes`], and
/// [`fuzz_array_core_bytes`].
pub fn fuzz_sim_bytes_one(seed: u64, rounds: usize) -> Result<u64, Failure> {
    let mut rng = substream(seed, "sim-bytes");
    let mut inputs = 0u64;
    for round in 0..rounds {
        let len = rng.random_range(0..=256usize);
        let input = rand_bytes(&mut rng, len);
        for (name, f) in [
            ("config_2pc_bytes", fuzz_config_2pc_bytes as fn(&[u8])),
            (
                "sync_reentrant_bytes",
                fuzz_sync_reentrant_bytes as fn(&[u8]),
            ),
            ("array_core_bytes", fuzz_array_core_bytes as fn(&[u8])),
        ] {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(&input))) {
                return Err(Failure::new(
                    "sim-bytes",
                    None,
                    seed,
                    format!(
                        "{name} panicked at round {round}: {}",
                        panic_payload_message(payload)
                    ),
                ));
            }
            inputs += 1;
        }
    }
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_fuzz_drivers_handle_empty_and_seeded_inputs() {
        for input in [
            &[][..],
            &[0u8; 64][..],
            &[0xFFu8; 64][..],
            &(0..128u8).collect::<Vec<_>>()[..],
        ] {
            fuzz_config_2pc_bytes(input);
            fuzz_sync_reentrant_bytes(input);
            fuzz_array_core_bytes(input);
        }
    }

    #[test]
    fn sim_bytes_seed_0xc6e6b7ff658eae6a_regression() {
        fuzz_sim_bytes_one(0xc6e6b7ff658eae6a, 16)
            .expect("warm-restart roll_forward flush regression must pass");
    }
}
