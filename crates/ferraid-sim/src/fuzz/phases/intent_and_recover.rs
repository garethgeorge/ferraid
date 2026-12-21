use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberState,
    PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::testkit::{self, DataSlotSpec, IntentInitMode, ParitySlotSpec, SimIntentMode};
use crate::{FaultAction, OpKind, SimDev, SimExecutor, substream};

use crate::fuzz::geometry::{
    FUZZ_UUID, build_rig, reopen_rig, reopen_rig_all_dirty, reopen_rig_with_absent, rig_params,
};
use crate::fuzz::harness::{Harness, ensure};
use crate::fuzz::types::Failure;

/// F10: Verify sub-granule 512-byte offset/length reads against `h.shadow`
/// whenever a vdev supports 512-byte alignment and is at least 1024 bytes.
pub(in crate::fuzz) fn unaligned_verify_shadow(h: &mut Harness) -> Result<(), Failure> {
    let mut checked = false;
    let mut urng = substream(h.seed, "unaligned-verify");
    let data_lens = h.geo.data_lens.clone();
    for (v, vlen) in data_lens.into_iter().enumerate() {
        let align = h.rig.core.vdev_io_align(v).unwrap_or(4096) as u64;
        if align >= h.geo.granule || vlen < align * 2 {
            continue;
        }
        let max_slots = vlen / align;
        let slot = urng.random_range(1..max_slots);
        let max_len_slots = (max_slots - slot).clamp(1, 3);
        let len_slots = urng.random_range(1..=max_len_slots);
        let off = slot * align;
        let len = (len_slots * align) as usize;
        let expected = h.shadow[v][off as usize..off as usize + len].to_vec();
        let core = h.rig.core.clone();
        let got = h
            .drive(
                async move {
                    let mut buf = AlignedBuf::new(len);
                    core.read(v, off, &mut buf)
                        .await
                        .map_err(|e| format!("unaligned read vdev {v} off {off} len {len}: {e}"))?;
                    Ok::<_, String>(buf.as_slice().to_vec())
                },
                "unaligned verify_shadow",
            )?
            .map_err(|context| h.fail(context))?;
        ensure!(
            h,
            got == expected,
            "unaligned verify_shadow mismatch vdev {v} off {off} len {len}"
        );
        checked = true;
    }
    if checked {
        h.summary.unaligned_verify_runs += 1;
    }
    Ok(())
}

/// F10: Exercise `IntentLocation::External` + `DiskTarget::Intent` fault
/// injection across both `DegradeIntent` and `FailClosed` policies and both
/// transient and fatal `ErrIo`. Asserts that a healthy parity disk is NEVER
/// falsely failed by an external intent error (catches
/// `canary-offarray-fail-parity-on-intent-eio`), that fatal errors latch
/// `intent_degraded`, and that transient errors do NOT latch `intent_degraded`
/// (`P2-C2`).
pub(in crate::fuzz) fn external_intent_fault_phase(h: &mut Harness) -> Result<(), Failure> {
    let mut erng = substream(h.seed, "ext-intent-fault");
    let scratch_seed = h.seed ^ 0x0FFA_117E_0000_0001;
    for policy in [
        ExternalIntentErrorPolicy::DegradeIntent,
        ExternalIntentErrorPolicy::FailClosed,
    ] {
        let mut exe = SimExecutor::from_seed(scratch_seed);
        let data_lens = h.geo.data_lens.clone();
        let g = h.geo.clone();
        let params = rig_params(&g);
        let pcover = testkit::pcover(&data_lens, g.granule);
        let mut data_devs = Vec::with_capacity(data_lens.len());
        let data_specs: Vec<DataSlotSpec> = data_lens
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let ddev = SimDev::with_atomic_unit(
                    len,
                    g.data_au[i],
                    substream(scratch_seed, &format!("ext-d{i}")),
                );
                data_devs.push(ddev.clone());
                DataSlotSpec::healthy(ddev)
            })
            .collect();
        let mut parity_devs = Vec::with_capacity(g.n_parity as usize);
        let mut intent_devs = Vec::with_capacity(g.n_parity as usize);
        let mut parity_specs = Vec::with_capacity(g.n_parity as usize);
        for j in 0..g.n_parity as usize {
            let pdev = SimDev::with_atomic_unit(
                g.parity_dev_len(pcover),
                g.parity_au[j],
                substream(scratch_seed, &format!("ext-p{j}")),
            );
            let idev = SimDev::new(
                g.intent_dev_len(pcover),
                substream(scratch_seed, &format!("ext-i{j}")),
            );
            parity_devs.push(pdev.clone());
            intent_devs.push(idev.clone());
            parity_specs.push(
                ParitySlotSpec::healthy_with_mode(
                    pdev,
                    idev,
                    IntentInitMode::CreateClean,
                    SimIntentMode::External(policy),
                )
                .with_intent_regions(g.intent_regions_override),
            );
        }
        let core = testkit::try_drive(&mut exe, async move {
            testkit::assemble_sim_core(params, data_specs, parity_specs).await
        })
        .map_err(|out| h.fail(format!("external-intent assemble stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;

        let align = core.vdev_io_align(0).unwrap_or(512) as usize;
        let len = align.min(data_lens[0] as usize);
        let mut buf = AlignedBuf::new(len);
        for b in buf.as_mut_slice() {
            *b = erng.random();
        }

        // Step 1: Transient EIO on external intent[0] must return Err, must NOT
        // latch intent_degraded, and must NOT fail Parity(0).
        intent_devs[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: true });
        let t_res = {
            let c = core.clone();
            let b = buf.as_slice().to_vec();
            testkit::try_drive(&mut exe, async move {
                let mut ab = AlignedBuf::new(b.len());
                ab.as_mut_slice().copy_from_slice(&b);
                c.write(0, 0, &ab).await
            })
            .map_err(|out| h.fail(format!("external-intent transient write stalled ({out:?})")))?
        };
        intent_devs[0].clear_faults();
        ensure!(
            h,
            t_res.is_err(),
            "transient external intent EIO unexpectedly succeeded under {policy:?}"
        );
        ensure!(
            h,
            !core.parity_intent_degraded(0),
            "transient external intent EIO latched intent_degraded under {policy:?}"
        );
        let p0_health = core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0))
            .map(|(_, hl)| hl);
        ensure!(
            h,
            p0_health == Some(DiskHealth::Healthy),
            "transient external intent EIO changed Parity(0) health to {p0_health:?} under {policy:?}"
        );

        // Step 2: Fatal EIO on external intent[0] must return Ok (DegradeIntent)
        // or Err (FailClosed), latch intent_degraded, and NEVER fail Parity(0)!
        intent_devs[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
        let f_res = {
            let c = core.clone();
            let b = buf.as_slice().to_vec();
            testkit::try_drive(&mut exe, async move {
                let mut ab = AlignedBuf::new(b.len());
                ab.as_mut_slice().copy_from_slice(&b);
                c.write(0, 0, &ab).await
            })
            .map_err(|out| h.fail(format!("external-intent fatal write stalled ({out:?})")))?
        };
        intent_devs[0].clear_faults();
        match policy {
            ExternalIntentErrorPolicy::DegradeIntent => ensure!(
                h,
                f_res.is_ok(),
                "fatal external intent EIO failed write under DegradeIntent: {f_res:?}"
            ),
            ExternalIntentErrorPolicy::FailClosed => ensure!(
                h,
                f_res.is_err(),
                "fatal external intent EIO succeeded write under FailClosed"
            ),
        }
        let p0_health = core
            .health()
            .into_iter()
            .find(|(d, _)| *d == DiskRef::Parity(0))
            .map(|(_, hl)| hl);
        ensure!(
            h,
            p0_health == Some(DiskHealth::Healthy),
            "fatal external intent EIO falsely failed Parity(0) ({p0_health:?}) under {policy:?}"
        );
        ensure!(
            h,
            core.parity_intent_degraded(0),
            "fatal external intent EIO did not latch intent_degraded under {policy:?}"
        );

        if policy == ExternalIntentErrorPolicy::DegradeIntent {
            // Verify live read-back, settle, power cut, all-dirty reopen + recover, and audit.
            let expected = buf.as_slice().to_vec();
            let got = {
                let c = core.clone();
                testkit::try_drive(&mut exe, async move {
                    let mut rb = AlignedBuf::new(len);
                    c.read(0, 0, &mut rb)
                        .await
                        .map_err(|e| format!("external-intent read-back: {e}"))?;
                    Ok::<_, String>(rb.as_slice().to_vec())
                })
                .map_err(|out| h.fail(format!("external-intent read-back stalled ({out:?})")))?
                .map_err(|e| h.fail(e))?
            };
            ensure!(
                h,
                got == expected,
                "external-intent DegradeIntent read-back mismatch"
            );

            // Settle before power cut because DegradeIntent intentionally skips
            // marking the dead external intent device dirty.
            let c = core.clone();
            testkit::try_drive(&mut exe, async move { c.settle().await })
                .map_err(|out| h.fail(format!("external-intent settle stalled ({out:?})")))?
                .map_err(|e| h.fail(format!("external-intent settle failed: {e}")))?;
            drop(core);
            for d in data_devs.iter().chain(&parity_devs).chain(&intent_devs) {
                d.power_cut();
            }
            exe.clear_tasks();
            let g2 = g.clone();
            let (d2, p2, i2) = (data_devs.clone(), parity_devs.clone(), intent_devs.clone());
            let rig2 = testkit::try_drive(&mut exe, async move {
                reopen_rig_all_dirty(&g2, d2, p2, i2).await
            })
            .map_err(|out| h.fail(format!("external-intent reopen stalled ({out:?})")))?
            .map_err(|e| h.fail(format!("external-intent reopen failed: {e}")))?;
            let c2 = rig2.core.clone();
            let got2 = testkit::try_drive(&mut exe, async move {
                c2.recover().await.map_err(|e| format!("recover: {e}"))?;
                c2.settle().await.map_err(|e| format!("settle: {e}"))?;
                let mut rb = AlignedBuf::new(len);
                c2.read(0, 0, &mut rb)
                    .await
                    .map_err(|e| format!("post-recover read-back: {e}"))?;
                Ok::<_, String>(rb.as_slice().to_vec())
            })
            .map_err(|out| h.fail(format!("external-intent recover stalled ({out:?})")))?
            .map_err(|e| h.fail(format!("external-intent recover failed: {e}")))?;
            ensure!(
                h,
                got2 == expected,
                "external-intent DegradeIntent post-recover read-back mismatch"
            );
            testkit::check_parity(
                &rig2.data,
                &rig2.parity,
                &g.data_lens,
                g.n_parity,
                g.granule,
                None,
            )
            .map_err(|e| h.fail(format!("external-intent DegradeIntent parity audit: {e}")))?;
        }
    }
    h.summary.external_intent_faults += 1;
    Ok(())
}

/// F10: Consequence-based stale-parity replug / epoch fencing flow directly on
/// `h.rig` / `h.exe` / `h.shadow`:
/// 1. Snapshot healthy `p0` + `intent[0]` (carrying `start_epoch`).
/// 2. Fence absent `p0` via `ArrayMeta::fence_absent_parity_for_rw_degraded`.
/// 3. Reopen `h.rig` degraded (`failed_parity = &[0]`), write distinct new bytes
///    to `Data(0)` (updating `h.shadow`), and `settle()`.
/// 4. Replug the stale `p0` + stale `intent[0]` using the production
///    `IntentParams::matches_expected` open-or-recreate branch.
/// 5. Run `recover()` + `settle()`, fail `Data(0)`, and judge with
///    `h.verify_shadow` + `h.audit_durable` (zero direct epoch assertions —
///    catches `canary-stale-parity-epoch` strictly via stale reconstruction!).
pub(in crate::fuzz) fn stale_parity_epoch_phase(h: &mut Harness) -> Result<(), Failure> {
    let start_epoch: u64 = 0;
    let make_uuid = |tag: u8, idx: u8| {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1] = idx;
        b[2..10].copy_from_slice(&h.seed.to_le_bytes());
        Guid(b)
    };
    let pool_guid = PoolGuid::try_new(Guid(FUZZ_UUID)).expect("non-zero pool guid");
    let p0_uuid = PayloadPartUuid::try_new(make_uuid(0xE0, 0)).expect("non-zero parity uuid");
    let mut members = Vec::with_capacity(h.geo.data_lens.len() + h.geo.n_parity as usize);
    for (i, &len) in h.geo.data_lens.iter().enumerate() {
        members.push(MemberMeta::new_data(
            PayloadPartUuid::try_new(make_uuid(0xD0, i as u8)).expect("non-zero data uuid"),
            DataSlot::new(i as u8).expect("valid slot"),
            MemberState::Ok,
            len.max(512),
            None,
        ));
    }
    let p0_idx = members.len();
    members.push(MemberMeta::new_parity(
        p0_uuid,
        ParityKind::P,
        MemberState::Ok,
        h.geo.parity_dev_len(h.pcover()).max(512),
        start_epoch,
        None,
        None,
    ));
    let mut meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: pool_guid,
        array_name: PoolName::new(format!("ep-{}", h.seed)).expect("valid pool name"),
        granule_size: h.geo.granule,
        region_size: h.geo.region,
        io_align: h.geo.data_au.iter().copied().max().unwrap_or(512),
        expected_host_replicas: 1,
        members,
        lineage: vec![],
    };

    let rc = h.geo.intent_region_count(h.pcover());
    let old_params =
        IntentParams::new(FUZZ_UUID, *p0_uuid.as_bytes(), h.geo.region, rc).with_epoch(start_epoch);
    // Stamp h.rig.intents[0] as a clean intent log at `start_epoch` matching `meta`.
    {
        let i0 = h.rig.intents[0].clone();
        let p = old_params.clone();
        h.drive(
            async move { IntentLog::create(i0, p).await.map_err(|e| e.to_string()) },
            "stale parity replug init intent",
        )?
        .map_err(|e| h.fail(format!("stale parity replug init intent: {e}")))?;
    }

    // Snapshot stale p0 + stale intent[0] before degraded R/W.
    let stale_p0_snap = h.rig.parity[0].snapshot();
    let stale_i0_snap = h.rig.intents[0].snapshot();

    // Production fence transition before degraded R/W (do not assert epoch value directly).
    let fenced = meta
        .fence_absent_parity_for_rw_degraded(&[p0_uuid])
        .map_err(|e| h.fail(format!("stale parity replug fence failed: {e}")))?;
    ensure!(
        h,
        fenced == vec![p0_uuid] && meta.members[p0_idx].state == MemberState::Failed,
        "stale parity replug expected P0 fenced Ok->Failed, got fenced={fenced:?} state={:?}",
        meta.members[p0_idx].state
    );
    let expected_params = old_params
        .clone()
        .with_epoch(meta.members[p0_idx].parity_epoch());

    // Reopen h.rig degraded (without p0), write distinct new bytes to Data(0), settle.
    let g = h.geo.clone();
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    h.rig = h
        .drive(
            async move { reopen_rig_with_absent(&g, data, parity, intents, &[], &[0]).await },
            "stale parity replug degraded reopen",
        )?
        .map_err(|e| h.fail(format!("stale parity replug degraded reopen: {e}")))?;

    let align = h.rig.core.vdev_io_align(0).unwrap_or(512) as usize;
    let wlen = align.min(h.geo.data_lens[0] as usize);
    let new_bytes: Vec<u8> = h.shadow[0][..wlen].iter().map(|&b| b ^ 0xFF).collect();
    {
        let core = h.rig.core.clone();
        let pay = new_bytes.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(&pay);
                core.write(0, 0, &buf)
                    .await
                    .map_err(|e| format!("degraded write: {e}"))?;
                core.settle()
                    .await
                    .map_err(|e| format!("degraded settle: {e}"))
            },
            "stale parity replug degraded write",
        )?
        .map_err(|e| h.fail(format!("stale parity replug degraded write: {e}")))?;
    }
    h.shadow[0][..wlen].copy_from_slice(&new_bytes);

    // Replug stale p0 + stale intent[0] through the production `matches_expected` branch.
    h.rig.parity[0].restore(&stale_p0_snap);
    h.rig.intents[0].restore(&stale_i0_snap);
    let g = h.geo.clone();
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let core = h
        .drive(
            async move {
                let layout =
                    ArrayLayout::new(g.granule, g.region, g.data_lens.len() as u32, g.n_parity)
                        .map_err(|e| format!("layout: {e}"))?;
                let mut open_intents = Vec::with_capacity(intents.len());
                for (j, idev) in intents.iter().enumerate() {
                    if j == 0 {
                        let opened = IntentLog::open(idev.clone())
                            .await
                            .map_err(|e| format!("replug open intent[0]: {e}"))?;
                        if opened.params().matches_expected(&expected_params) {
                            open_intents.push(opened);
                        } else {
                            open_intents.push(
                                testkit::create_intent_with_regions(
                                    idev, g.region, rc, FUZZ_UUID, true,
                                )
                                .await?,
                            );
                        }
                    } else {
                        open_intents.push(
                            testkit::open_or_recreate_intent_with_regions(
                                idev, g.region, rc, FUZZ_UUID,
                            )
                            .await?,
                        );
                    }
                }
                let data_members: Vec<SimDev> = data
                    .iter()
                    .zip(&g.data_lens)
                    .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
                    .collect::<Result<_, _>>()?;
                let core =
                    testkit::open_sim_core(layout, data_members, parity.clone(), open_intents)
                        .map_err(|e| format!("replug assemble: {e}"))?;
                core.recover()
                    .await
                    .map_err(|e| format!("replug recover: {e}"))?;
                core.settle()
                    .await
                    .map_err(|e| format!("replug settle: {e}"))?;
                Ok::<_, String>(core)
            },
            "stale parity replug recover",
        )?
        .map_err(|e| h.fail(format!("stale parity replug recover: {e}")))?;
    h.rig.core = core;

    // Fail Data(0) so degraded read reconstructs from parity, then audit parity directly.
    h.rig.core.fail_disk(DiskRef::Data(0));
    h.verify_shadow("stale parity replug read-back")?;
    h.audit_durable("stale parity replug audit")?;
    h.summary.stale_parity_epoch_checks += 1;
    Ok(())
}

/// F10: Inject a transient `ErrIo` during `recover()`, verify `recover()`
/// propagates the error without clearing dirty bits, then clear the fault and
/// confirm a second `recover()` completes cleanly with consistent parity.
pub(in crate::fuzz) fn recover_fault_phase(
    h: &mut Harness,
    rng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let idx = h.summary.recover_fault_runs + 1;
    let scratch_seed = h.seed ^ (idx as u64).wrapping_mul(0xC0FF_EE42_0000_0001);
    let mut exe = SimExecutor::from_seed(scratch_seed);
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move { build_rig(scratch_seed, &g).await })
        .map_err(|out| h.fail(format!("recover-fault build stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    let align = rig.core.vdev_io_align(0).unwrap_or(512) as usize;
    let len = align.min(h.geo.data_lens[0] as usize);
    let mut pay = vec![0u8; len];
    for b in &mut pay {
        *b = rng.random();
    }
    {
        let core = rig.core.clone();
        let p = pay.clone();
        testkit::try_drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(p.len());
            buf.as_mut_slice().copy_from_slice(&p);
            core.write(0, 0, &buf).await.map_err(|e| e.to_string())?;
            core.flush(0).await.map_err(|e| e.to_string())
        })
        .map_err(|out| h.fail(format!("recover-fault write stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    }
    testkit::power_cut_all(&rig);
    let (data, parity, intents) = (rig.data.clone(), rig.parity.clone(), rig.intents.clone());
    let g = h.geo.clone();
    let rig = testkit::try_drive(&mut exe, async move {
        reopen_rig(&g, data, parity, intents).await
    })
    .map_err(|out| h.fail(format!("recover-fault reopen stalled ({out:?})")))?
    .map_err(|context| h.fail(context))?;

    // Inject transient EIO during recover() on a data or parity disk.
    let fault_parity = rng.random_bool(0.5);
    let target_dev = if fault_parity {
        &rig.parity[0]
    } else {
        &rig.data[0]
    };
    let fault_op = if fault_parity {
        OpKind::Write
    } else {
        OpKind::Read
    };
    target_dev.set_fault_all(fault_op, FaultAction::ErrIo { transient: true });
    let rec_err = {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move { core.recover().await })
            .map_err(|out| h.fail(format!("recover-fault recover1 stalled ({out:?})")))?
    };
    target_dev.clear_faults();
    ensure!(
        h,
        rec_err.is_err(),
        "recover() succeeded despite sticky transient {fault_op:?} EIO on {}",
        if fault_parity { "parity[0]" } else { "data[0]" }
    );
    ensure!(
        h,
        !rig.core.dirty_region_union().is_empty(),
        "failed recover() cleared dirty regions"
    );

    // Retry recover() cleanly — must succeed and restore full consistency.
    {
        let core = rig.core.clone();
        testkit::try_drive(&mut exe, async move {
            let r = core.recover().await.map_err(|e| e.to_string())?;
            if r.unrecoverable_granules != 0 {
                return Err(format!("recover retry had unrecoverable: {r:?}"));
            }
            core.settle().await.map_err(|e| e.to_string())
        })
        .map_err(|out| h.fail(format!("recover-fault retry stalled ({out:?})")))?
        .map_err(|context| h.fail(context))?;
    }
    testkit::check_parity(
        &rig.data,
        &rig.parity,
        &h.geo.data_lens,
        h.geo.n_parity,
        h.geo.granule,
        None,
    )
    .map_err(|e| h.fail(format!("recover-fault post-retry parity audit: {e}")))?;
    h.summary.recover_fault_runs += 1;
    Ok(())
}
