//! Harness validation: with the `canary-stale-parity-epoch` bug compiled in
//! (`ArrayMeta::fence_absent_parity_for_rw_degraded` skips bumping
//! `parity_epoch` AND `IntentParams::matches_expected` skips comparing
//! `parity_epoch`), a stale `P=1` parity disk replugged after degraded R/W
//! guest writes (or after a foreign-import `bump_all_parity_epochs`) slips past
//! the epoch gate with `clean_shutdown = true, dirty = 0`, skipping parity
//! resync. Failing `d0` and reconstructing from stale `p0` MUST then produce an
//! oracle mismatch, proving our stale-parity epoch suite is genuinely
//! falsifiable.
#![cfg(feature = "canary-stale-parity-epoch")]

use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{IntentLog, IntentParams, device_len_required};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberState, PartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{data_inits, drive, max_io_align, open_sim_core};
use ferraid_sim::{SimDev, SimExecutor, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

const PAGE: u64 = PAGE_SIZE as u64;
const CONFIG_DEV_BYTES: u64 = 2 * PAGE;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

type SimCore = ArrayCore<SimDev>;

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    Guid(b)
}

fn make_buf(len: usize, rng: &mut ChaCha8Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    for byte in b.as_mut_slice() {
        *byte = rng.random();
    }
    b
}

fn make_distinct_buf(prev: &[u8], rng: &mut ChaCha8Rng) -> AlignedBuf {
    let mut b = make_buf(prev.len(), rng);
    if b.as_slice() == prev {
        b.as_mut_slice()[0] ^= 0xFF;
    }
    b
}

async fn verify_vdev_against_oracle(
    core: &SimCore,
    vdev: usize,
    oracle: &[u8],
) -> Result<(), String> {
    let mut off = 0u64;
    let total = oracle.len() as u64;
    while off < total {
        let chunk = GRANULE.min(total - off) as usize;
        let mut buf = AlignedBuf::new(chunk);
        core.read(vdev, off, &mut buf)
            .await
            .map_err(|e| format!("read vdev {vdev} off {off}: {e}"))?;
        if buf.as_slice() != &oracle[off as usize..off as usize + chunk] {
            return Err(format!(
                "degraded read mismatch on d{vdev} at off {off} len {chunk} (stale parity served obsolete bytes)"
            ));
        }
        off += chunk as u64;
    }
    Ok(())
}

fn make_part_uuid(tag: u8, idx: u8, salt: u64) -> PartUuid {
    PartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero part uuid")
}

fn make_pool_guid(tag: u8, idx: u8, salt: u64) -> PoolGuid {
    PoolGuid::try_new(make_guid(tag, idx, salt)).expect("non-zero pool guid")
}

struct CanaryRig {
    array_guid: PoolGuid,
    p0_guid: PartUuid,
    data_lens: Vec<u64>,
    parity_len: u64,
    region_count: u64,
    data_devs: Vec<SimDev>,
    data_metas: Vec<SimDev>,
    data_meta_guids: Vec<PartUuid>,
    p0_payload: SimDev,
    p0_meta: SimDev,
    p0_meta_guid: PartUuid,
    p0_intent: SimDev,
    host: SimDev,
    oracle: Vec<Vec<u8>>,
}

impl CanaryRig {
    fn build(ex: &mut SimExecutor, seed: u64, rng: &mut ChaCha8Rng) -> Self {
        let n_data: usize = rng.random_range(1..=3);
        let regions: u64 = rng.random_range(2..=4);
        let disk_len = regions * REGION;
        let data_lens = vec![disk_len; n_data];
        let parity_len = disk_len;
        let region_count = parity_len.div_ceil(REGION);
        let array_guid = make_pool_guid(0xAA, 0, seed);
        let p0_guid = make_part_uuid(0xE0, 0, seed);

        let data_devs: Vec<SimDev> = (0..n_data)
            .map(|i| SimDev::with_atomic_unit(disk_len, 4096, substream(seed, &format!("d{i}"))))
            .collect();
        let data_metas: Vec<SimDev> = (0..n_data)
            .map(|i| SimDev::new(CONFIG_DEV_BYTES, substream(seed, &format!("d{i}-meta"))))
            .collect();
        let p0_payload = SimDev::with_atomic_unit(parity_len, 4096, substream(seed, "p0"));
        let p0_meta = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "p0-meta"));
        let p0_intent = SimDev::new(
            device_len_required(region_count),
            substream(seed, "p0-intent"),
        );
        let host = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "host"));

        let mut members = Vec::with_capacity(n_data + 1);
        let mut data_meta_guids = Vec::with_capacity(n_data);
        for i in 0..n_data {
            let dmeta = make_part_uuid(0xF0, i as u8, seed);
            data_meta_guids.push(dmeta);
            members.push(MemberMeta::new_data(
                make_part_uuid(0xD0, i as u8, seed),
                DataSlot::new(i as u8).expect("valid data slot"),
                MemberState::Ok,
                disk_len,
                Some(dmeta),
            ));
        }
        let p0_meta_guid = make_part_uuid(0xF8, 0, seed);
        members.push(MemberMeta::new_parity(
            p0_guid,
            ParityKind::P,
            MemberState::Ok,
            parity_len,
            0,
            Some(p0_meta_guid),
            Some(make_part_uuid(0xE8, 0, seed)),
        ));

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid,
            array_name: PoolName::new(format!("canary-epoch-{seed:x}")).expect("valid pool name"),
            granule_size: GRANULE,
            region_size: REGION,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members,
            lineage: vec![],
        };
        meta.validate().unwrap();

        let expected0 = IntentParams::new(
            array_guid.as_guid().0,
            p0_guid.as_guid().0,
            REGION,
            region_count,
        )
        .with_epoch(0);
        {
            let pi = p0_intent.clone();
            drive(ex, async move {
                IntentLog::create(pi, expected0).await.unwrap();
            });
        }
        {
            let mut replicas: Vec<(SimDev, ReplicaId)> = data_metas
                .iter()
                .zip(data_meta_guids.iter())
                .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu)))
                .collect();
            replicas.push((p0_meta.clone(), ReplicaId::Disk(p0_meta_guid)));
            replicas.push((host.clone(), ReplicaId::Host(0)));
            let mirror = drive(
                ex,
                async move { ConfigMirror::format(replicas, meta).await },
            )
            .unwrap();
            drop(mirror);
        }

        let mut oracle = vec![vec![0u8; disk_len as usize]; n_data];

        // Land initial healthy writes + clean shutdown so p0 has clean epoch-0 parity.
        let layout = ArrayLayout::new(GRANULE, REGION, n_data as u32, 1).unwrap();
        let pi = p0_intent.clone();
        let log0 = drive(ex, async move { IntentLog::open(pi).await }).unwrap();
        let core = open_sim_core(
            layout,
            data_devs.clone(),
            vec![p0_payload.clone()],
            vec![log0],
        )
        .unwrap();
        for (v, slot) in oracle.iter_mut().enumerate() {
            let buf = make_buf(8192, rng);
            slot[0..8192].copy_from_slice(buf.as_slice());
            let c = core.clone();
            drive(ex, async move { c.write(v, 0, &buf).await }).unwrap();
        }
        {
            let c = core.clone();
            drive(ex, async move { c.settle().await }).unwrap();
        }

        Self {
            array_guid,
            p0_guid,
            data_lens,
            parity_len,
            region_count,
            data_devs,
            data_metas,
            data_meta_guids,
            p0_payload,
            p0_meta,
            p0_meta_guid,
            p0_intent,
            host,
            oracle,
        }
    }

    fn all_meta_replicas(&self, host: &SimDev) -> Vec<(SimDev, ReplicaId)> {
        let mut out: Vec<(SimDev, ReplicaId)> = self
            .data_metas
            .iter()
            .zip(self.data_meta_guids.iter())
            .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu)))
            .collect();
        out.push((self.p0_meta.clone(), ReplicaId::Disk(self.p0_meta_guid)));
        out.push((host.clone(), ReplicaId::Host(0)));
        out
    }

    fn layout(&self) -> ArrayLayout {
        ArrayLayout::new(GRANULE, REGION, self.data_lens.len() as u32, 1).unwrap()
    }
}

/// Exercise the full `P=1` degraded R/W fence -> absent writes -> stale `p0`
/// replug path using production `fence_absent_parity_for_rw_degraded` +
/// `IntentParams::matches_expected`. Returns `Err(msg)` when the canary bug
/// causes stale `p0` to slip through and corrupt degraded reconstruction.
fn run_rw_degraded_seed(seed: u64) -> Result<(), String> {
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng: ChaCha8Rng = substream(seed, "rw-canary");
    let mut rig = CanaryRig::build(&mut ex, seed, &mut rng);

    // 1. Detach p0; boot degraded R/W from host replica and call production fence.
    let mirror = {
        let h = rig.host.clone();
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::read_agree(vec![(h, ReplicaId::Host(0))], Some(&ag)).await
        })
        .unwrap()
    };
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    let p0g = rig.p0_guid;
    drive(&mut ex, async move {
        m_ref
            .update(|m| {
                m.fence_absent_parity_for_rw_degraded(&[p0g]).unwrap();
            })
            .await
    })
    .unwrap();
    drop(m_rc);

    // 2. Land fresh distinct guest writes on d0 while p0 is detached (no stand-in).
    {
        let d_inits = data_inits(rig.data_devs.clone());
        let p_inits = vec![ParityMemberInit::Failed {
            kind: ParityKind::P,
            len_bytes: rig.parity_len,
            io_align: 4096,
        }];
        let io_align = max_io_align(&d_inits, &p_inits);
        let deg_core = ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap();
        let prev = rig.oracle[0][0..8192].to_vec();
        let fresh = make_distinct_buf(&prev, &mut rng);
        rig.oracle[0][0..8192].copy_from_slice(fresh.as_slice());
        let c = deg_core.clone();
        drive(&mut ex, async move {
            c.write(0, 0, &fresh).await.unwrap();
            c.settle().await.unwrap();
        });
    }

    // 3. Replug stale p0 -> assemble config and check Layer-2 `matches_expected`.
    let (replug_mirror, _) = {
        let reps = rig.all_meta_replicas(&rig.host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .unwrap()
    };
    let cfg_epoch = replug_mirror
        .current()
        .member(rig.p0_guid)
        .unwrap()
        .parity_epoch();
    let expected = IntentParams::new(
        rig.array_guid.as_guid().0,
        rig.p0_guid.as_guid().0,
        REGION,
        rig.region_count,
    )
    .with_epoch(cfg_epoch);

    let pi = rig.p0_intent.clone();
    let stale_log = drive(&mut ex, async move { IntentLog::open(pi).await }).unwrap();
    assert!(stale_log.was_clean_shutdown());
    assert!(stale_log.dirty_regions().is_empty());

    // Follow production open-or-recreate decision: if `matches_expected` accepts
    // stale_log, reuse it directly (skipping parity resync!); if rejected,
    // recreate all-dirty and recover.
    let active_log = if stale_log.params().matches_expected(&expected) {
        stale_log
    } else {
        drop(stale_log);
        let pi = rig.p0_intent.clone();
        let rc = rig.region_count;
        drive(&mut ex, async move {
            let l = IntentLog::create(pi, expected).await.unwrap();
            l.mark_dirty(0..rc).await.unwrap();
            l
        })
    };

    let core = open_sim_core(
        rig.layout(),
        rig.data_devs.clone(),
        vec![rig.p0_payload.clone()],
        vec![active_log],
    )
    .unwrap();
    let rec = {
        let c = core.clone();
        drive(&mut ex, async move { c.recover().await }).unwrap()
    };

    // 4. Fail d0 and reconstruct from p0 -> compare against oracle!
    core.fail_disk(DiskRef::Data(0));
    rig.data_devs[0].kill();
    let c = core.clone();
    let oracle_d0 = rig.oracle[0].clone();
    if let Err(msg) = drive(&mut ex, async move {
        verify_vdev_against_oracle(&c, 0, &oracle_d0).await
    }) {
        return Err(format!(
            "cfg_epoch={cfg_epoch}, rec.was_clean={}, rec.granules_rewritten={}: {msg}",
            rec.was_clean, rec.granules_rewritten
        ));
    }
    Ok(())
}

/// Exercise Layer 2 (`IntentParams::matches_expected`) specifically when
/// `parity_epoch` WAS bumped (`0 -> 1` via `bump_all_parity_epochs` on foreign
/// import), proving that skipping the epoch check inside `matches_expected`
/// alone also slips stale `p0` through and corrupts degraded reconstruction.
fn run_foreign_import_matches_expected_seed(seed: u64) -> Result<(), String> {
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng: ChaCha8Rng = substream(seed, "import-canary");
    let mut rig = CanaryRig::build(&mut ex, seed, &mut rng);

    // Out-of-band / wiped-OS write lands on d0 while p0 is detached.
    let prev = rig.oracle[0][0..8192].to_vec();
    let fresh = make_distinct_buf(&prev, &mut rng);
    rig.oracle[0][0..8192].copy_from_slice(fresh.as_slice());
    {
        let d0 = rig.data_devs[0].clone();
        drive(&mut ex, async move {
            d0.write_at(0, &fresh).await.unwrap();
            d0.flush().await.unwrap();
        });
    }

    // Foreign import into a new host replica bumps parity_epoch 0 -> 1.
    let new_host = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "new-host"));
    let (mirror, _) = {
        let reps = rig.all_meta_replicas(&new_host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .unwrap()
    };
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    drive(&mut ex, async move {
        m_ref
            .update(|m| {
                assert_eq!(m.bump_all_parity_epochs().unwrap(), 1);
            })
            .await
    })
    .unwrap();
    let cfg_epoch = m_rc.current().member(rig.p0_guid).unwrap().parity_epoch();
    assert_eq!(cfg_epoch, 1, "bump_all_parity_epochs incremented to 1");
    drop(m_rc);

    let expected = IntentParams::new(
        rig.array_guid.as_guid().0,
        rig.p0_guid.as_guid().0,
        REGION,
        rig.region_count,
    )
    .with_epoch(cfg_epoch);
    let pi = rig.p0_intent.clone();
    let stale_log = drive(&mut ex, async move { IntentLog::open(pi).await }).unwrap();
    assert_eq!(stale_log.params().parity_epoch(), 0);

    let active_log = if stale_log.params().matches_expected(&expected) {
        stale_log
    } else {
        drop(stale_log);
        let pi = rig.p0_intent.clone();
        let rc = rig.region_count;
        drive(&mut ex, async move {
            let l = IntentLog::create(pi, expected).await.unwrap();
            l.mark_dirty(0..rc).await.unwrap();
            l
        })
    };

    let core = open_sim_core(
        rig.layout(),
        rig.data_devs.clone(),
        vec![rig.p0_payload.clone()],
        vec![active_log],
    )
    .unwrap();
    let rec = {
        let c = core.clone();
        drive(&mut ex, async move { c.recover().await }).unwrap()
    };

    core.fail_disk(DiskRef::Data(0));
    rig.data_devs[0].kill();
    let c = core.clone();
    let oracle_d0 = rig.oracle[0].clone();
    if let Err(msg) = drive(&mut ex, async move {
        verify_vdev_against_oracle(&c, 0, &oracle_d0).await
    }) {
        return Err(format!(
            "cfg_epoch={cfg_epoch}, rec.was_clean={}, rec.granules_rewritten={}: {msg}",
            rec.was_clean, rec.granules_rewritten
        ));
    }
    Ok(())
}

#[test]
fn canary_stale_parity_epoch_rw_degraded_is_caught() {
    for k in 0..64u64 {
        let seed = 0xCA5E_0000 + k;
        if let Err(msg) = run_rw_degraded_seed(seed) {
            eprintln!(
                "stale-parity-epoch (rw-degraded) canary caught as expected: seed={seed:#x} {msg}"
            );
            return;
        }
    }
    panic!("harness failed to catch canary-stale-parity-epoch (rw-degraded) in 64 seeds");
}

#[test]
fn canary_stale_parity_epoch_matches_expected_is_caught() {
    for k in 0..64u64 {
        let seed = 0xCA5E_1000 + k;
        if let Err(msg) = run_foreign_import_matches_expected_seed(seed) {
            eprintln!(
                "stale-parity-epoch (matches_expected) canary caught as expected: seed={seed:#x} {msg}"
            );
            return;
        }
    }
    panic!("harness failed to catch canary-stale-parity-epoch (matches_expected) in 64 seeds");
}
