//! Stale-Parity Epoch Simulator Suite (`stale_parity_epoch`).
//!
//! Exercises both defense-in-depth layers against stale parity re-arrival
//! deterministically with `SimDev`, `SimExecutor`,
//! `ConfigMirror<SimDev>`, `IntentLog`, and `ArrayCore`:
//!
//! 1. `p1_rw_degraded_boot_fences_stale_parity_and_rebuilds`:
//!    Healthy `P=1` `Gpt` array -> clean shutdown (`parity_epoch == 0`,
//!    clean `IntentLog`) -> detach `p0` -> degraded R/W boot commits `S+1` via
//!    `fence_absent_parity_for_rw_degraded` (`p0.state == Failed`,
//!    `p0.parity_epoch == 1`) -> land fresh guest writes -> replug stale `p0`
//!    (whose untouched `IntentLog` still claims `clean_shutdown = true, dirty = 0,
//!    parity_epoch = 0`) -> verify `ConfigMirror::assemble` adopts `S+1`
//!    keeping `p0` `Failed` AND `IntentParams::matches_expected` rejects stale
//!    `p0`'s epoch-0 intent log -> rebuild `p0` with fresh ALL-DIRTY `IntentLog`
//!    at `parity_epoch == 1` -> verify oracle parity consistency + post-rebuild
//!    degraded read with `d0` failed!
//! 2. `p1_read_only_degraded_boot_preserves_epoch_zero_and_needs_zero_resync`:
//!    Healthy `P=1` clean shutdown -> detach `p0` -> degraded `--read-only` boot
//!    (zero config commit, zero epoch bump, zero guest writes) -> replug `p0` ->
//!    verify `p0` remains `Ok` at `parity_epoch == 0`, `IntentParams::matches_expected`
//!    accepts `p0`'s clean epoch-0 intent log, and `recover()` requires ZERO
//!    parity resync while data & parity match oracle.
//! 3. `foreign_import_epoch_bump_invalidates_prior_clean_intent_headers`:
//!    Verify `ArrayMeta::bump_all_parity_epochs` bumps every parity member's
//!    `parity_epoch` (`0 -> 1 -> 2`), guards overflow atomically, invalidates
//!    prior clean epoch-0 `IntentLog`s under `matches_expected`, and forces full
//!    resync to repair parity after an out-of-band / wiped-host degraded write.
//! 4. `stale_parity_epoch_seed_matrix_p1_and_p2`:
//!    Deterministic `ChaCha8Rng` seed matrix varying `n_data`, stripe/region
//!    counts, and absent write patterns across both `P=1` and `P=2` (including
//!    single-absent and all-absent parity degraded boots + read-only legs).

use std::rc::Rc;

use ferraid_core::array::{ArrayCore, DiskHealth, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{IntentLog, IntentParams, device_len_required};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberRole, MemberRoleSpec, MemberState, MetaError, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataShard, DataSlot, ParityCode, ParityKind, ParityShardMut};
use ferraid_sim::testkit::{data_inits, drive, max_io_align, open_sim_core};
use ferraid_sim::{SimDev, SimExecutor, sim_test_seed, substream};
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
    for (k, byte) in b[10..].iter_mut().enumerate() {
        *byte = tag.wrapping_mul(29).wrapping_add(idx).wrapping_add(k as u8);
    }
    Guid(b)
}

fn make_buf(len: usize, rng: &mut ChaCha8Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    for byte in b.as_mut_slice() {
        *byte = rng.random();
    }
    b
}

/// Write a random non-zero-diff payload to `(vdev, off, len)` so we guarantee
/// the post-write data bytes strictly differ from the pre-write bytes.
fn make_distinct_buf(prev: &[u8], rng: &mut ChaCha8Rng) -> AlignedBuf {
    let mut b = make_buf(prev.len(), rng);
    if b.as_slice() == prev {
        b.as_mut_slice()[0] ^= 0xFF;
    }
    b
}

/// Pure durable parity audit over `[0, parity_cover)` against the durable bytes
/// of `data` and `parity`.
fn check_parity_exact(
    data: &[SimDev],
    parity: &[SimDev],
    data_lens: &[u64],
    granule: u64,
    parity_cover: u64,
    live_parity: Option<&[usize]>,
) -> Result<(), String> {
    let dsnaps: Vec<Vec<u8>> = data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = parity.iter().map(|p| p.durable_snapshot()).collect();
    let n_parity = parity.len();
    let all: Vec<usize> = (0..n_parity).collect();
    let indices: &[usize] = live_parity.unwrap_or(&all);
    let code = ParityCode::new(data_lens.len(), n_parity).unwrap();

    for gpos in 0..parity_cover.div_ceil(granule) {
        let gs = (gpos * granule) as usize;
        let span = (parity_cover - gpos * granule).min(granule) as usize;
        let shards: Vec<Vec<u8>> = dsnaps
            .iter()
            .map(|s| {
                let mut v = vec![0u8; span];
                if gs < s.len() {
                    let n = (s.len() - gs).min(span);
                    v[..n].copy_from_slice(&s[gs..gs + n]);
                }
                v
            })
            .collect();
        let data_shards: Vec<DataShard<'_>> = shards
            .iter()
            .enumerate()
            .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), v.as_slice()))
            .collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; span]).collect();
        let mut par_shards: Vec<ParityShardMut<'_>> = pout
            .iter_mut()
            .enumerate()
            .map(|(j, v)| {
                ParityShardMut::new(ParityKind::try_from(j as u8).unwrap(), v.as_mut_slice())
            })
            .collect();
        code.encode(&data_shards, &mut par_shards).unwrap();
        for &j in indices {
            if pout[j].as_slice() != &psnaps[j][gs..gs + span] {
                return Err(format!(
                    "parity {j} inconsistent at granule {gpos} (span {span})"
                ));
            }
        }
    }
    Ok(())
}

/// Read every byte of every data vdev through `core` and assert exact oracle match.
async fn verify_all_against_oracle(
    core: &SimCore,
    data_lens: &[u64],
    oracle: &[Vec<u8>],
    granule: u64,
) -> Result<(), String> {
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = granule.min(vlen - off) as usize;
            let mut buf = AlignedBuf::new(chunk);
            core.read(v, off, &mut buf)
                .await
                .map_err(|e| format!("read vdev {v} off {off} len {chunk}: {e}"))?;
            if buf.as_slice() != &oracle[v][off as usize..off as usize + chunk] {
                return Err(format!("oracle mismatch on vdev {v} off {off} len {chunk}"));
            }
            off += chunk as u64;
        }
    }
    Ok(())
}

/// Self-contained symmetric array rig with 8 KiB Partition 2 config devs
/// on EVERY member (data + parity), payload `SimDev`s, host 8 KiB `SimDev`, and
/// a byte-for-byte data oracle.
fn make_payload_uuid(tag: u8, idx: u8, salt: u64) -> ferraid_core::meta::PayloadPartUuid {
    ferraid_core::meta::PayloadPartUuid::try_new(make_guid(tag, idx, salt))
        .expect("non-zero payload part uuid")
}

fn make_meta_uuid(tag: u8, idx: u8, salt: u64) -> ferraid_core::meta::MetaPartUuid {
    ferraid_core::meta::MetaPartUuid::try_new(make_guid(tag, idx, salt))
        .expect("non-zero meta part uuid")
}

fn make_intent_uuid(tag: u8, idx: u8, salt: u64) -> ferraid_core::meta::IntentPartUuid {
    ferraid_core::meta::IntentPartUuid::try_new(make_guid(tag, idx, salt))
        .expect("non-zero intent part uuid")
}

fn make_pool_guid(tag: u8, idx: u8, salt: u64) -> PoolGuid {
    PoolGuid::try_new(make_guid(tag, idx, salt)).expect("non-zero pool guid")
}

struct GptRig {
    array_guid: PoolGuid,
    data_lens: Vec<u64>,
    parity_len: u64,
    granule_size: u64,
    region_size: u64,
    region_count: u64,
    data_devs: Vec<SimDev>,
    data_metas: Vec<SimDev>,
    data_meta_guids: Vec<ferraid_core::meta::MetaPartUuid>,
    parity_payloads: Vec<SimDev>,
    parity_metas: Vec<SimDev>,
    parity_meta_guids: Vec<ferraid_core::meta::MetaPartUuid>,
    parity_intents: Vec<SimDev>,
    parity_guids: Vec<ferraid_core::meta::PayloadPartUuid>,
    host: SimDev,
    oracle: Vec<Vec<u8>>,
}

impl GptRig {
    fn build(
        ex: &mut SimExecutor,
        seed: u64,
        data_lens: &[u64],
        n_parity: usize,
        granule_size: u64,
        region_size: u64,
    ) -> Self {
        let layout = ArrayLayout::new(
            granule_size,
            region_size,
            data_lens.len() as u32,
            n_parity as u32,
        )
        .expect("valid layout");
        let parity_len = layout.required_parity_len_aligned(data_lens.iter().copied(), 4096);
        let region_count = parity_len.div_ceil(region_size).max(1);
        let array_guid = make_pool_guid(0xAA, 0, seed);

        let data_devs: Vec<SimDev> = data_lens
            .iter()
            .enumerate()
            .map(|(i, &len)| SimDev::with_atomic_unit(len, 4096, substream(seed, &format!("d{i}"))))
            .collect();
        let data_metas: Vec<SimDev> = (0..data_lens.len())
            .map(|i| SimDev::new(CONFIG_DEV_BYTES, substream(seed, &format!("dmeta{i}"))))
            .collect();
        let parity_payloads: Vec<SimDev> = (0..n_parity)
            .map(|j| SimDev::with_atomic_unit(parity_len, 4096, substream(seed, &format!("p{j}"))))
            .collect();
        let parity_metas: Vec<SimDev> = (0..n_parity)
            .map(|j| SimDev::new(CONFIG_DEV_BYTES, substream(seed, &format!("pmeta{j}"))))
            .collect();
        let parity_intents: Vec<SimDev> = (0..n_parity)
            .map(|j| {
                SimDev::new(
                    device_len_required(region_count),
                    substream(seed, &format!("pintent{j}")),
                )
            })
            .collect();
        let host = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "host"));

        let mut members = Vec::with_capacity(data_lens.len() + n_parity);
        let mut data_guids = Vec::with_capacity(data_lens.len());
        let mut data_meta_guids = Vec::with_capacity(data_lens.len());
        for (i, &len) in data_lens.iter().enumerate() {
            let dguid = make_payload_uuid(0xD0, i as u8, seed);
            let dmeta = make_meta_uuid(0xF0, i as u8, seed);
            data_guids.push(dguid);
            data_meta_guids.push(dmeta);
            members.push(MemberMeta::new_data(
                dguid,
                DataSlot::new(i as u8).expect("valid data slot"),
                MemberState::Ok,
                len,
                Some(dmeta),
            ));
        }
        let mut parity_guids = Vec::with_capacity(n_parity);
        let mut parity_meta_guids = Vec::with_capacity(n_parity);
        for j in 0..n_parity {
            let pguid = make_payload_uuid(0xE0, j as u8, seed);
            let pmeta = make_meta_uuid(0xF8, j as u8, seed);
            parity_guids.push(pguid);
            parity_meta_guids.push(pmeta);
            members.push(MemberMeta::new_parity(
                pguid,
                ParityKind::try_from(j as u8).expect("valid parity kind"),
                MemberState::Ok,
                parity_len,
                0,
                Some(pmeta),
                Some(make_intent_uuid(0xE8, j as u8, seed)),
            ));
        }

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid,
            array_name: PoolName::new(format!("epoch-pool-{seed:x}")).expect("valid pool name"),
            granule_size,
            region_size,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members,
            lineage: vec![],
        };
        meta.validate()
            .expect("valid ConfigPlacement::All ArrayMeta");

        // Stamp epoch-0 IntentLogs on each parity member's intent store.
        for (j, pint) in parity_intents.iter().take(n_parity).enumerate() {
            let pintent = pint.clone();
            let expected0 = IntentParams::new(
                array_guid.as_guid().0,
                parity_guids[j].as_guid().0,
                region_size,
                region_count,
            )
            .with_epoch(0);
            drive(ex, async move {
                IntentLog::create(pintent, expected0).await.unwrap();
            });
        }

        // Format initial config (seqno == 1) across ALL member 8 KiB Partition 2s + host replica.
        let mut replicas: Vec<(SimDev, ReplicaId)> = data_metas
            .iter()
            .zip(data_meta_guids.iter())
            .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu)))
            .collect();
        replicas.extend(
            parity_metas
                .iter()
                .zip(parity_meta_guids.iter())
                .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu))),
        );
        replicas.push((host.clone(), ReplicaId::Host(0)));
        let mirror = drive(
            ex,
            async move { ConfigMirror::format(replicas, meta).await },
        )
        .expect("format ConfigMirror");
        assert_eq!(mirror.seqno(), 1);
        drop(mirror);

        let oracle = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

        Self {
            array_guid,
            data_lens: data_lens.to_vec(),
            parity_len,
            granule_size,
            region_size,
            region_count,
            data_devs,
            data_metas,
            data_meta_guids,
            parity_payloads,
            parity_metas,
            parity_meta_guids,
            parity_intents,
            parity_guids,
            host,
            oracle,
        }
    }

    fn layout(&self) -> ArrayLayout {
        ArrayLayout::new(
            self.granule_size,
            self.region_size,
            self.data_lens.len() as u32,
            self.parity_payloads.len() as u32,
        )
        .unwrap()
    }

    fn expected_intent(&self, epoch: u64) -> IntentParams {
        self.expected_intent_for(0, epoch)
    }

    fn expected_intent_for(&self, p_idx: usize, epoch: u64) -> IntentParams {
        IntentParams::new(
            self.array_guid.as_guid().0,
            self.parity_guids[p_idx].as_guid().0,
            self.region_size,
            self.region_count,
        )
        .with_epoch(epoch)
    }

    fn meta_replicas(&self, parity_indices: &[usize], host: &SimDev) -> Vec<(SimDev, ReplicaId)> {
        let mut out: Vec<(SimDev, ReplicaId)> = self
            .data_metas
            .iter()
            .zip(self.data_meta_guids.iter())
            .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu)))
            .collect();
        out.extend(parity_indices.iter().map(|&j| {
            (
                self.parity_metas[j].clone(),
                ReplicaId::Disk(self.parity_meta_guids[j]),
            )
        }));
        out.push((host.clone(), ReplicaId::Host(0)));
        out
    }

    fn open_intent(&self, ex: &mut SimExecutor, p_idx: usize) -> IntentLog<SimDev> {
        let dev = self.parity_intents[p_idx].clone();
        drive(ex, async move { IntentLog::open(dev).await }).expect("open intent log")
    }

    fn create_all_dirty_intent(
        &self,
        ex: &mut SimExecutor,
        p_idx: usize,
        epoch: u64,
    ) -> IntentLog<SimDev> {
        let dev = self.parity_intents[p_idx].clone();
        let params = self.expected_intent_for(p_idx, epoch);
        let rc = self.region_count;
        drive(ex, async move {
            let log = IntentLog::create(dev, params).await.unwrap();
            log.mark_dirty(0..rc).await.unwrap();
            log
        })
    }

    /// Open a healthy `ArrayCore` with all parity intent logs opened from Partition 2.
    fn open_healthy_core(&self, ex: &mut SimExecutor) -> Rc<SimCore> {
        let logs: Vec<IntentLog<SimDev>> = (0..self.parity_metas.len())
            .map(|j| self.open_intent(ex, j))
            .collect();
        open_sim_core(
            self.layout(),
            self.data_devs.clone(),
            self.parity_payloads.clone(),
            logs,
        )
        .unwrap()
    }

    /// Perform a guest write on `core` and mirror it into `self.oracle`.
    fn write_and_record(
        &mut self,
        ex: &mut SimExecutor,
        core: &Rc<SimCore>,
        vdev: usize,
        off: u64,
        buf: AlignedBuf,
    ) {
        let len = buf.len();
        self.oracle[vdev][off as usize..off as usize + len].copy_from_slice(buf.as_slice());
        let c = core.clone();
        drive(ex, async move { c.write(vdev, off, &buf).await }).unwrap();
    }

    fn check_parity(&self, live_parity: Option<&[usize]>) -> Result<(), String> {
        check_parity_exact(
            &self.data_devs,
            &self.parity_payloads,
            &self.data_lens,
            self.granule_size,
            self.parity_len,
            live_parity,
        )
    }

    fn verify_all(&self, ex: &mut SimExecutor, core: &Rc<SimCore>) {
        let c = core.clone();
        let dl = self.data_lens.clone();
        let oracle = self.oracle.clone();
        let g = self.granule_size;
        drive(ex, async move {
            verify_all_against_oracle(&c, &dl, &oracle, g).await
        })
        .expect("all data vdevs must match oracle");
    }
}

// ============================================================================
// 1. P=1 R/W degraded boot fences stale parity, rejects epoch-0 log, rebuilds
// ============================================================================

#[test]
fn p1_rw_degraded_boot_fences_stale_parity_and_rebuilds() {
    let _seed = sim_test_seed("p1_rw_degraded_boot_fences_stale_parity_and_rebuilds");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng: ChaCha8Rng = substream(seed, "workload");
    let data_lens = [64 * 1024u64, 48 * 1024u64];

    let mut rig = GptRig::build(&mut ex, seed, &data_lens, 1, GRANULE, REGION);
    let p0_guid = rig.parity_guids[0];

    // Step 1: Healthy P=1 boot, land initial writes, clean shutdown.
    {
        let core = rig.open_healthy_core(&mut ex);
        for &(v, off, len) in &[
            (0usize, 0u64, 8192usize),
            (0, 32 * 1024, 16 * 1024),
            (1, 0, 8192),
            (1, 40 * 1024, 8192),
        ] {
            let b = make_buf(len, &mut rng);
            rig.write_and_record(&mut ex, &core, v, off, b);
        }
        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        rig.verify_all(&mut ex, &core);
        rig.check_parity(None).expect("initial parity consistent");
    }

    // Verify clean shutdown state on p0's IntentLog at parity_epoch == 0.
    {
        let log = rig.open_intent(&mut ex, 0);
        assert!(log.was_clean_shutdown());
        assert!(log.dirty_regions().is_empty());
        assert_eq!(log.params().parity_epoch(), 0);
        assert!(log.params().matches_expected(&rig.expected_intent(0)));
    }

    // Snapshot p0's meta & payload so we can prove p0 is completely untouched while detached.
    let p0_meta_detached_snap = rig.parity_metas[0].durable_snapshot();
    let p0_payload_detached_snap = rig.parity_payloads[0].durable_snapshot();

    // Step 2: Detach p0 (host replica is the sole surviving config replica).
    // Boot degraded R/W: fence absent p0 BEFORE serving any guest writes.
    let host_only_mirror = {
        let h = rig.host.clone();
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::read_agree(vec![(h, ReplicaId::Host(0))], Some(&ag)).await
        })
        .expect("host-only read_agree for P=1 degraded boot")
    };
    assert_eq!(host_only_mirror.seqno(), 1);

    let (m_rc, seq2) = drive(&mut ex, async move {
        let mut m = host_only_mirror;
        let s = m
            .update(|m| {
                let fenced = m
                    .fence_absent_parity_for_rw_degraded(&[p0_guid])
                    .expect("fence p0");
                assert_eq!(fenced, vec![p0_guid]);
            })
            .await;
        (m, s)
    });
    let seq2 = seq2.expect("commit S+1 pre-write fence to host replica");
    assert_eq!(seq2, 2);

    let fenced_meta = m_rc.current();
    let fenced_p0 = fenced_meta.member(p0_guid).expect("p0 in config");
    assert_eq!(fenced_p0.state, MemberState::Failed);
    assert_eq!(
        fenced_p0.parity_epoch(),
        1,
        "degraded R/W fence MUST bump parity_epoch 0 -> 1"
    );
    drop(m_rc);

    // Step 3: Land fresh guest writes while p0 is absent (no stand-in dev handle).
    {
        let d_inits = data_inits(rig.data_devs.clone());
        let p_inits = vec![ParityMemberInit::Failed {
            kind: ParityKind::P,
            len_bytes: rig.parity_len,
            io_align: 4096,
        }];
        let io_align = max_io_align(&d_inits, &p_inits);
        let deg_core = ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap();
        assert_eq!(
            deg_core
                .health()
                .into_iter()
                .find(|(d, _)| *d == DiskRef::Parity(0))
                .map(|(_, h)| h),
            Some(DiskHealth::Failed)
        );

        // Overwrite multiple stripes across both data disks with strictly distinct data.
        for &(v, off, len) in &[
            (0usize, 0u64, 8192usize),
            (0, 16 * 1024, 16 * 1024),
            (0, 56 * 1024, 8192),
            (1, 0, 16 * 1024),
        ] {
            let prev = rig.oracle[v][off as usize..off as usize + len].to_vec();
            let b = make_distinct_buf(&prev, &mut rng);
            rig.write_and_record(&mut ex, &deg_core, v, off, b);
        }
        let c = deg_core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        rig.verify_all(&mut ex, &deg_core);
    }

    // Stale p0 was completely untouched while detached; its payload is now stale,
    // yet its IntentLog STILL claims clean_shutdown == true, dirty == 0, epoch == 0!
    assert_eq!(
        rig.parity_metas[0].durable_snapshot(),
        p0_meta_detached_snap
    );
    assert_eq!(
        rig.parity_payloads[0].durable_snapshot(),
        p0_payload_detached_snap
    );
    assert!(
        rig.check_parity(None).is_err(),
        "stale p0 payload must now disagree with updated data disks"
    );

    // Step 4: Replug stale p0 -> Layer 1 (ConfigMirror adopts S+1, p0 stays Failed)
    // AND Layer 2 (IntentParams::matches_expected rejects stale epoch-0 log).
    let (replug_mirror, rep) = {
        let reps = rig.meta_replicas(&[0], &rig.host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .expect("assemble adopts S+1 on stale p0 return")
    };
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(replug_mirror.seqno(), 2);
    let replug_meta = replug_mirror.current();
    let replug_p0 = replug_meta.member(p0_guid).expect("p0 in config");
    assert_eq!(
        replug_p0.state,
        MemberState::Failed,
        "stale p0 must stay Failed after replug"
    );
    assert_eq!(replug_p0.parity_epoch(), 1);

    let expected_epoch_1 = rig.expected_intent(replug_p0.parity_epoch());
    let stale_log = rig.open_intent(&mut ex, 0);
    assert!(
        stale_log.was_clean_shutdown(),
        "stale p0 intent header still falsely claims clean_shutdown"
    );
    assert!(
        stale_log.dirty_regions().is_empty(),
        "stale p0 intent bitmap still falsely claims 0 dirty regions"
    );
    assert_eq!(stale_log.params().parity_epoch(), 0);
    assert!(
        !stale_log.params().matches_expected(&expected_epoch_1),
        "Layer 2 MUST reject stale p0's epoch-0 intent log against expected epoch 1"
    );
    drop(stale_log);

    // Step 5: Reattach & rebuild p0 with a fresh ALL-DIRTY IntentLog at parity_epoch == 1.
    let fresh_log_epoch_1 = rig.create_all_dirty_intent(&mut ex, 0, replug_p0.parity_epoch());
    assert_eq!(fresh_log_epoch_1.params().parity_epoch(), 1);
    assert_eq!(
        fresh_log_epoch_1.dirty_regions().len(),
        rig.region_count as usize
    );
    assert!(
        fresh_log_epoch_1
            .params()
            .matches_expected(&expected_epoch_1)
    );

    let rebuild_core = {
        let d_inits = data_inits(rig.data_devs.clone());
        let p_inits = vec![ParityMemberInit::Failed {
            kind: ParityKind::P,
            len_bytes: rig.parity_len,
            io_align: 4096,
        }];
        let io_align = max_io_align(&d_inits, &p_inits);
        ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap()
    };
    rebuild_core
        .replace_disk(
            DiskRef::Parity(0),
            rig.parity_payloads[0].clone(),
            Some(fresh_log_epoch_1),
        )
        .expect("reattach p0 with all-dirty epoch-1 log");

    loop {
        let c = rebuild_core.clone();
        let r = drive(&mut ex, async move { c.rebuild_step(2).await }).unwrap();
        if r.progress.done {
            break;
        }
    }
    {
        let c = rebuild_core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }

    // Commit p0 back to Ok at parity_epoch == 1.
    let (m_rc, seq3) = drive(&mut ex, async move {
        let mut m = replug_mirror;
        let s = m
            .update(|m| {
                let p0 = m
                    .members
                    .iter_mut()
                    .find(|x| x.part_uuid == p0_guid)
                    .unwrap();
                p0.state = MemberState::Ok;
            })
            .await;
        (m, s)
    });
    let seq3 = seq3.unwrap();
    assert_eq!(seq3, 3);
    assert_eq!(m_rc.current().member(p0_guid).unwrap().parity_epoch(), 1);
    drop(m_rc);

    // Verify full parity consistency against oracle across every stripe.
    rig.check_parity(None)
        .expect("rebuilt p0 must match oracle across every stripe");

    // Verify reopened IntentLog is clean at parity_epoch == 1.
    {
        let log1 = rig.open_intent(&mut ex, 0);
        assert!(log1.was_clean_shutdown());
        assert!(log1.dirty_regions().is_empty());
        assert_eq!(log1.params().parity_epoch(), 1);
        assert!(log1.params().matches_expected(&expected_epoch_1));
    }

    // Step 6: Fail d0 and verify degraded read reconstructs exact oracle bytes from rebuilt p0!
    rebuild_core.fail_disk(DiskRef::Data(0));
    rig.data_devs[0].kill();
    rig.verify_all(&mut ex, &rebuild_core);
}

// ============================================================================
// 2. P=1 --read-only degraded boot preserves epoch 0 and needs ZERO resync
// ============================================================================

#[test]
fn p1_read_only_degraded_boot_preserves_epoch_zero_and_needs_zero_resync() {
    let _seed =
        sim_test_seed("p1_read_only_degraded_boot_preserves_epoch_zero_and_needs_zero_resync");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng: ChaCha8Rng = substream(seed, "ro-workload");
    let data_lens = [64 * 1024u64, 64 * 1024u64];

    let mut rig = GptRig::build(&mut ex, seed, &data_lens, 1, GRANULE, REGION);
    let p0_guid = rig.parity_guids[0];

    // Healthy boot, write data, settle cleanly.
    {
        let core = rig.open_healthy_core(&mut ex);
        for &(v, off, len) in &[
            (0usize, 0u64, 16 * 1024usize),
            (0, 48 * 1024, 16 * 1024),
            (1, 16 * 1024, 16 * 1024),
        ] {
            let b = make_buf(len, &mut rng);
            rig.write_and_record(&mut ex, &core, v, off, b);
        }
        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        rig.check_parity(None).unwrap();
    }

    let host_snap_before = rig.host.durable_snapshot();
    let host_vol_before = rig.host.volatile_sector_count();
    let p0_meta_before = rig.parity_metas[0].durable_snapshot();
    let p0_payload_before = rig.parity_payloads[0].durable_snapshot();

    // Detach p0 and perform degraded --read-only boot:
    // - read_agree ONLY (no fence, no epoch bump, no roll_forward, no updates)
    // - no guest writes, reads verify against oracle
    {
        let h = rig.host.clone();
        let ag = rig.array_guid;
        let ro_mirror = drive(&mut ex, async move {
            ConfigMirror::read_agree(vec![(h, ReplicaId::Host(0))], Some(&ag)).await
        })
        .expect("host-only read_agree for RO degraded boot");
        assert_eq!(ro_mirror.seqno(), 1);
        let p0_cfg = ro_mirror.current().member(p0_guid).unwrap().clone();
        assert_eq!(p0_cfg.state, MemberState::Ok);
        assert_eq!(p0_cfg.parity_epoch(), 0);

        let d_inits = data_inits(rig.data_devs.clone());
        let p_inits = vec![ParityMemberInit::Absent {
            kind: ParityKind::P,
            len_bytes: rig.parity_len,
            io_align: 4096,
        }];
        let io_align = max_io_align(&d_inits, &p_inits);
        let ro_core = ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap();
        assert_eq!(
            ro_core
                .health()
                .into_iter()
                .find(|(d, _)| *d == DiskRef::Parity(0))
                .map(|(_, h)| h),
            Some(DiskHealth::Absent)
        );
        // Reads succeed cleanly against oracle; zero writes issued.
        rig.verify_all(&mut ex, &ro_core);
    }

    // Zero config mutations occurred on host replica during RO degraded boot.
    assert_eq!(rig.host.durable_snapshot(), host_snap_before);
    assert_eq!(rig.host.volatile_sector_count(), host_vol_before);
    assert_eq!(rig.parity_metas[0].durable_snapshot(), p0_meta_before);
    assert_eq!(rig.parity_payloads[0].durable_snapshot(), p0_payload_before);

    // Replug p0 -> remains Ok at parity_epoch == 0, epoch-0 IntentLog accepted, ZERO resync!
    let (replug_mirror, rep) = {
        let reps = rig.meta_replicas(&[0], &rig.host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .expect("clean assemble on p0 replug after RO degraded boot")
    };
    assert_eq!(rep.adopted_seqno, 1);
    assert!(rep.repropagated.is_empty());
    let p0_after = replug_mirror.current().member(p0_guid).unwrap().clone();
    assert_eq!(p0_after.state, MemberState::Ok);
    assert_eq!(p0_after.parity_epoch(), 0);

    let expected_epoch_0 = rig.expected_intent(p0_after.parity_epoch());
    let reopened_log = rig.open_intent(&mut ex, 0);
    assert!(reopened_log.was_clean_shutdown());
    assert!(reopened_log.dirty_regions().is_empty());
    assert_eq!(reopened_log.params().parity_epoch(), 0);
    assert!(
        reopened_log.params().matches_expected(&expected_epoch_0),
        "epoch-0 clean IntentLog must be accepted after --read-only degraded boot"
    );

    let core = open_sim_core(
        rig.layout(),
        rig.data_devs.clone(),
        rig.parity_payloads.clone(),
        vec![reopened_log],
    )
    .unwrap();
    let rec = {
        let c = core.clone();
        drive(&mut ex, async move { c.recover().await }).unwrap()
    };
    assert!(
        rec.was_clean,
        "replug after --read-only degraded boot must recover cleanly"
    );
    assert_eq!(rec.progress.total, 0, "zero regions should require resync");
    assert_eq!(
        rec.granules_rewritten, 0,
        "zero granules should be rewritten on replug after --read-only"
    );

    rig.verify_all(&mut ex, &core);
    rig.check_parity(None).unwrap();

    // Prove parity is genuinely live and consistent by failing d0 and reading degraded.
    core.fail_disk(DiskRef::Data(0));
    rig.data_devs[0].kill();
    rig.verify_all(&mut ex, &core);
}

// ============================================================================
// 3. Foreign import bump_all_parity_epochs invalidates prior clean IntentLogs
// ============================================================================

#[test]
fn foreign_import_epoch_bump_invalidates_prior_clean_intent_headers() {
    let _seed = sim_test_seed("foreign_import_epoch_bump_invalidates_prior_clean_intent_headers");
    for (case_idx, (n_data, n_parity)) in
        [(2usize, 1usize), (3usize, 2usize)].into_iter().enumerate()
    {
        let seed = _seed.derived(case_idx as u64);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng: ChaCha8Rng = substream(seed, "foreign-workload");
        let data_lens = vec![48 * 1024u64; n_data];

        let mut rig = GptRig::build(&mut ex, seed, &data_lens, n_parity, GRANULE, REGION);

        // Initial healthy writes + clean shutdown (all parity IntentLogs clean at epoch 0).
        {
            let core = rig.open_healthy_core(&mut ex);
            for v in 0..n_data {
                let b = make_buf(16 * 1024, &mut rng);
                rig.write_and_record(&mut ex, &core, v, 0, b);
                let b2 = make_buf(8192, &mut rng);
                rig.write_and_record(&mut ex, &core, v, 32 * 1024, b2);
            }
            let c = core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
            rig.check_parity(None).unwrap();
        }
        for j in 0..n_parity {
            let log = rig.open_intent(&mut ex, j);
            assert!(log.was_clean_shutdown());
            assert!(log.dirty_regions().is_empty());
            assert_eq!(log.params().parity_epoch(), 0);
        }

        // Simulate the P=1 + wiped-OS hazard: d0 receives an out-of-band
        // write while the parity disks were detached and the old host OS was wiped.
        {
            let prev = rig.oracle[0][0..8192].to_vec();
            let fresh = make_distinct_buf(&prev, &mut rng);
            rig.oracle[0][0..8192].copy_from_slice(fresh.as_slice());
            let d0 = rig.data_devs[0].clone();
            drive(&mut ex, async move {
                d0.write_at(0, &fresh).await.unwrap();
                d0.flush().await.unwrap();
            });
        }
        assert!(
            rig.check_parity(None).is_err(),
            "out-of-band write made parity stale while IntentLogs still claim clean epoch 0"
        );

        // Fresh empty host replica on the new host -> foreign import!
        let new_host = SimDev::new(CONFIG_DEV_BYTES, substream(seed, "new-host"));
        assert!(new_host.durable_snapshot().iter().all(|&b| b == 0));

        let all_idx: Vec<usize> = (0..n_parity).collect();
        let (import_mirror, _rep) = {
            let reps = rig.meta_replicas(&all_idx, &new_host);
            let ag = rig.array_guid;
            drive(&mut ex, async move {
                ConfigMirror::assemble(reps, Some(&ag)).await
            })
            .expect("assemble foreign disks into new host replica")
        };

        // Foreign import without `--trust-existing-parity` bumps EVERY parity member's epoch (0 -> 1).
        let (m_rc, seq_import) = drive(&mut ex, async move {
            let mut m = import_mirror;
            let s = m
                .update(|m| {
                    let bumped = m.bump_all_parity_epochs().expect("bump all parity epochs");
                    assert_eq!(bumped, n_parity);
                })
                .await;
            (m, s)
        });
        let seq_import = seq_import.expect("commit bumped epochs to new host + parity disks");
        assert_eq!(seq_import, 2);

        let imported_meta = m_rc.current();
        for m in imported_meta.members_of(MemberRole::Data) {
            assert_eq!(m.parity_epoch(), 0, "data members keep parity_epoch == 0");
        }
        for &pg in &rig.parity_guids {
            assert_eq!(
                imported_meta.member(pg).unwrap().parity_epoch(),
                1,
                "every parity member must be bumped to epoch 1 on foreign import"
            );
        }

        // Verify overflow guard is atomic on u64::MAX (leaves all members unchanged).
        {
            let mut ov = imported_meta.clone();
            let last_pg = *rig.parity_guids.last().unwrap();
            if let MemberRoleSpec::Parity { parity_epoch, .. } = &mut ov
                .members
                .iter_mut()
                .find(|x| x.part_uuid == last_pg)
                .unwrap()
                .role_spec
            {
                *parity_epoch = u64::MAX;
            }
            let err = ov
                .bump_all_parity_epochs()
                .expect_err("u64::MAX must overflow");
            assert_eq!(err, MetaError::ParityEpochOverflow(last_pg));
            if n_parity > 1 {
                assert_eq!(
                    ov.member(rig.parity_guids[0]).unwrap().parity_epoch(),
                    1,
                    "overflow must not partially mutate earlier parity members"
                );
            }
        }

        // Every parity disk's prior clean epoch-0 IntentLog MUST fail matches_expected(epoch=1),
        // triggering all-dirty recreation at epoch 1 and full recovery!
        let mut recreated_logs = Vec::with_capacity(n_parity);
        for j in 0..n_parity {
            let expected_epoch_1 = rig.expected_intent_for(j, 1);
            let stale_log = rig.open_intent(&mut ex, j);
            assert!(stale_log.was_clean_shutdown());
            assert!(stale_log.dirty_regions().is_empty());
            assert_eq!(stale_log.params().parity_epoch(), 0);
            assert!(
                !stale_log.params().matches_expected(&expected_epoch_1),
                "foreign import epoch bump MUST invalidate clean epoch-0 IntentLog on p{j}"
            );
            drop(stale_log);

            let log1 = rig.create_all_dirty_intent(&mut ex, j, 1);
            assert!(log1.params().matches_expected(&expected_epoch_1));
            assert_eq!(log1.dirty_regions().len(), rig.region_count as usize);
            recreated_logs.push(log1);
        }

        let core = open_sim_core(
            rig.layout(),
            rig.data_devs.clone(),
            rig.parity_payloads.clone(),
            recreated_logs,
        )
        .unwrap();
        let rec = {
            let c = core.clone();
            drive(&mut ex, async move { c.recover().await }).unwrap()
        };
        assert!(!rec.was_clean, "epoch-bumped import must force full resync");
        assert_eq!(rec.progress.total, rig.region_count);
        assert!(rec.granules_rewritten > 0);
        {
            let c = core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }

        // Full parity consistency restored, clean epoch-1 IntentLogs verified, degraded read exact!
        rig.check_parity(None)
            .expect("foreign-import recovery must heal stale parity");
        for j in 0..n_parity {
            let log1 = rig.open_intent(&mut ex, j);
            assert!(log1.was_clean_shutdown());
            assert!(log1.dirty_regions().is_empty());
            assert_eq!(log1.params().parity_epoch(), 1);
            assert!(
                log1.params()
                    .matches_expected(&rig.expected_intent_for(j, 1))
            );
        }

        // A second bump (1 -> 2) invalidates epoch-1 logs cleanly as well.
        let mut meta2 = m_rc.current();
        assert_eq!(meta2.bump_all_parity_epochs().unwrap(), n_parity);
        for j in 0..n_parity {
            let log1 = rig.open_intent(&mut ex, j);
            assert!(
                !log1
                    .params()
                    .matches_expected(&rig.expected_intent_for(j, 2))
            );
        }
        drop(m_rc);

        core.fail_disk(DiskRef::Data(0));
        rig.data_devs[0].kill();
        rig.verify_all(&mut ex, &core);
    }
}

// ============================================================================
// 4. Deterministic ChaCha8Rng seed matrix across P=1 and P=2
// ============================================================================

fn run_matrix_seed(seed: u64, n_parity: usize) {
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng: ChaCha8Rng = substream(seed, "matrix");

    let n_data: usize = rng.random_range(1..=4);
    // Vary stripe counts (2..=6 regions, including ragged data disk lengths).
    let max_regions: u64 = rng.random_range(2..=5);
    let max_len = max_regions * REGION;
    let mut data_lens = Vec::with_capacity(n_data);
    data_lens.push(max_len);
    for _ in 1..n_data {
        let granules = rng.random_range(1..=(max_len / GRANULE));
        data_lens.push(granules * GRANULE);
    }

    let mut rig = GptRig::build(&mut ex, seed, &data_lens, n_parity, GRANULE, REGION);

    // Phase 1: Initial healthy writes + clean shutdown.
    {
        let core = rig.open_healthy_core(&mut ex);
        let init_ops: usize = rng.random_range(2..=8);
        for _ in 0..init_ops {
            let v = rng.random_range(0..n_data);
            let max_g = (data_lens[v] / GRANULE) as usize;
            let g_start = rng.random_range(0..max_g);
            let g_cnt = rng.random_range(1..=(max_g - g_start).min(3));
            let off = (g_start as u64) * GRANULE;
            let len = g_cnt * (GRANULE as usize);
            let buf = make_buf(len, &mut rng);
            rig.write_and_record(&mut ex, &core, v, off, buf);
        }
        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        rig.check_parity(None).unwrap();
    }

    // Choose which parity disk(s) to detach:
    // - For P=1: always [0].
    // - For P=2: either [0] (single-parity absent, p1 survives) or [0, 1] (both absent).
    let absent_indices: Vec<usize> = if n_parity == 1 || rng.random_bool(0.5) {
        (0..n_parity).collect()
    } else {
        vec![0]
    };
    let surviving_indices: Vec<usize> = (0..n_parity)
        .filter(|j| !absent_indices.contains(j))
        .collect();
    let absent_guids: Vec<ferraid_core::meta::PayloadPartUuid> = absent_indices
        .iter()
        .map(|&j| rig.parity_guids[j])
        .collect();

    // Phase 2: Read-only degraded leg first -> preserves epoch 0 and requires ZERO resync.
    {
        let host_snap_before = rig.host.durable_snapshot();
        let host_vol_before = rig.host.volatile_sector_count();
        let reps = rig.meta_replicas(&surviving_indices, &rig.host);
        let ag = rig.array_guid;
        let ro_mirror = drive(&mut ex, async move {
            ConfigMirror::read_agree(reps, Some(&ag)).await
        })
        .expect("RO degraded read_agree");
        assert_eq!(ro_mirror.seqno(), 1);
        for &pg in &rig.parity_guids {
            assert_eq!(ro_mirror.current().member(pg).unwrap().parity_epoch(), 0);
            assert_eq!(
                ro_mirror.current().member(pg).unwrap().state,
                MemberState::Ok
            );
        }
        assert_eq!(rig.host.durable_snapshot(), host_snap_before);
        assert_eq!(rig.host.volatile_sector_count(), host_vol_before);

        // Replug after RO degraded: all intent logs still valid at epoch 0, recover() is clean.
        let core = rig.open_healthy_core(&mut ex);
        let rec = {
            let c = core.clone();
            drive(&mut ex, async move { c.recover().await }).unwrap()
        };
        assert!(rec.was_clean);
        assert_eq!(rec.granules_rewritten, 0);
    }

    // Phase 3: Degraded R/W boot with `absent_indices` detached -> fence ONLY absent parity!
    let (surv_mirror, _) = {
        let reps = rig.meta_replicas(&surviving_indices, &rig.host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .expect("degraded survivor assemble")
    };
    let fg = absent_guids.clone();
    let (m_rc, seq2) = drive(&mut ex, async move {
        let mut m = surv_mirror;
        let s = m
            .update(|m| {
                let fenced = m.fence_absent_parity_for_rw_degraded(&fg).unwrap();
                assert_eq!(fenced.len(), fg.len());
            })
            .await;
        (m, s)
    });
    let seq2 = seq2.expect("commit degraded R/W fence");
    assert_eq!(seq2, 2);

    let fenced_meta = m_rc.current();
    for &j in &absent_indices {
        let pm = fenced_meta.member(rig.parity_guids[j]).unwrap();
        assert_eq!(pm.state, MemberState::Failed);
        assert_eq!(pm.parity_epoch(), 1);
    }
    for &j in &surviving_indices {
        let pm = fenced_meta.member(rig.parity_guids[j]).unwrap();
        assert_eq!(pm.state, MemberState::Ok);
        assert_eq!(pm.parity_epoch(), 0, "surviving parity must keep epoch 0");
    }
    drop(m_rc);

    // Phase 4: Land fresh distinct guest writes while `absent_indices` are detached.
    {
        let d_inits = data_inits(rig.data_devs.clone());
        let mut p_inits = Vec::with_capacity(n_parity);
        for j in 0..n_parity {
            let kind = ParityKind::try_from(j as u8).unwrap();
            if absent_indices.contains(&j) {
                p_inits.push(ParityMemberInit::Failed {
                    kind,
                    len_bytes: rig.parity_len,
                    io_align: 4096,
                });
            } else {
                p_inits.push(ParityMemberInit::Healthy {
                    kind,
                    dev: rig.parity_payloads[j].clone(),
                    intent: rig.open_intent(&mut ex, j),
                });
            }
        }
        let io_align = max_io_align(&d_inits, &p_inits);
        let deg_core = ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap();

        let absent_ops: usize = rng.random_range(1..=6);
        for _ in 0..absent_ops {
            let v = rng.random_range(0..n_data);
            let max_g = (data_lens[v] / GRANULE) as usize;
            let g_start = rng.random_range(0..max_g);
            let g_cnt = rng.random_range(1..=(max_g - g_start).min(3));
            let off = (g_start as u64) * GRANULE;
            let len = g_cnt * (GRANULE as usize);
            let prev = rig.oracle[v][off as usize..off as usize + len].to_vec();
            let buf = make_distinct_buf(&prev, &mut rng);
            rig.write_and_record(&mut ex, &deg_core, v, off, buf);
        }
        let c = deg_core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        rig.verify_all(&mut ex, &deg_core);
    }

    // Surviving parity (if any) stayed consistent; absent parity is now stale!
    if !surviving_indices.is_empty() {
        rig.check_parity(Some(&surviving_indices))
            .expect("surviving parity stayed consistent");
    }

    // Phase 5: Replug stale absent parity disk(s) -> Layer 1 adopts S+1 (Failed @ epoch 1),
    // Layer 2 rejects stale epoch-0 IntentLogs while accepting surviving epoch-0 IntentLog(s).
    let all_idx: Vec<usize> = (0..n_parity).collect();
    let (replug_mirror, rep) = {
        let reps = rig.meta_replicas(&all_idx, &rig.host);
        let ag = rig.array_guid;
        drive(&mut ex, async move {
            ConfigMirror::assemble(reps, Some(&ag)).await
        })
        .expect("assemble on replug")
    };
    assert_eq!(rep.adopted_seqno, 2);
    let replug_meta = replug_mirror.current();

    for &j in &absent_indices {
        let pm = replug_meta.member(rig.parity_guids[j]).unwrap();
        assert_eq!(pm.state, MemberState::Failed);
        assert_eq!(pm.parity_epoch(), 1);
        let stale_log = rig.open_intent(&mut ex, j);
        assert!(stale_log.was_clean_shutdown());
        assert!(stale_log.dirty_regions().is_empty());
        assert!(
            !stale_log
                .params()
                .matches_expected(&rig.expected_intent_for(j, 1))
        );
    }
    for &j in &surviving_indices {
        let pm = replug_meta.member(rig.parity_guids[j]).unwrap();
        assert_eq!(pm.state, MemberState::Ok);
        assert_eq!(pm.parity_epoch(), 0);
        let ok_log = rig.open_intent(&mut ex, j);
        assert!(ok_log.was_clean_shutdown());
        assert!(
            ok_log
                .params()
                .matches_expected(&rig.expected_intent_for(j, 0))
        );
    }

    // Phase 6: Rebuild every fenced parity member at parity_epoch == 1 and verify oracle + degraded read.
    let d_inits = data_inits(rig.data_devs.clone());
    let mut p_inits = Vec::with_capacity(n_parity);
    for j in 0..n_parity {
        let kind = ParityKind::try_from(j as u8).unwrap();
        if absent_indices.contains(&j) {
            p_inits.push(ParityMemberInit::Failed {
                kind,
                len_bytes: rig.parity_len,
                io_align: 4096,
            });
        } else {
            p_inits.push(ParityMemberInit::Healthy {
                kind,
                dev: rig.parity_payloads[j].clone(),
                intent: rig.open_intent(&mut ex, j),
            });
        }
    }
    let io_align = max_io_align(&d_inits, &p_inits);
    let core = ArrayCore::new(rig.layout(), io_align, d_inits, p_inits).unwrap();

    for &j in &absent_indices {
        let new_log = rig.create_all_dirty_intent(&mut ex, j, 1);
        core.replace_disk(
            DiskRef::Parity(j as u32),
            rig.parity_payloads[j].clone(),
            Some(new_log),
        )
        .unwrap();
        loop {
            let c = core.clone();
            let r = drive(&mut ex, async move { c.rebuild_step(4).await }).unwrap();
            if r.progress.done {
                break;
            }
        }
    }
    {
        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }

    // Commit fenced parity disks back to Ok (preserving parity_epoch == 1).
    let ags = absent_guids.clone();
    drive(&mut ex, async move {
        let mut m = replug_mirror;
        m.update(|m| {
            for g in &ags {
                m.members
                    .iter_mut()
                    .find(|x| x.part_uuid == *g)
                    .unwrap()
                    .state = MemberState::Ok;
            }
        })
        .await
    })
    .unwrap();

    rig.check_parity(None)
        .unwrap_or_else(|e| panic!("seed {seed:#x} (P={n_parity}) parity mismatch: {e}"));

    // Fail `min(n_parity, n_data)` data disks and verify full degraded reconstruction!
    let fail_count = n_parity.min(n_data);
    for (v, d) in rig.data_devs.iter().enumerate().take(fail_count) {
        core.fail_disk(DiskRef::Data(v as u32));
        d.kill();
    }
    rig.verify_all(&mut ex, &core);
}

#[test]
fn stale_parity_epoch_seed_matrix_p1_and_p2() {
    let seed = sim_test_seed("stale_parity_epoch_seed_matrix_p1_and_p2");
    for k in 0..24u64 {
        run_matrix_seed(seed.derived(k), 1);
    }
    for k in 0..24u64 {
        run_matrix_seed(seed.derived(100 + k), 2);
    }
}
