use ferraid_core::blockdev::BlockDev;
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, device_len_required,
};
use ferraid_core::layout::ArrayLayout;
use rand::Rng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;

use crate::testkit::{self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig};
use crate::{SimDev, substream};

use super::types::FuzzConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShapeKind {
    Baseline,
    SingleData,
    WideMultiPage,
    TripleParity,
    ExtremeRagged,
    TinySubRegion,
}

#[derive(Clone)]
pub(super) struct Geometry {
    pub(super) data_lens: Vec<u64>,
    pub(super) n_parity: u32,
    pub(super) step_unit: u64,
    pub(super) region: u64,
    pub(super) data_au: Vec<u32>,
    pub(super) parity_au: Vec<u32>,
    pub(super) intent_regions_override: Option<u64>,
    pub(super) shape_kind: ShapeKind,
}

impl Geometry {
    pub(super) fn pool_io_align(&self) -> u64 {
        self.data_au
            .iter()
            .chain(&self.parity_au)
            .copied()
            .max()
            .unwrap_or(512) as u64
    }

    pub(super) fn is_baseline_512(&self) -> bool {
        self.intent_regions_override.is_none()
            && self.data_au.iter().all(|&a| a == 512)
            && self.parity_au.iter().all(|&a| a == 512)
    }

    pub(super) fn intent_region_count(&self, pcover: u64) -> u64 {
        let min_rc = pcover.div_ceil(self.region);
        self.intent_regions_override
            .map_or(min_rc, |ov| ov.max(min_rc))
    }

    pub(super) fn parity_dev_len(&self, pcover: u64) -> u64 {
        testkit::parity_dev_len(pcover, self.region)
    }

    pub(super) fn intent_dev_len(&self, pcover: u64) -> u64 {
        device_len_required(self.intent_region_count(pcover))
    }

    pub(super) async fn create_intent(
        &self,
        dev: &SimDev,
        pcover: u64,
        all_dirty: bool,
    ) -> Result<IntentLog<SimDev>, String> {
        let rc = self.intent_region_count(pcover);
        let mut parity_uuid = FUZZ_UUID;
        parity_uuid[15] ^= 0x5A;
        let log = IntentLog::create(
            dev.clone(),
            IntentParams::new(FUZZ_UUID, parity_uuid, self.region, rc),
        )
        .await
        .map_err(|e| format!("intent create: {e}"))?;
        if all_dirty {
            log.mark_dirty(0..rc)
                .await
                .map_err(|e| format!("mark all dirty: {e}"))?;
        }
        Ok(log)
    }

    pub(super) async fn open_or_recreate_intent(
        &self,
        dev: &SimDev,
        pcover: u64,
    ) -> Result<IntentLog<SimDev>, String> {
        match IntentLog::open(dev.clone()).await {
            Ok(log) => Ok(log),
            Err(IntentError::NoValidHeader) => self.create_intent(dev, pcover, true).await,
            Err(e) => Err(format!("intent open: {e}")),
        }
    }
}

fn aligned_ragged_tail(step_unit: u64, align: u64, rng: &mut ChaCha8Rng) -> u64 {
    let steps = step_unit / align;
    if steps > 1 && rng.random_bool(0.4) {
        rng.random_range(1..steps) * align
    } else {
        step_unit
    }
}

pub(super) fn pick_geometry(seed: u64, _cfg: &FuzzConfig) -> Geometry {
    // Extreme shapes + mixed `atomic_unit` mode (strictly new substream label).
    let mut rng = substream(seed, "shape-geometry");
    let shape_kind = match rng.random_range(0..7u32) {
        0 => ShapeKind::SingleData,
        1 => ShapeKind::WideMultiPage,
        2 => ShapeKind::TripleParity,
        3 => ShapeKind::ExtremeRagged,
        4 => ShapeKind::TinySubRegion,
        _ => ShapeKind::Baseline,
    };

    let (n_data, n_parity, step_unit, region_mult, intent_regions_override) = match shape_kind {
        ShapeKind::SingleData => {
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[2u64, 4, 8].choose(&mut rng).unwrap();
            (1usize, rng.random_range(1..=2u32), g, rm, None)
        }
        ShapeKind::WideMultiPage => {
            let nd = rng.random_range(10..=12usize);
            let np = rng.random_range(1..=3u32);
            let rm = *[2u64, 4].choose(&mut rng).unwrap();
            (nd, np, 8 * 1024u64, rm, Some(REGIONS_PER_PAGE + 64))
        }
        ShapeKind::TripleParity => {
            // N >= 4 guarantees 1..=3 victims AND 4 beyond-tolerance victims
            // leave >= 1 healthy data disk + >= 1 writable parity disk.
            let nd = rng.random_range(4..=6usize);
            let rm = *[2u64, 4].choose(&mut rng).unwrap();
            (nd, 3u32, 8 * 1024u64, rm, None)
        }
        ShapeKind::ExtremeRagged => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let rm = *[4u64, 8].choose(&mut rng).unwrap();
            (nd, np, 8 * 1024u64, rm, None)
        }
        ShapeKind::TinySubRegion => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[4u64, 8, 16].choose(&mut rng).unwrap();
            (nd, np, g, rm, None)
        }
        ShapeKind::Baseline => {
            let nd = rng.random_range(2..=4usize);
            let np = rng.random_range(1..=3u32);
            let g = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
            let rm = *[4u64, 8, 16].choose(&mut rng).unwrap();
            (nd, np, g, rm, None)
        }
    };

    // Mixed `atomic_unit ∈ {512, 4096}`: 512e data + 4Kn parity, 4Kn data +
    // 512e parity, per-disk heterogeneous, or homogeneous.
    let (data_au, parity_au) = match rng.random_range(0..10u32) {
        0..=3 => (vec![512u32; n_data], vec![4096u32; n_parity as usize]),
        4..=7 => (vec![4096u32; n_data], vec![512u32; n_parity as usize]),
        8 => {
            let mut dau: Vec<u32> = (0..n_data)
                .map(|_| if rng.random_bool(0.5) { 4096 } else { 512 })
                .collect();
            let mut pau: Vec<u32> = (0..n_parity)
                .map(|_| if rng.random_bool(0.5) { 4096 } else { 512 })
                .collect();
            // Ensure at least one 512 and one 4096 exist across the array.
            if dau.iter().chain(&pau).all(|&a| a == 512) {
                pau[0] = 4096;
            } else if dau.iter().chain(&pau).all(|&a| a == 4096) {
                dau[0] = 512;
            }
            (dau, pau)
        }
        _ => {
            let au = if rng.random_bool(0.5) {
                4096u32
            } else {
                512u32
            };
            (vec![au; n_data], vec![au; n_parity as usize])
        }
    };

    // Under immutable pool `io_align` (Option 3A), every vdev enforces
    // `pool_au = max(all data_au, all parity_au)`.
    let max_par_au = data_au
        .iter()
        .chain(&parity_au)
        .copied()
        .max()
        .unwrap_or(512);
    let data_lens: Vec<u64> = match shape_kind {
        ShapeKind::SingleData => {
            let align = max_par_au as u64;
            let gc = rng.random_range(3..=8u64);
            vec![(gc - 1) * step_unit + aligned_ragged_tail(step_unit, align, &mut rng)]
        }
        ShapeKind::WideMultiPage => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(2..=4u64);
                (gc - 1) * step_unit + aligned_ragged_tail(step_unit, align, &mut rng)
            })
            .collect(),
        ShapeKind::TripleParity => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(3..=5u64);
                (gc - 1) * step_unit + aligned_ragged_tail(step_unit, align, &mut rng)
            })
            .collect(),
        ShapeKind::ExtremeRagged => {
            let shallow_idx = rng.random_range(0..n_data);
            let deep_idx = (shallow_idx + rng.random_range(1..n_data)) % n_data;
            (0..n_data)
                .map(|i| {
                    let align = max_par_au as u64;
                    if i == shallow_idx {
                        step_unit
                    } else if i == deep_idx {
                        // Guarantees max_len / min_len ∈ [9, 16] (>= 8..16x).
                        rng.random_range(9..=16u64) * step_unit
                    } else {
                        let gc = rng.random_range(2..=4u64);
                        (gc - 1) * step_unit + aligned_ragged_tail(step_unit, align, &mut rng)
                    }
                })
                .collect()
        }
        ShapeKind::TinySubRegion => (0..n_data)
            .map(|_| {
                let align = max_par_au as u64;
                let gc = rng.random_range(1..=2u64);
                if gc == 1 {
                    step_unit
                } else {
                    step_unit + aligned_ragged_tail(step_unit, align, &mut rng)
                }
            })
            .collect(),
        ShapeKind::Baseline => {
            let deep = rng.random_bool(0.25);
            let deep_idx = if deep {
                rng.random_range(0..n_data)
            } else {
                usize::MAX
            };
            (0..n_data)
                .map(|i| {
                    let align = max_par_au as u64;
                    let gc = if i == deep_idx {
                        rng.random_range(12..=24u64)
                    } else {
                        rng.random_range(3..=6u64)
                    };
                    (gc - 1) * step_unit + aligned_ragged_tail(step_unit, align, &mut rng)
                })
                .collect()
        }
    };

    Geometry {
        data_lens,
        n_parity,
        step_unit,
        region: step_unit * region_mult,
        data_au,
        parity_au,
        intent_regions_override,
        shape_kind,
    }
}

pub(super) async fn build_rig(seed: u64, geo: &Geometry) -> Result<SimRig, String> {
    if geo.is_baseline_512() {
        return SimRig::build(seed, &geo.data_lens, geo.n_parity, rig_params(geo)).await;
    }
    let n_data = geo.data_lens.len() as u32;
    let layout =
        ArrayLayout::new(geo.region, n_data, geo.n_parity).map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.pool_io_align());
    let data: Vec<SimDev> = geo
        .data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            SimDev::with_atomic_unit(l, geo.data_au[i], substream(seed, &format!("data{i}")))
        })
        .collect();
    let plen = geo.parity_dev_len(pc);
    let parity: Vec<SimDev> = (0..geo.n_parity as usize)
        .map(|j| {
            SimDev::with_atomic_unit(
                plen,
                geo.parity_au[j],
                substream(seed, &format!("parity{j}")),
            )
        })
        .collect();
    let ilen = geo.intent_dev_len(pc);
    let intent_devs: Vec<SimDev> = (0..geo.n_parity as usize)
        .map(|j| SimDev::new(ilen, substream(seed, &format!("intent{j}"))))
        .collect();

    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.create_intent(dev, pc, false).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

pub(super) async fn reopen_rig(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
) -> Result<SimRig, String> {
    if geo.is_baseline_512()
        && data
            .iter()
            .zip(&geo.data_lens)
            .all(|(d, &len)| d.len_bytes() == len)
    {
        return SimRig::reopen(
            data,
            parity,
            intent_devs,
            &geo.data_lens,
            geo.n_parity,
            rig_params(geo),
        )
        .await;
    }
    let n_data = geo.data_lens.len() as u32;
    let layout =
        ArrayLayout::new(geo.region, n_data, geo.n_parity).map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.pool_io_align());
    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.open_or_recreate_intent(dev, pc).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

pub(super) async fn reopen_rig_with_degraded(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
    failed_data: &[usize],
    absent_data: &[usize],
    failed_parity: &[usize],
) -> Result<SimRig, String> {
    let params = rig_params(geo);
    let data_specs: Vec<DataSlotSpec> = data
        .iter()
        .zip(&geo.data_lens)
        .enumerate()
        .map(|(i, (d, &len))| {
            if absent_data.contains(&i) {
                DataSlotSpec::absent(len, geo.data_au[i])
            } else if failed_data.contains(&i) {
                DataSlotSpec::failed(len, geo.data_au[i])
            } else {
                DataSlotSpec::healthy_clamped(d.clone(), len)
            }
        })
        .collect();
    let parity_specs: Vec<ParitySlotSpec> = parity
        .iter()
        .zip(&intent_devs)
        .enumerate()
        .map(|(j, (pdev, idev))| {
            if failed_parity.contains(&j) {
                ParitySlotSpec::failed(pdev.len_bytes(), pdev.io_align())
            } else {
                ParitySlotSpec::healthy(pdev.clone(), idev.clone(), IntentInitMode::OpenOrRecreate)
                    .with_intent_regions(geo.intent_regions_override)
            }
        })
        .collect();
    let core = testkit::assemble_sim_core(params, data_specs, parity_specs).await?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

pub(super) async fn reopen_rig_with_absent(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
    absent_data: &[usize],
    failed_parity: &[usize],
) -> Result<SimRig, String> {
    reopen_rig_with_degraded(
        geo,
        data,
        parity,
        intent_devs,
        &[],
        absent_data,
        failed_parity,
    )
    .await
}

pub(super) async fn reopen_rig_degraded(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
    failed_parity: &[usize],
) -> Result<SimRig, String> {
    reopen_rig_with_absent(geo, data, parity, intent_devs, &[], failed_parity).await
}

pub(super) async fn reopen_rig_all_dirty(
    geo: &Geometry,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intent_devs: Vec<SimDev>,
) -> Result<SimRig, String> {
    let n_data = geo.data_lens.len() as u32;
    let layout =
        ArrayLayout::new(geo.region, n_data, geo.n_parity).map_err(|e| format!("layout: {e}"))?;
    let pc = testkit::pcover(&geo.data_lens, geo.pool_io_align());
    let mut intents = Vec::with_capacity(parity.len());
    for dev in &intent_devs {
        intents.push(geo.create_intent(dev, pc, true).await?);
    }
    let data_members: Vec<SimDev> = data
        .iter()
        .zip(&geo.data_lens)
        .map(|(d, &len)| d.slice(0, len).map_err(|e| format!("data slice: {e}")))
        .collect::<Result<_, _>>()?;
    let core = testkit::open_sim_core(layout, data_members, parity.clone(), intents)
        .map_err(|e| format!("assemble all-dirty: {e}"))?;
    Ok(SimRig {
        core,
        data,
        parity,
        intents: intent_devs,
    })
}

pub(super) const FUZZ_UUID: [u8; 16] = [0xFA; 16];

/// Rig knobs for the fuzz geometry: parity members are the usable prefix of
/// each disk (data members are zero-based full windows), and each parity
/// disk's tail metadata window carries its own intent log.
pub(super) fn rig_params(geo: &Geometry) -> RigParams {
    RigParams::new(geo.region, FUZZ_UUID)
}
