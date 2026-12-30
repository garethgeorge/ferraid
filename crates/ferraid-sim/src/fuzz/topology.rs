use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::disk_ref::DiskRef;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::{SimDev, substream};

use super::geometry::{reopen_rig, reopen_rig_all_dirty};
use super::harness::{Harness, ensure};
use super::types::{Failure, FuzzConfig};

/// Dynamic offline topology mutation phase: simulates real pool topology edits
/// without losing `shadow` (`add_data_disk` including raising `pcover`,
/// `remove_data_disk`, `remove_parity_disk` `P=3->2->1` with all-dirty resync
/// and post-removal degraded-read shadow check, `add_parity_disk`, and
/// `replace_with_larger_spare` clamped to original usable length).
pub(super) fn topology_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.topology_phases += 1;
    let topo_no = h.summary.topology_phases;
    let seed = h.seed;
    let mut trng = substream(seed, &format!("topo-{topo_no}"));

    // Clean offline stop before topology mutation.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-topology settle",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("pre-topology audit")?;

    let n_data = h.geo.data_lens.len();
    let n_par = h.geo.n_parity;
    let mut op = trng.random_range(0..5u32);
    if op == 0 && n_data >= 14 {
        op = 1;
    } else if op == 1 && n_data <= 1 {
        op = 0;
    } else if op == 2 && n_par <= 1 {
        op = 3;
    } else if op == 3 && n_par >= 3 {
        op = 2;
    }

    match op {
        0 => topo_add_data_disk(h, cfg, topo_no, &mut trng),
        1 => topo_remove_data_disk(h, &mut trng),
        2 => topo_remove_parity_disk(h, &mut trng),
        3 => topo_add_parity_disk(h, cfg, topo_no, &mut trng),
        _ => topo_replace_with_larger_spare(h, topo_no, &mut trng),
    }
}

fn topo_add_data_disk(
    h: &mut Harness,
    _cfg: &FuzzConfig,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let old_pcover = h.pcover();
    let pool_au = h
        .geo
        .data_au
        .iter()
        .chain(&h.geo.parity_au)
        .copied()
        .max()
        .unwrap_or(512);
    // Match production `add_data_disks_with_options`: new disks must have logical
    // sector size <= persisted pool `io_align`.
    let new_au = if pool_au >= 4096 && trng.random_bool(0.5) {
        4096u32
    } else {
        512u32
    };
    let align = pool_au as u64;
    let raise_pcover = trng.random_bool(0.65);
    let new_len = if raise_pcover {
        let extra_g = if old_pcover >= 12 * h.geo.step_unit {
            1u64
        } else {
            trng.random_range(1..=2u64)
        };
        ferraid_core::layout::align_up(old_pcover, align) + extra_g * h.geo.step_unit
    } else {
        let gc = trng.random_range(1..=3u64);
        ((gc * h.geo.step_unit) / align) * align
    };

    let new_dev = SimDev::with_atomic_unit(
        new_len,
        new_au,
        substream(seed, &format!("topo-add-d-{topo_no}")),
    );
    let new_idx = h.rig.data.len();
    h.rig.data.push(new_dev);
    h.geo.data_lens.push(new_len);
    h.geo.data_au.push(new_au);
    h.shadow.push(vec![0u8; new_len as usize]);

    let new_pcover = h.pcover();
    if new_pcover > old_pcover {
        h.summary.topo_pcover_grew += 1;
        let needed = h.geo.parity_dev_len(new_pcover);
        let needed_intent = h.geo.intent_dev_len(new_pcover);
        for (j, pdev) in h.rig.parity.iter_mut().enumerate() {
            if pdev.len_bytes() < needed {
                *pdev = SimDev::with_atomic_unit(
                    needed,
                    h.geo.parity_au[j],
                    substream(seed, &format!("topo-grow-p-{topo_no}-{j}")),
                );
            }
        }
        for (j, idev) in h.rig.intents.iter_mut().enumerate() {
            if idev.len_bytes() < needed_intent {
                *idev = SimDev::new(
                    needed_intent,
                    substream(seed, &format!("topo-grow-i-{topo_no}-{j}")),
                );
            }
        }
    }

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo add_data reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo add_data resync",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    // Write into the newly added data disk (past old_pcover if pcover grew!).
    let w_align = h.rig.core.vdev_io_align(new_idx).unwrap_or(512) as u64;
    let w_off = if new_pcover > old_pcover {
        old_pcover
    } else {
        0
    };
    let w_len = w_align.min(new_len - w_off) as usize;
    let pay: Vec<u8> = (0..w_len).map(|_| trng.random()).collect();
    {
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(new_idx, w_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo add_data probe write",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    h.shadow[new_idx][w_off as usize..w_off as usize + w_len].copy_from_slice(&pay);
    h.verify_shadow("topo add_data shadow")?;
    h.audit_durable("topo add_data audit")?;
    h.summary.topo_add_data += 1;
    Ok(())
}

fn topo_remove_data_disk(h: &mut Harness, trng: &mut ChaCha8Rng) -> Result<(), Failure> {
    let seed = h.seed;
    let rm = trng.random_range(0..h.geo.data_lens.len());
    h.rig.data.remove(rm);
    h.geo.data_lens.remove(rm);
    h.geo.data_au.remove(rm);
    h.shadow.remove(rm);

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo remove_data reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo remove_data resync",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;

    h.verify_shadow("topo remove_data shadow")?;
    h.audit_durable("topo remove_data audit")?;
    h.summary.topo_remove_data += 1;
    Ok(())
}

fn topo_remove_parity_disk(h: &mut Harness, trng: &mut ChaCha8Rng) -> Result<(), Failure> {
    let seed = h.seed;
    // When P >= 3, step down all the way P -> ... -> 1 (~60% of the time) to
    // exercise `P=3->2->1` (and RS->XOR) transitions with resync + degraded
    // read verification at every step.
    let steps = if h.geo.n_parity >= 3 && trng.random_bool(0.6) {
        h.geo.n_parity - 1
    } else {
        1
    };

    for _ in 0..steps {
        let rm_p = trng.random_range(0..h.rig.parity.len());
        h.rig.parity.remove(rm_p);
        h.rig.intents.remove(rm_p);
        h.geo.parity_au.remove(rm_p);
        h.geo.n_parity -= 1;

        let (data, parity, intents) = (
            h.rig.data.clone(),
            h.rig.parity.clone(),
            h.rig.intents.clone(),
        );
        let g = h.geo.clone();
        let rig = h
            .drive(
                async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
                "topo remove_parity reopen",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        h.rig = rig;
        let core = h.rig.core.clone();
        h.drive(
            async move {
                core.recover().await.map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo remove_parity resync",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
        h.audit_durable("topo remove_parity audit")?;

        // Post-removal degraded-read shadow check: fail one data disk so
        // reconstruction MUST succeed using only the remaining parity disks.
        let d_chk = trng.random_range(0..h.geo.data_lens.len());
        h.rig.core.fail_disk(DiskRef::Data(d_chk as u32));
        h.verify_shadow("topo remove_parity degraded read-back")?;

        // Clean reopen resets the simulated administrative Failed flag.
        let (data, parity, intents) = (
            h.rig.data.clone(),
            h.rig.parity.clone(),
            h.rig.intents.clone(),
        );
        let g = h.geo.clone();
        let rig = h
            .drive(
                async move { reopen_rig(&g, data, parity, intents).await },
                "topo remove_parity clean reopen",
            )?
            .map_err(|context| Failure::array(seed, None, context))?;
        h.rig = rig;
    }

    h.summary.topo_remove_parity += 1;
    Ok(())
}

fn topo_add_parity_disk(
    h: &mut Harness,
    _cfg: &FuzzConfig,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let can_4k = h.geo.data_lens.iter().all(|l| l.is_multiple_of(4096));
    let new_pau = if can_4k && trng.random_bool(0.5) {
        4096u32
    } else {
        512u32
    };
    let plen = h.geo.parity_dev_len(h.pcover());
    let new_p = SimDev::with_atomic_unit(
        plen,
        new_pau,
        substream(seed, &format!("topo-add-p-{topo_no}")),
    );
    let ilen = h.geo.intent_dev_len(h.pcover());
    let new_i = SimDev::new(ilen, substream(seed, &format!("topo-add-i-{topo_no}")));
    h.rig.parity.push(new_p);
    h.rig.intents.push(new_i);
    h.geo.parity_au.push(new_pau);
    h.geo.n_parity += 1;

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig_all_dirty(&g, data, parity, intents).await },
            "topo add_parity reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move {
            core.recover().await.map_err(|e| e.to_string())?;
            core.settle().await.map_err(|e| e.to_string())
        },
        "topo add_parity resync",
    )?
    .map_err(|context| Failure::array(seed, None, context))?;
    h.audit_durable("topo add_parity audit")?;

    // Fail Data(0) plus all OLD parity disks so reconstruction MUST rely on
    // the newly added parity disk!
    h.rig.core.fail_disk(DiskRef::Data(0));
    for old_j in 0..(h.geo.n_parity - 1) {
        h.rig.core.fail_disk(DiskRef::Parity(old_j));
    }
    h.verify_shadow("topo add_parity degraded check")?;

    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "topo add_parity clean reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;

    h.summary.topo_add_parity += 1;
    Ok(())
}

fn topo_replace_with_larger_spare(
    h: &mut Harness,
    topo_no: u32,
    trng: &mut ChaCha8Rng,
) -> Result<(), Failure> {
    let seed = h.seed;
    let i = trng.random_range(0..h.geo.data_lens.len());
    let orig_len = h.geo.data_lens[i];
    let extra = h.geo.step_unit * trng.random_range(1..=4u64);
    let target = DiskRef::Data(i as u32);

    h.rig.data[i].kill();
    h.rig.core.fail_disk(target);

    let spare = SimDev::with_atomic_unit(
        orig_len + extra,
        h.geo.data_au[i],
        substream(seed, &format!("topo-large-spare-{topo_no}")),
    );
    // Clamp the spare's member slice strictly to the original usable length.
    let member = spare
        .slice(0, orig_len)
        .map_err(|e| Failure::array(seed, None, format!("topo larger spare slice: {e}")))?;
    h.rig
        .core
        .replace_data_disk(i, member)
        .map_err(|e| Failure::array(seed, None, format!("topo larger spare replace: {e}")))?;
    h.rig.data[i] = spare;

    let core = h.rig.core.clone();
    let step_bytes = 8 * h.geo.step_unit;
    if core.data_rebuild_report().is_some() {
        h.drive(
            async move {
                loop {
                    let p = core
                        .data_rebuild_step(step_bytes)
                        .await
                        .map_err(|e| e.to_string())?;
                    if p.progress.done {
                        return Ok::<_, String>(());
                    }
                }
            },
            "topo larger spare rebuild",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }

    // Write right up to the clamped tail boundary (`orig_len - align`) and
    // verify zero bytes ever leak past `orig_len`.
    let align = h.rig.core.vdev_io_align(i).unwrap_or(512) as u64;
    let tail_off = orig_len - align;
    let pay: Vec<u8> = (0..align as usize).map(|_| trng.random()).collect();
    {
        let core = h.rig.core.clone();
        let p = pay.clone();
        h.drive(
            async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                core.write(i, tail_off, &buf)
                    .await
                    .map_err(|e| e.to_string())?;
                core.settle().await.map_err(|e| e.to_string())
            },
            "topo larger spare tail write",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    }
    h.shadow[i][tail_off as usize..orig_len as usize].copy_from_slice(&pay);

    ensure!(
        h,
        h.rig.data[i].len_bytes() == orig_len + extra,
        "larger spare lost its physical extra capacity"
    );
    let snap = h.rig.data[i].durable_snapshot();
    ensure!(
        h,
        snap[orig_len as usize..].iter().all(|&b| b == 0),
        "writes leaked past the clamped window onto the larger spare's extra tail"
    );
    h.verify_shadow("topo larger spare shadow")?;
    h.audit_durable("topo larger spare audit")?;

    // Verify reopen preserves clamping to `orig_len`.
    let (data, parity, intents) = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.intents.clone(),
    );
    let g = h.geo.clone();
    let rig = h
        .drive(
            async move { reopen_rig(&g, data, parity, intents).await },
            "topo larger spare reopen",
        )?
        .map_err(|context| Failure::array(seed, None, context))?;
    h.rig = rig;
    h.verify_shadow("topo larger spare post-reopen shadow")?;
    h.audit_durable("topo larger spare post-reopen audit")?;
    h.summary.topo_larger_spare += 1;
    Ok(())
}
