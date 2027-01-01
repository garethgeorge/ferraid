//! Shared bench support: a minimal in-memory `BlockDev` and array builders.
//!
//! Included from each bench target via `#[path = "support/mod.rs"] mod
//! support;` (this file is NOT itself a bench target — it lives in a
//! subdirectory with no `main.rs`, so cargo never auto-discovers it).
//!
//! Deliberately NOT `SimDev`: we want the array core's CPU + allocation cost on
//! the hot paths, with no fault-injection / determinism machinery in the
//! numbers. `MemDev` completes every IO instantly and synchronously.
#![allow(dead_code)]

use std::cell::RefCell;
use std::future::Future;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, DataMemberInit, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, DevResult, UnfilledBuf};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::{ArrayLayout, SWEEP_CHUNK_BYTES, align_up};
use ferraid_core::meta::DEFAULT_IO_ALIGN;
use ferraid_core::parity::{
    DataShard, DataSlot, Parities, ParityCode, ParityKind, ShardRole, SolveRequest,
};

// ---- geometry the benches share --------------------------------------------

/// Streaming sweep step size (256 KiB) used by background sweep benches.
pub const SWEEP_CHUNK: u64 = SWEEP_CHUNK_BYTES;
/// Region (1 MiB): the write-intent dirty unit. Scaled down from the 1 GiB
/// production default so an array is a handful of regions and intent marking
/// amortizes over a realistic extent per region.
pub const REGION: u64 = 1024 * 1024;
/// Data-disk length for the write/read/scrub arrays (4 MiB => 4 regions).
/// Big enough that geometry is realistic, small enough to build fast.
pub const DISK_LEN: u64 = 4 * 1024 * 1024;
/// Smaller disk for the rebuild array (1 MiB => 1 region): the rebuild bench
/// re-arms (fresh spare) every iteration, so a small spare keeps the untimed
/// setup cheap.
pub const REBUILD_DISK_LEN: u64 = 1024 * 1024;

const IO_ALIGN: u32 = 4096;

// ---- MemDev ----------------------------------------------------------------

/// A heap-backed `BlockDev` with instant, synchronous completion. ~40 lines.
pub struct MemDev {
    data: RefCell<Vec<u8>>,
    align: u32,
}

impl MemDev {
    pub fn new(len: usize) -> Self {
        Self {
            data: RefCell::new(vec![0u8; len]),
            align: IO_ALIGN,
        }
    }

    pub fn from_vec(v: Vec<u8>) -> Self {
        Self {
            data: RefCell::new(v),
            align: IO_ALIGN,
        }
    }
}

impl BlockDev for MemDev {
    fn len_bytes(&self) -> u64 {
        self.data.borrow().len() as u64
    }
    fn io_align(&self) -> u32 {
        self.align
    }
    async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> DevResult<()> {
        let d = self.data.borrow();
        let off = off as usize;
        let n = buf.len();
        if off + n > d.len() {
            return Err(DevError::InvalidRange);
        }
        buf.as_mut_slice_for_io().copy_from_slice(&d[off..off + n]);
        Ok(())
    }
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let mut d = self.data.borrow_mut();
        let off = off as usize;
        if off + buf.len() > d.len() {
            return Err(DevError::InvalidRange);
        }
        d[off..off + buf.len()].copy_from_slice(buf.as_slice());
        Ok(())
    }
    async fn flush(&self) -> DevResult<()> {
        Ok(())
    }
}

// ---- executor --------------------------------------------------------------

/// Drive a future to completion. The core's futures over `MemDev` never park on
/// real IO; the only await points are cooperative (uncontended locks resolve
/// immediately in this single-task setting). `smol::block_on` handles wakers
/// correctly regardless.
pub fn block_on<T>(fut: impl Future<Output = T>) -> T {
    smol::block_on(fut)
}

// ---- array construction ----------------------------------------------------

/// Deterministic fill so reconstruction/verify operate on non-trivial bytes.
fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut v = vec![0u8; len];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x & 0xFF) as u8;
    }
    v
}

/// Compute positional parity over whole-disk shards (parity is bytewise, so one
/// encode over `disk_len`-sized shards is identical to chunk-wise encoding).
fn compute_parity(data: &[Vec<u8>], num_parity: usize, cover: usize) -> Vec<Vec<u8>> {
    let code = ParityCode::new(data.len(), num_parity).unwrap();
    // All data disks are `cover` bytes here (no zero-extension needed).
    let mut data_shards: Vec<DataShard<ShardRole<'_>>> = data
        .iter()
        .enumerate()
        .map(|(i, v)| {
            DataShard::new(
                DataSlot::new(i as u8).unwrap(),
                ShardRole::Input(v.as_slice()),
            )
        })
        .collect();
    let mut parity: Vec<Vec<u8>> = (0..num_parity).map(|_| vec![0u8; cover]).collect();
    code.solve(SolveRequest {
        data: &mut data_shards,
        parity: parity_roles_out(&mut parity),
    })
    .unwrap();
    parity
}

/// Build an `ArrayCore` over `MemDev`s with consistent parity and all-clean
/// intent logs. `disk_len` must be a multiple of `REGION`.
pub fn build_array(num_data: usize, num_parity: usize, disk_len: u64) -> Rc<ArrayCore<MemDev>> {
    let cover = align_up(disk_len, u64::from(DEFAULT_IO_ALIGN));
    let data: Vec<Vec<u8>> = (0..num_data)
        .map(|i| fill_pattern(disk_len as usize, i as u64 + 1))
        .collect();
    let parity = compute_parity(&data, num_parity, cover as usize);

    let data_members: Vec<DataMemberInit<MemDev>> = data
        .into_iter()
        .enumerate()
        .map(|(i, v)| DataMemberInit::Healthy {
            slot: DataSlot::new(i as u8).unwrap(),
            dev: MemDev::from_vec(v),
        })
        .collect();

    let region_count = cover / REGION;
    let params = IntentParams::new([0xA1; 16], [0xB1; 16], REGION, region_count);
    let intent_len = params.device_len_required();
    let parity_members: Vec<ParityMemberInit<MemDev>> = parity
        .into_iter()
        .enumerate()
        .map(|(j, v)| {
            let p = IntentParams::new([0xA1; 16], [0xB1 + j as u8; 16], REGION, region_count);
            let dev = MemDev::new(intent_len as usize);
            let intent = block_on(IntentLog::create(dev, p)).unwrap();
            ParityMemberInit::Healthy {
                kind: ParityKind::try_from(j as u8).unwrap(),
                dev: MemDev::from_vec(v),
                intent,
            }
        })
        .collect();

    let layout = ArrayLayout::new(REGION, num_data as u32, num_parity as u32).unwrap();
    ArrayCore::new(layout, DEFAULT_IO_ALIGN, data_members, parity_members).unwrap()
}

/// A freshly formatted, all-dirty intent log on a spare's tail (parity replace
/// requires one). Geometry matches the array.
pub fn fresh_intent(disk_len: u64) -> IntentLog<MemDev> {
    let cover = align_up(disk_len, u64::from(DEFAULT_IO_ALIGN));
    let region_count = cover / REGION;
    let params = IntentParams::new([0xA1; 16], [0xC1; 16], REGION, region_count);
    let dev = MemDev::new(params.device_len_required() as usize);
    let log = block_on(IntentLog::create(dev, params)).unwrap();
    // Mark every region dirty (a replaced parity disk is recovery-suspect
    // everywhere until re-certified).
    block_on(log.mark_dirty(0..region_count)).unwrap();
    log
}

/// Fail `target` then swap in a fresh spare, arming a rebuild from cursor 0.
/// Works whether the previous state was Healthy, Failed, or Rebuilding (failing
/// the rebuild target clears any stale in-flight rebuild state).
pub fn arm_rebuild(array: &ArrayCore<MemDev>, target: DiskRef, disk_len: u64) {
    array.fail_disk(target);
    let spare = MemDev::new(disk_len as usize);
    match target {
        DiskRef::Data(i) => array.replace_data_disk(i as usize, spare).unwrap(),
        DiskRef::Parity(j) => array
            .replace_parity_disk(j as usize, spare, fresh_intent(disk_len))
            .unwrap(),
    }
}

/// An `AlignedBuf` of `len` bytes filled with `byte`.
pub fn buf_of(byte: u8, len: usize) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    b.as_mut_slice().fill(byte);
    b
}

/// A `ParityCode` plus `num_data` data shards and `num_parity` parity shards,
/// all `shard` bytes, for the parity micro-benches.
pub fn parity_fixture(
    num_data: usize,
    num_parity: usize,
    shard: usize,
) -> (ParityCode, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let data: Vec<Vec<u8>> = (0..num_data)
        .map(|i| fill_pattern(shard, i as u64 + 7))
        .collect();
    let parity: Vec<Vec<u8>> = (0..num_parity).map(|_| vec![0u8; shard]).collect();
    let code = ParityCode::new(num_data, num_parity).unwrap();
    (code, data, parity)
}

/// Map up to 3 mutable parity buffers to `Parities<ShardRole<'_>>` as outputs
/// on the stack (zero heap allocations).
#[inline(always)]
pub fn parity_roles_out<'a>(parity: &'a mut [Vec<u8>]) -> Parities<ShardRole<'a>> {
    match parity {
        [p0] => Parities {
            p: ShardRole::Output(p0.as_mut_slice()),
            q: ShardRole::Absent,
            r: ShardRole::Absent,
        },
        [p0, p1] => Parities {
            p: ShardRole::Output(p0.as_mut_slice()),
            q: ShardRole::Output(p1.as_mut_slice()),
            r: ShardRole::Absent,
        },
        [p0, p1, p2] => Parities {
            p: ShardRole::Output(p0.as_mut_slice()),
            q: ShardRole::Output(p1.as_mut_slice()),
            r: ShardRole::Output(p2.as_mut_slice()),
        },
        _ => panic!("unsupported parity count {}", parity.len()),
    }
}

/// Map up to 3 mutable parity buffers to `Parities<Option<&mut [u8]>>` on the
/// stack (zero heap allocations).
#[inline(always)]
pub fn parity_opts_mut(parity: &mut [Vec<u8>]) -> Parities<Option<&mut [u8]>> {
    match parity {
        [p0] => Parities {
            p: Some(p0.as_mut_slice()),
            q: None,
            r: None,
        },
        [p0, p1] => Parities {
            p: Some(p0.as_mut_slice()),
            q: Some(p1.as_mut_slice()),
            r: None,
        },
        [p0, p1, p2] => Parities {
            p: Some(p0.as_mut_slice()),
            q: Some(p1.as_mut_slice()),
            r: Some(p2.as_mut_slice()),
        },
        _ => panic!("unsupported parity count {}", parity.len()),
    }
}

/// Map up to 3 parity buffers to `Parities<Option<&[u8]>>` on the stack (zero
/// heap allocations).
#[inline(always)]
pub fn parity_opts(parity: &[Vec<u8>]) -> Parities<Option<&[u8]>> {
    match parity {
        [p0] => Parities {
            p: Some(p0.as_slice()),
            q: None,
            r: None,
        },
        [p0, p1] => Parities {
            p: Some(p0.as_slice()),
            q: Some(p1.as_slice()),
            r: None,
        },
        [p0, p1, p2] => Parities {
            p: Some(p0.as_slice()),
            q: Some(p1.as_slice()),
            r: Some(p2.as_slice()),
        },
        _ => panic!("unsupported parity count {}", parity.len()),
    }
}
