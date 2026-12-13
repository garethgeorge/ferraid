//! `SimHostStore`: deterministic in-memory implementation of
//! [`ferraid_common::config_store::HostConfigStore`] for host simulation and
//! 2PC chaos testing.
//!
//! Models POSIX crash physics (matching `PosixHostConfigStore` in Design 01
//! §3.2):
//! - Separate durable `committed` (`config.json`) and `tentative`
//!   (`config.tentative.json`) slots plus `unflushed` staging for in-flight
//!   writes/renames/unlinks.
//! - Multi-yield async steps so `SimExecutor` can interrupt and inject
//!   `power_cut()` between staging, atomic rename, and tentative unlink.
//! - Per-operation `EIO` and delay fault injection (`push_fault` /
//!   `set_fault_all`).
//! - OS / VM snapshot rollback (`snapshot()` / `restore()`).
//!
//! Like `SimDev`, `SimHostStore` is a cheap-cloneable `Rc<RefCell<State>>`
//! handle and NEVER holds a `RefCell` borrow across an `.await`.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use ferraid_common::blockdev::DevError;
use ferraid_common::config_store::{ConfigEnvelope, HostConfigStore};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::exec::yield_now;

const EIO: i32 = 5;

/// Which `HostConfigStore` operation a fault targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HostOpKind {
    ReadCommitted,
    ReadTentative,
    WriteTentative,
    Commit,
    DiscardTentative,
}

/// Fault action injected on a [`SimHostStore`] operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFaultAction {
    /// Fail the operation with `DevError::Io { errno: EIO, transient }`.
    ErrIo { transient: bool },
    /// Suspend `n` extra polls before executing normally.
    DelaySteps(u32),
}

/// Tallies of consumed faults on a [`SimHostStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFaultFires {
    pub transient_eio: u64,
    pub fatal_eio: u64,
    pub delay: u64,
}

/// Tallies of operations issued against a [`SimHostStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostOpCounts {
    pub read_committed: u64,
    pub read_tentative: u64,
    pub write_tentative: u64,
    pub commit: u64,
    pub discard_tentative: u64,
}

/// Point-in-time durable snapshot of a [`SimHostStore`] (models an OS/VM
/// snapshot that can be restored later to test stale or diverged host state).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostStoreSnapshot {
    pub committed: Option<ConfigEnvelope>,
    pub tentative: Option<ConfigEnvelope>,
}

#[derive(Default)]
struct FaultPlan {
    queues: BTreeMap<HostOpKind, VecDeque<HostFaultAction>>,
    all: BTreeMap<HostOpKind, HostFaultAction>,
}

impl FaultPlan {
    fn push(&mut self, kind: HostOpKind, action: HostFaultAction) {
        self.queues.entry(kind).or_default().push_back(action);
    }

    fn set_all(&mut self, kind: HostOpKind, action: HostFaultAction) {
        self.all.insert(kind, action);
    }

    fn clear_all(&mut self, kind: HostOpKind) {
        self.all.remove(&kind);
    }

    fn take(&mut self, kind: HostOpKind) -> Option<HostFaultAction> {
        if let Some(q) = self.queues.get_mut(&kind)
            && let Some(f) = q.pop_front()
        {
            return Some(f);
        }
        self.all.get(&kind).copied()
    }
}

struct State {
    committed: Option<ConfigEnvelope>,
    tentative: Option<ConfigEnvelope>,
    unflushed_committed: Option<ConfigEnvelope>,
    unflushed_tentative: Option<ConfigEnvelope>,
    unflushed_discard: bool,
    dead: bool,
    rng: ChaCha8Rng,
    faults: FaultPlan,
    fault_fires: HostFaultFires,
    op_counts: HostOpCounts,
}

impl State {
    fn take_fault(&mut self, kind: HostOpKind) -> Option<HostFaultAction> {
        let f = self.faults.take(kind);
        if let Some(a) = f {
            match a {
                HostFaultAction::ErrIo { transient: true } => self.fault_fires.transient_eio += 1,
                HostFaultAction::ErrIo { transient: false } => self.fault_fires.fatal_eio += 1,
                HostFaultAction::DelaySteps(_) => self.fault_fires.delay += 1,
            }
        }
        f
    }
}

/// Deterministic in-memory [`HostConfigStore`] for simulation and chaos tests.
#[derive(Clone)]
pub struct SimHostStore {
    state: Rc<RefCell<State>>,
}

impl SimHostStore {
    /// Create an empty host config store seeded with `rng` (`ChaCha8Rng`).
    pub fn new(rng: ChaCha8Rng) -> Self {
        Self {
            state: Rc::new(RefCell::new(State {
                committed: None,
                tentative: None,
                unflushed_committed: None,
                unflushed_tentative: None,
                unflushed_discard: false,
                dead: false,
                rng,
                faults: FaultPlan::default(),
                fault_fires: HostFaultFires::default(),
                op_counts: HostOpCounts::default(),
            })),
        }
    }

    /// Enqueue a one-shot fault for the next `kind` operation.
    pub fn push_fault(&self, kind: HostOpKind, action: HostFaultAction) {
        self.state.borrow_mut().faults.push(kind, action);
    }

    /// Arm a sticky fault for every `kind` operation (after any queued faults).
    pub fn set_fault_all(&self, kind: HostOpKind, action: HostFaultAction) {
        self.state.borrow_mut().faults.set_all(kind, action);
    }

    /// Remove the sticky fault for `kind`.
    pub fn clear_fault_all(&self, kind: HostOpKind) {
        self.state.borrow_mut().faults.clear_all(kind);
    }

    /// Clear all queued and sticky faults across all operation classes.
    pub fn clear_faults(&self) {
        let mut st = self.state.borrow_mut();
        st.faults.queues.clear();
        st.faults.all.clear();
    }

    /// Fault consumption counters.
    pub fn fault_fires(&self) -> HostFaultFires {
        self.state.borrow().fault_fires
    }

    /// Operation counters.
    pub fn op_counts(&self) -> HostOpCounts {
        self.state.borrow().op_counts
    }

    /// Mark the host store dead (all subsequent ops fail with `DevError::Dead`).
    pub fn kill(&self) {
        self.state.borrow_mut().dead = true;
    }

    /// Bring a killed host store back online (durable state preserved).
    pub fn revive(&self) {
        self.state.borrow_mut().dead = false;
    }

    /// True if currently killed.
    pub fn is_dead(&self) -> bool {
        self.state.borrow().dead
    }

    /// Seeded power cut: each unflushed staged transition independently
    /// survives to durable state or vanishes (50/50 from `ChaCha8Rng`), then
    /// all unflushed staging is cleared.
    pub fn power_cut(&self) {
        let mut st = self.state.borrow_mut();
        if let Some(t) = st.unflushed_tentative.take()
            && st.rng.random_bool(0.5)
        {
            st.tentative = Some(t);
        }
        if let Some(c) = st.unflushed_committed.take()
            && st.rng.random_bool(0.5)
        {
            st.committed = Some(c);
        }
        if st.unflushed_discard {
            st.unflushed_discard = false;
            if st.rng.random_bool(0.5) {
                st.tentative = None;
            }
        }
    }

    /// Deterministic power cut: if `keep_unflushed` is true, all staged writes
    /// become durable; otherwise all unflushed writes are dropped.
    pub fn power_cut_deterministic(&self, keep_unflushed: bool) {
        let mut st = self.state.borrow_mut();
        if let Some(t) = st.unflushed_tentative.take()
            && keep_unflushed
        {
            st.tentative = Some(t);
        }
        if let Some(c) = st.unflushed_committed.take()
            && keep_unflushed
        {
            st.committed = Some(c);
        }
        if st.unflushed_discard {
            st.unflushed_discard = false;
            if keep_unflushed {
                st.tentative = None;
            }
        }
    }

    /// Take an OS/VM snapshot of durable host state (`committed` and `tentative`).
    pub fn snapshot(&self) -> HostStoreSnapshot {
        let st = self.state.borrow();
        HostStoreSnapshot {
            committed: st.committed.clone(),
            tentative: st.tentative.clone(),
        }
    }

    /// Restore a previously taken OS/VM snapshot, discarding any unflushed
    /// staging (simulating VM snapshot rollback or stale boot image).
    pub fn restore(&self, snap: &HostStoreSnapshot) {
        let mut st = self.state.borrow_mut();
        st.committed = snap.committed.clone();
        st.tentative = snap.tentative.clone();
        st.unflushed_committed = None;
        st.unflushed_tentative = None;
        st.unflushed_discard = false;
    }

    /// Inspect durable committed envelope directly (zero op-count side effect).
    pub fn durable_committed(&self) -> Option<ConfigEnvelope> {
        self.state.borrow().committed.clone()
    }

    /// Inspect durable tentative envelope directly (zero op-count side effect).
    pub fn durable_tentative(&self) -> Option<ConfigEnvelope> {
        self.state.borrow().tentative.clone()
    }

    /// Backdoor mutation of durable committed envelope (for corruption /
    /// tamper / synthetic fork tests).
    pub fn set_durable_committed(&self, env: Option<ConfigEnvelope>) {
        let mut st = self.state.borrow_mut();
        st.committed = env;
        st.unflushed_committed = None;
    }

    /// Backdoor mutation of durable tentative envelope.
    pub fn set_durable_tentative(&self, env: Option<ConfigEnvelope>) {
        let mut st = self.state.borrow_mut();
        st.tentative = env;
        st.unflushed_tentative = None;
        st.unflushed_discard = false;
    }

    async fn pre_op(&self, kind: HostOpKind) -> Result<(), DevError> {
        let fault = {
            let mut st = self.state.borrow_mut();
            match kind {
                HostOpKind::ReadCommitted => st.op_counts.read_committed += 1,
                HostOpKind::ReadTentative => st.op_counts.read_tentative += 1,
                HostOpKind::WriteTentative => st.op_counts.write_tentative += 1,
                HostOpKind::Commit => st.op_counts.commit += 1,
                HostOpKind::DiscardTentative => st.op_counts.discard_tentative += 1,
            }
            if st.dead {
                return Err(DevError::Dead);
            }
            st.take_fault(kind)
        };
        match fault {
            Some(HostFaultAction::ErrIo { transient }) => {
                yield_now().await;
                Err(DevError::Io {
                    errno: EIO,
                    transient,
                })
            }
            Some(HostFaultAction::DelaySteps(n)) => {
                for _ in 0..n {
                    yield_now().await;
                }
                if self.state.borrow().dead {
                    return Err(DevError::Dead);
                }
                Ok(())
            }
            None => Ok(()),
        }
    }
}

impl HostConfigStore for SimHostStore {
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        self.pre_op(HostOpKind::ReadCommitted).await?;
        yield_now().await;
        let st = self.state.borrow();
        if st.dead {
            return Err(DevError::Dead);
        }
        Ok(st
            .unflushed_committed
            .clone()
            .or_else(|| st.committed.clone()))
    }

    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        self.pre_op(HostOpKind::ReadTentative).await?;
        yield_now().await;
        let st = self.state.borrow();
        if st.dead {
            return Err(DevError::Dead);
        }
        if st.unflushed_discard {
            return Ok(None);
        }
        Ok(st
            .unflushed_tentative
            .clone()
            .or_else(|| st.tentative.clone()))
    }

    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        self.pre_op(HostOpKind::WriteTentative).await?;
        // Stage into volatile temp file before fsync + rename.
        self.state.borrow_mut().unflushed_tentative = Some(env.clone());
        yield_now().await;
        {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            if let Some(staged) = st.unflushed_tentative.take() {
                st.tentative = Some(staged);
            }
            st.unflushed_discard = false;
        }
        yield_now().await;
        Ok(())
    }

    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        self.pre_op(HostOpKind::Commit).await?;
        // Step 1: stage config.tmp (before fsync + rename to config.json).
        self.state.borrow_mut().unflushed_committed = Some(env.clone());
        yield_now().await;
        // Step 2: atomic rename to durable config.json (config.tentative.json
        // may still exist if a crash lands right here!).
        {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            if let Some(staged) = st.unflushed_committed.take() {
                st.committed = Some(staged);
            }
            st.unflushed_discard = true;
        }
        yield_now().await;
        // Step 3: durable unlink of config.tentative.json.
        {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            st.tentative = None;
            st.unflushed_tentative = None;
            st.unflushed_discard = false;
        }
        yield_now().await;
        Ok(())
    }

    async fn discard_tentative(&self) -> Result<(), DevError> {
        self.pre_op(HostOpKind::DiscardTentative).await?;
        self.state.borrow_mut().unflushed_discard = true;
        yield_now().await;
        {
            let mut st = self.state.borrow_mut();
            if st.dead {
                return Err(DevError::Dead);
            }
            st.tentative = None;
            st.unflushed_tentative = None;
            st.unflushed_discard = false;
        }
        yield_now().await;
        Ok(())
    }
}
