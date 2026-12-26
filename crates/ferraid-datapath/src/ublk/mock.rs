//! Deterministic in-memory mock of Linux `ublk_drv` control state for
//! host-tier pool lifecycle testing and fuzzing without root or `/dev/ublk*`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;

use super::array_target::{
    SpawnedUblkVdev, UblkCtrlBackend, UblkVdevSpawnParams, logical_bs_shift_for_io_align,
};

/// Lifecycle state of a simulated kernel ublk device inside [`MockUblkKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockUblkDevState {
    Live,
    Quiesced,
    /// `kill_dev` has unblocked the device; awaiting Pass 2 `del_dev`.
    Killed,
}

/// Snapshot of one simulated kernel ublk device inside [`MockUblkKernel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockUblkDev {
    pub dev_id: i32,
    pub state: MockUblkDevState,
    pub size_bytes: u64,
    pub read_only: bool,
    pub io_align: u32,
    pub reattached: bool,
    pub user_recovery: bool,
}

#[derive(Debug, Default)]
struct MockUblkState {
    next_dev_id: i32,
    devices: BTreeMap<i32, MockUblkDev>,
    deleted_count: usize,
    user_recovery_unavailable: bool,
    fail_recover_dev_id: Option<i32>,
    fail_del_once: Option<(i32, i32)>,
}

/// Deterministic in-memory mock of Linux `ublk_drv` control state for
/// host-tier pool lifecycle testing and fuzzing without root or `/dev/ublk*`.
#[derive(Debug, Default)]
pub struct MockUblkKernel {
    inner: Mutex<MockUblkState>,
}

impl MockUblkKernel {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Simulate `SIGKILL` of the worker serving this pool: every `Live`
    /// user-recovery vdev transitions to `Quiesced` (leaving runtime files and
    /// symlinks on disk untouched); non-recovery vdevs are dropped by the
    /// kernel.
    pub fn sigkill_pool(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut to_remove = Vec::new();
        for (&id, dev) in st.devices.iter_mut() {
            if dev.state == MockUblkDevState::Live {
                if dev.user_recovery {
                    dev.state = MockUblkDevState::Quiesced;
                } else {
                    to_remove.push(id);
                }
            }
        }
        for id in to_remove {
            st.devices.remove(&id);
            st.deleted_count += 1;
        }
    }

    /// Fault injection: remove a single `Quiesced` device out-of-band (leaving
    /// `ublk.json` stale/partial on disk).
    pub fn drop_quiesced_device(&self, dev_id: i32) -> bool {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .devices
            .get(&dev_id)
            .is_some_and(|d| d.state == MockUblkDevState::Quiesced)
        {
            st.devices.remove(&dev_id);
            true
        } else {
            false
        }
    }

    /// Fault injection: cause the next `UBLK_DEV_F_RECOVER_DEV` attempt on
    /// `dev_id` to fail without transitioning the device out of `Quiesced`.
    pub fn inject_fail_recover_for(&self, dev_id: i32) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.fail_recover_dev_id = Some(dev_id);
    }

    /// Fault injection: cause the next `del_dev(dev_id)` call to fail once
    /// with negative `errno` (e.g. `-libc::EBUSY` or `-libc::EPERM`).
    pub fn inject_fail_del_once(&self, dev_id: i32, neg_errno: i32) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.fail_del_once = Some((dev_id, neg_errno));
    }

    /// Fault injection: simulate an older kernel lacking `UBLK_F_USER_RECOVERY`.
    pub fn set_user_recovery_unavailable(&self, unavailable: bool) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.user_recovery_unavailable = unavailable;
    }

    pub fn get(&self, dev_id: i32) -> Option<MockUblkDev> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .get(&dev_id)
            .cloned()
    }

    pub fn devices(&self) -> Vec<MockUblkDev> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .cloned()
            .collect()
    }

    pub fn live_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .filter(|d| d.state == MockUblkDevState::Live)
            .count()
    }

    pub fn quiesced_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .filter(|d| d.state == MockUblkDevState::Quiesced)
            .count()
    }

    pub fn total_device_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .len()
    }

    pub fn deleted_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deleted_count
    }
}

impl UblkCtrlBackend for MockUblkKernel {
    fn read_dev_state_and_params(
        &self,
        dev_id: i32,
    ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dev = st
            .devices
            .get(&dev_id)
            .ok_or_else(|| format!("mock ublk {dev_id} not found (ENODEV)"))?;
        let state = match dev.state {
            MockUblkDevState::Live => libublk::sys::UBLK_S_DEV_LIVE as u16,
            MockUblkDevState::Quiesced => libublk::sys::UBLK_S_DEV_QUIESCED as u16,
            MockUblkDevState::Killed => libublk::sys::UBLK_S_DEV_DEAD as u16,
        };
        let lbs_shift = logical_bs_shift_for_io_align(dev.io_align);
        let pbs_shift = lbs_shift.max(12);
        let extra_attrs = if dev.read_only {
            libublk::sys::UBLK_ATTR_READ_ONLY
        } else {
            0
        };
        let params = super::basic_ublk_params(
            dev.size_bytes,
            524_288,
            lbs_shift,
            pbs_shift,
            pbs_shift,
            extra_attrs,
        );
        Ok((state, params))
    }

    fn spawn_vdev(
        &self,
        params: UblkVdevSpawnParams,
        on_pre_start: Box<dyn FnOnce(i32) + Send>,
    ) -> Result<SpawnedUblkVdev> {
        if let Some(dev_id) = params.recover_dev_id {
            {
                let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if st.fail_recover_dev_id == Some(dev_id) {
                    st.fail_recover_dev_id = None;
                    anyhow::bail!("injected UBLK_DEV_F_RECOVER_DEV failure for ublk {dev_id}");
                }
                let dev = st
                    .devices
                    .get(&dev_id)
                    .ok_or_else(|| anyhow::anyhow!("mock ublk {dev_id} not found for recovery"))?;
                anyhow::ensure!(
                    dev.state == MockUblkDevState::Quiesced,
                    "mock ublk {dev_id} is not quiesced ({:?})",
                    dev.state
                );
            }
            on_pre_start(dev_id);
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let dev = st
                .devices
                .get_mut(&dev_id)
                .ok_or_else(|| anyhow::anyhow!("mock ublk {dev_id} vanished during recovery"))?;
            dev.state = MockUblkDevState::Live;
            dev.reattached = true;
            return Ok(SpawnedUblkVdev {
                dev_id,
                user_recovery_unavailable: false,
                thread: None,
            });
        }

        let (dev_id, unavail) = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let id = st.next_dev_id;
            st.next_dev_id += 1;
            (id, st.user_recovery_unavailable)
        };
        if !unavail {
            on_pre_start(dev_id);
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.devices.insert(
            dev_id,
            MockUblkDev {
                dev_id,
                state: MockUblkDevState::Live,
                size_bytes: params.size_bytes,
                read_only: params.read_only,
                io_align: params.io_align,
                reattached: false,
                user_recovery: !unavail,
            },
        );
        Ok(SpawnedUblkVdev {
            dev_id,
            user_recovery_unavailable: unavail,
            thread: None,
        })
    }

    fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dev) = st.devices.get_mut(&dev_id) else {
            return Err(libublk::UblkError::UringIOError(-libc::ENODEV));
        };
        // Mirrors `spawn_ublk_device`: clean kill of a live fresh (`ADD_DEV`)
        // device unwinds `run_target` and deletes the device before the queue
        // thread joins; quiesced or `RECOVER_DEV` devices stay until Pass 2
        // `del_dev`.
        if dev.state == MockUblkDevState::Live && !dev.reattached {
            st.devices.remove(&dev_id);
            st.deleted_count += 1;
        } else {
            dev.state = MockUblkDevState::Killed;
        }
        Ok(())
    }

    fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((target, neg_errno)) = st.fail_del_once
            && target == dev_id
        {
            st.fail_del_once = None;
            return Err(libublk::UblkError::UringIOError(neg_errno));
        }
        if st.devices.remove(&dev_id).is_some() {
            st.deleted_count += 1;
            Ok(())
        } else {
            Err(libublk::UblkError::UringIOError(-libc::ENODEV))
        }
    }
}
