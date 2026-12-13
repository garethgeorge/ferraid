//! Thin CLI adapter bridging `ferraid serve` and `ferraid up` to
//! [`crate::pool_service::PoolService`].

use std::path::PathBuf;

use anyhow::Result;
use ferraid_common::array::OffArrayIntentErrorPolicy;

use crate::pool_service::{self, PoolService, PoolServiceConfig};

/// Arguments parsed by `ferraid serve` / `ferraid up`.
pub struct ServeCmdArgs {
    pub pool: String,
    pub run_dir: Option<PathBuf>,
    pub host_config_dir: Option<PathBuf>,
    pub by_ferraid_dir: Option<PathBuf>,
    pub devices: Vec<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub allow_grown: bool,
    pub accept_fs_change: bool,
    pub allow_cloned_disk: bool,
    pub clean_flag_only: bool,
    pub config_mirror_on_data: Option<PathBuf>,
    pub offarray_policy: OffArrayIntentErrorPolicy,
}

impl From<ServeCmdArgs> for PoolServiceConfig {
    fn from(a: ServeCmdArgs) -> Self {
        PoolServiceConfig {
            pool: a.pool,
            run_dir: a.run_dir,
            host_config_dir: a.host_config_dir,
            by_ferraid_dir: a.by_ferraid_dir,
            devices: a.devices,
            scan_dir: a.scan_dir,
            meta_dir: a.meta_dir,
            allow_degraded: a.allow_degraded,
            read_only: a.read_only,
            allow_grown: a.allow_grown,
            accept_fs_change: a.accept_fs_change,
            allow_cloned_disk: a.allow_cloned_disk,
            clean_flag_only: a.clean_flag_only,
            config_mirror_on_data: a.config_mirror_on_data,
            offarray_policy: a.offarray_policy,
        }
    }
}

/// `ferraid serve <pool>`: systemd template unit (`ferraid@.service`) worker.
pub fn cmd_serve(args: ServeCmdArgs) -> Result<()> {
    PoolService::run(args.into())
}

/// `ferraid up <pool>`: starts `ferraid@<guid>.service` or runs in-process with
/// `--foreground`.
pub fn cmd_up(args: ServeCmdArgs, foreground: bool) -> Result<()> {
    pool_service::cmd_up(args.into(), foreground)
}
