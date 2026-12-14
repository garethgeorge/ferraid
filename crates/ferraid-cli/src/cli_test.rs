//! Development/test subcommands: throwaway ublk devices (`test-ramdisk`,
//! `test-passthrough`).

use anyhow::Result;

use crate::cli::{TestPassthroughAction, TestRamdiskAction};
use ferraid_engine::datapath::ublk::passthrough::{PassthroughConfig, PassthroughDevice};
use ferraid_engine::datapath::ublk::ramdisk::{RamdiskConfig, RamdiskDevice};

fn wait_for_stdin_then<F: FnOnce() -> Result<()>>(shutdown: F) -> Result<()> {
    eprintln!("press enter to shut down...");
    let mut buf = String::new();
    let _ = std::io::stdin().read_line(&mut buf);
    shutdown()
}

pub fn cmd_test_ramdisk(action: TestRamdiskAction) -> Result<()> {
    match action {
        TestRamdiskAction::Create { size_mb } => {
            let config = RamdiskConfig { size_mb };
            let dev = RamdiskDevice::create(&config)?;
            eprintln!(
                "ramdisk online: dev_id={} path={}",
                dev.dev_id(),
                dev.bdev_path().display()
            );
            wait_for_stdin_then(|| dev.shutdown())
        }
    }
}

pub fn cmd_test_passthrough(action: TestPassthroughAction) -> Result<()> {
    match action {
        TestPassthroughAction::Create {
            file,
            size_mb,
            buffered,
        } => {
            if !file.exists() {
                let f = std::fs::File::create(&file)?;
                f.set_len(size_mb << 20)?;
            }
            let mut config = PassthroughConfig::new(&file);
            config.direct_io = !buffered;
            let dev = PassthroughDevice::create(&config)?;
            eprintln!(
                "passthrough online: dev_id={} path={} backing={}",
                dev.dev_id(),
                dev.bdev_path().display(),
                file.display()
            );
            wait_for_stdin_then(|| dev.shutdown())
        }
    }
}
