//! Spike: standalone reactor thread with its own io_uring, woken by an
//! eventfd doorbell, serving file IO requests from other threads via a
//! mailbox. Proves the architecture the array coordinator (M6) builds on:
//! a non-ublk thread can own a second ring for parity/SSD IO while ublk
//! queue threads run libublk's per-queue rings, and cross-thread wakeup
//! works without polling.
//!
//! Kept deliberately synchronous-reactor style — the async orchestration
//! layer lands with the real coordinator.

use anyhow::{Context, Result};
use io_uring::{IoUring, opcode, types};
use std::collections::VecDeque;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

const DOORBELL_USER_DATA: u64 = u64::MAX;
const RING_DEPTH: u32 = 256;

pub enum Request {
    Write {
        off: u64,
        data: Vec<u8>,
        done: mpsc::Sender<i32>,
    },
    Read {
        off: u64,
        len: u32,
        done: mpsc::Sender<(i32, Vec<u8>)>,
    },
    Shutdown,
}

/// In-flight op: owns its buffer so the address stays stable until the CQE.
enum Pending {
    Write {
        // Never read — held purely to keep the buffer alive for the kernel.
        #[allow(dead_code)]
        data: Vec<u8>,
        done: mpsc::Sender<i32>,
    },
    Read {
        data: Vec<u8>,
        done: mpsc::Sender<(i32, Vec<u8>)>,
    },
}

pub struct CoordinatorHandle {
    mailbox: Arc<Mutex<VecDeque<Request>>>,
    doorbell_fd: i32,
}

impl CoordinatorHandle {
    pub fn send(&self, req: Request) {
        self.mailbox.lock().unwrap().push_back(req);
        self.ring_doorbell();
    }

    fn ring_doorbell(&self) {
        let one: u64 = 1;
        // Safety: writing 8 bytes to an eventfd we own; counter add never blocks
        // in practice (u64::MAX-1 headroom).
        let rc = unsafe {
            libc::write(
                self.doorbell_fd,
                &one as *const u64 as *const libc::c_void,
                8,
            )
        };
        debug_assert_eq!(rc, 8);
    }
}

struct Reactor {
    ring: IoUring,
    backing_fd: i32,
    doorbell_fd: i32,
    doorbell_buf: Box<u64>,
    mailbox: Arc<Mutex<VecDeque<Request>>>,
    // Slot-indexed in-flight table; user_data = slot index.
    inflight: Vec<Option<Pending>>,
    free_slots: Vec<usize>,
    // Requests waiting for a free slot (backpressure queue).
    deferred: VecDeque<Request>,
    shutting_down: bool,
}

impl Reactor {
    fn arm_doorbell(&mut self) -> Result<()> {
        let buf = &mut *self.doorbell_buf as *mut u64 as *mut u8;
        let sqe = opcode::Read::new(types::Fd(self.doorbell_fd), buf, 8)
            .build()
            .user_data(DOORBELL_USER_DATA);
        self.push_sqe(sqe)
    }

    fn push_sqe(&mut self, sqe: io_uring::squeue::Entry) -> Result<()> {
        // Safety: buffers referenced by the SQE are owned by `inflight` (or
        // `doorbell_buf`) and outlive the operation.
        unsafe {
            if self.ring.submission().push(&sqe).is_err() {
                self.ring.submit().context("submit to make room")?;
                self.ring
                    .submission()
                    .push(&sqe)
                    .map_err(|_| anyhow::anyhow!("submission queue full after submit"))?;
            }
        }
        Ok(())
    }

    /// Submit deferred requests while in-flight slots are available.
    /// Backpressure: requests beyond the slot table wait in `deferred` and
    /// drain as completions free slots.
    fn pump(&mut self) -> Result<()> {
        while !self.deferred.is_empty() && !self.free_slots.is_empty() {
            let req = self.deferred.pop_front().unwrap();
            let slot = self.free_slots.pop().unwrap();
            match req {
                Request::Write { off, data, done } => {
                    let sqe = opcode::Write::new(
                        types::Fd(self.backing_fd),
                        data.as_ptr(),
                        data.len() as u32,
                    )
                    .offset(off)
                    .build()
                    .user_data(slot as u64);
                    self.inflight[slot] = Some(Pending::Write { data, done });
                    self.push_sqe(sqe)?;
                }
                Request::Read { off, len, done } => {
                    let mut data = vec![0u8; len as usize];
                    let sqe = opcode::Read::new(types::Fd(self.backing_fd), data.as_mut_ptr(), len)
                        .offset(off)
                        .build()
                        .user_data(slot as u64);
                    self.inflight[slot] = Some(Pending::Read { data, done });
                    self.push_sqe(sqe)?;
                }
                Request::Shutdown => unreachable!("shutdown never deferred"),
            }
        }
        Ok(())
    }

    fn inflight_count(&self) -> usize {
        self.inflight.len() - self.free_slots.len()
    }

    fn run(&mut self) -> Result<()> {
        self.arm_doorbell()?;

        loop {
            self.ring.submit_and_wait(1).context("submit_and_wait")?;

            let cqes: Vec<(u64, i32)> = self
                .ring
                .completion()
                .map(|cqe| (cqe.user_data(), cqe.result()))
                .collect();

            for (user_data, res) in cqes {
                if user_data == DOORBELL_USER_DATA {
                    anyhow::ensure!(res == 8, "doorbell read failed: {}", res);
                    let drained: Vec<Request> =
                        { self.mailbox.lock().unwrap().drain(..).collect() };
                    for req in drained {
                        match req {
                            Request::Shutdown => self.shutting_down = true,
                            other => self.deferred.push_back(other),
                        }
                    }
                    if !self.shutting_down {
                        self.arm_doorbell()?;
                    }
                } else {
                    let slot = user_data as usize;
                    match self.inflight[slot].take().expect("pending op for cqe") {
                        Pending::Write { done, .. } => {
                            let _ = done.send(res);
                        }
                        Pending::Read { data, done } => {
                            let _ = done.send((res, data));
                        }
                    }
                    self.free_slots.push(slot);
                }
            }

            self.pump()?;

            if self.shutting_down && self.inflight_count() == 0 && self.deferred.is_empty() {
                return Ok(());
            }
        }
    }
}

/// Spawn the reactor on its own thread against `backing`.
fn spawn_reactor(
    backing_fd: i32,
) -> Result<(CoordinatorHandle, std::thread::JoinHandle<Result<()>>)> {
    // Safety: creating a fresh eventfd; checked below.
    let doorbell_fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
    anyhow::ensure!(doorbell_fd >= 0, "eventfd failed");

    let mailbox = Arc::new(Mutex::new(VecDeque::new()));
    let handle = CoordinatorHandle {
        mailbox: mailbox.clone(),
        doorbell_fd,
    };

    let thread = std::thread::spawn(move || -> Result<()> {
        let ring = IoUring::new(RING_DEPTH).context("create coordinator ring")?;
        let depth = RING_DEPTH as usize;
        let mut reactor = Reactor {
            ring,
            backing_fd,
            doorbell_fd,
            doorbell_buf: Box::new(0),
            mailbox,
            inflight: (0..depth).map(|_| None).collect(),
            free_slots: (0..depth).collect(),
            deferred: VecDeque::new(),
            shutting_down: false,
        };
        reactor.run()
    });

    Ok((handle, thread))
}

fn pattern(i: usize, len: usize) -> Vec<u8> {
    (0..len).map(|j| ((i * 31 + j * 7) & 0xff) as u8).collect()
}

pub struct SpikeStats {
    pub writes: usize,
    pub reads: usize,
    pub verified: usize,
}

/// Run the spike end to end: write `n` distinct 4 KiB blocks through the
/// coordinator, read them back, verify contents.
pub fn run_spike(backing_path: &Path, n: usize) -> Result<SpikeStats> {
    const BLOCK: usize = 4096;

    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(backing_path)
        .with_context(|| format!("open {}", backing_path.display()))?;
    file.set_len((n as u64 + 1) * BLOCK as u64)?;

    let (handle, thread) = spawn_reactor(file.as_raw_fd())?;

    // Phase 1: concurrent writes.
    let (wtx, wrx) = mpsc::channel();
    for i in 0..n {
        handle.send(Request::Write {
            off: (i * BLOCK) as u64,
            data: pattern(i, BLOCK),
            done: wtx.clone(),
        });
    }
    drop(wtx);
    let mut writes = 0;
    for res in wrx.iter() {
        anyhow::ensure!(res == BLOCK as i32, "write failed: {}", res);
        writes += 1;
    }

    // Phase 2: concurrent reads + verify.
    let (rtx, rrx) = mpsc::channel();
    for i in 0..n {
        handle.send(Request::Read {
            off: (i * BLOCK) as u64,
            len: BLOCK as u32,
            done: rtx.clone(),
        });
    }
    drop(rtx);
    let mut reads = 0;
    let mut verified = 0;
    for (res, data) in rrx.iter() {
        anyhow::ensure!(res == BLOCK as i32, "read failed: {}", res);
        reads += 1;
        // Recover the block index from the pattern's first bytes.
        let i = (0..n).find(|&i| data == pattern(i, BLOCK));
        anyhow::ensure!(i.is_some(), "read data matches no written pattern");
        verified += 1;
    }

    handle.send(Request::Shutdown);
    thread
        .join()
        .map_err(|_| anyhow::anyhow!("reactor thread panicked"))?
        .context("reactor error")?;

    Ok(SpikeStats {
        writes,
        reads,
        verified,
    })
}
