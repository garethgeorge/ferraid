#!/usr/bin/env python3
"""End-to-end ramdisk (null_blk) filesystem benchmark & perf profiler for ferraid.

Intended to run as root inside the ephemeral NixOS KVM VM (invoked via
`nix/run-bench-ramdisk.sh` or `just bench-ramdisk`), with `FERRAID_BIN` pointing
to the release binary built with debug symbols and frame pointers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

CONFIGFS_ROOT = Path("/sys/kernel/config")
NULLB_CONFIGFS = CONFIGFS_ROOT / "nullb"
MOUNT_ROOT = Path("/mnt/ferraid-bench")
DEFAULT_TOPOLOGIES = "raw,1d1p,2d1p,4d1p,4d2p,4d3p,8d2p,4d2p-degraded"
DEFAULT_WORKLOADS = (
    "seq_read_1m,seq_write_1m,rand_read_4k,rand_write_4k,"
    "multi_seq_read_256k,multi_seq_write_256k,multi_rand_rw_64k,fs_buffered_sync"
)
CLK_TCK = os.sysconf("SC_CLK_TCK")


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        timeout=timeout,
    )


def ensure_nullb_ready() -> None:
    if not NULLB_CONFIGFS.exists():
        run_cmd(["modprobe", "null_blk", "nr_devices=0"])
    if not (CONFIGFS_ROOT / "nullb").exists():
        CONFIGFS_ROOT.mkdir(parents=True, exist_ok=True)
        run_cmd(["mount", "-t", "configfs", "none", str(CONFIGFS_ROOT)], check=False)
    if not NULLB_CONFIGFS.exists():
        raise RuntimeError(f"null_blk configfs directory missing at {NULLB_CONFIGFS}")


def create_nullb(name: str, size_mb: int, blocksize: int = 4096) -> Path:
    dev_dir = NULLB_CONFIGFS / name
    if dev_dir.exists():
        destroy_nullb(name)
    dev_dir.mkdir()
    try:
        (dev_dir / "blocksize").write_text(f"{blocksize}\n")
        (dev_dir / "size").write_text(f"{size_mb}\n")
        (dev_dir / "memory_backed").write_text("1\n")
        (dev_dir / "irqmode").write_text("0\n")
        (dev_dir / "completion_nsec").write_text("0\n")
        (dev_dir / "power").write_text("1\n")
        index = (dev_dir / "index").read_text().strip()
        candidates = (Path(f"/dev/{name}"), Path(f"/dev/nullb{index}"))
        deadline = time.monotonic() + 10.0
        while True:
            for cand in candidates:
                if cand.exists():
                    return cand
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"timed out waiting for null_blk device node ({', '.join(str(c) for c in candidates)})"
                )
            time.sleep(0.05)
    except Exception:
        destroy_nullb(name)
        raise


def destroy_nullb(name: str) -> None:
    dev_dir = NULLB_CONFIGFS / name
    if not dev_dir.exists():
        return
    last_err: Exception | None = None
    for _ in range(20):
        try:
            power_file = dev_dir / "power"
            if power_file.exists():
                power_file.write_text("0\n")
            dev_dir.rmdir()
            return
        except OSError as exc:
            last_err = exc
            time.sleep(0.1)
    if last_err is not None:
        print(f"warn: failed to remove null_blk {name}: {last_err}", file=sys.stderr)


def parse_topology(spec: str) -> tuple[str, int, int, bool]:
    spec = spec.strip()
    if spec == "raw":
        return (spec, 1, 0, False)
    m = re.fullmatch(r"(\d+)d(\d+)p(-degraded)?", spec)
    if not m:
        raise ValueError(f"invalid topology '{spec}' (expected raw or NdMp[-degraded])")
    n_data = int(m.group(1))
    n_parity = int(m.group(2))
    degraded = bool(m.group(3))
    if n_data < 1 or n_parity < 1:
        raise ValueError(f"topology '{spec}' requires >= 1 data and >= 1 parity disk")
    if degraded and n_parity < 1:
        raise ValueError(f"degraded topology '{spec}' requires >= 1 parity disk")
    return (spec, n_data, n_parity, degraded)


def mkfs_and_mount(dev: Path, mnt: Path, fs_type: str) -> None:
    mnt.mkdir(parents=True, exist_ok=True)
    if fs_type == "xfs":
        run_cmd(["mkfs.xfs", "-f", "-q", str(dev)])
    elif fs_type == "ext4":
        run_cmd(["mkfs.ext4", "-F", "-q", str(dev)])
    else:
        raise ValueError(f"unsupported fs type '{fs_type}'")
    run_cmd(["mount", str(dev), str(mnt)])


def unmount_all(mounts: list[Path]) -> None:
    for mnt in reversed(mounts):
        if not mnt.exists():
            continue
        for attempt in range(20):
            res = run_cmd(["umount", str(mnt)], check=False)
            if res.returncode == 0 or "not mounted" in (res.stderr or ""):
                break
            time.sleep(0.15)
        else:
            run_cmd(["umount", "-l", str(mnt)], check=False)


def read_thread_cpu(pid: int) -> dict[str, int]:
    """Return {thread_comm: utime+stime ticks} for all threads of `pid`."""
    totals: dict[str, int] = {}
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.exists():
        return totals
    for tid_dir in task_dir.iterdir():
        stat_path = tid_dir / "stat"
        try:
            raw = stat_path.read_text()
            rparen = raw.rfind(")")
            lparen = raw.find("(")
            if lparen < 0 or rparen < 0:
                continue
            comm = raw[lparen + 1 : rparen]
            fields = raw[rparen + 2 :].split()
            utime = int(fields[11])
            stime = int(fields[12])
            totals[comm] = totals.get(comm, 0) + utime + stime
        except (OSError, IndexError, ValueError):
            continue
    return totals


def diff_thread_cpu_pct(
    before: dict[str, int], after: dict[str, int], wall_s: float
) -> dict[str, float]:
    if wall_s <= 0:
        return {}
    out: dict[str, float] = {}
    for comm, after_ticks in sorted(after.items()):
        delta = max(0, after_ticks - before.get(comm, 0))
        if delta > 0 or comm.startswith("ferraid-"):
            out[comm] = round(100.0 * (delta / CLK_TCK) / wall_s, 1)
    return out


def probe_perf_event() -> str | None:
    if shutil.which("perf") is None:
        return None
    with tempfile.TemporaryDirectory(prefix="perf-probe-") as tmp:
        probe_data = Path(tmp) / "probe.data"
        busy = [
            sys.executable,
            "-c",
            "import time; t=time.monotonic()+0.35; s=0\nwhile time.monotonic()<t: s+=1",
        ]
        for event in ("cycles", "cpu-clock"):
            if probe_data.exists():
                probe_data.unlink()
            res = run_cmd(
                ["perf", "record", "-F", "999", "-e", event, "-o", str(probe_data), "--", *busy],
                check=False,
            )
            if res.returncode != 0 or not probe_data.exists() or probe_data.stat().st_size == 0:
                continue
            rep = run_cmd(["perf", "report", "--stdio", "-i", str(probe_data), "--no-children"], check=False)
            m = re.search(r"# Samples:\s*(\d+)", rep.stdout or "")
            if m and int(m.group(1)) > 0:
                return event
    return None


def ferraid_status_json(
    ferraid_bin: str, run_dir: Path, host_dir: Path
) -> tuple[int, dict[str, Any] | None]:
    res = run_cmd(
        [
            ferraid_bin,
            "--run-dir",
            str(run_dir),
            "--host-config-dir",
            str(host_dir),
            "status",
            "bench",
            "--json",
        ],
        check=False,
    )
    if not res.stdout.strip():
        return (res.returncode, None)
    try:
        return (res.returncode, json.loads(res.stdout))
    except json.JSONDecodeError:
        return (res.returncode, None)


def wait_for_pool_state(
    ferraid_bin: str,
    run_dir: Path,
    host_dir: Path,
    daemon: subprocess.Popen[str],
    want_state: str,
    want_vdevs: int,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_info: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        if daemon.poll() is not None:
            raise RuntimeError(
                f"ferraid daemon exited prematurely with rc={daemon.returncode}"
            )
        rc, payload = ferraid_status_json(ferraid_bin, run_dir, host_dir)
        last_info = payload
        if rc in (0, 2) and isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict):
                status = data.get("status")
                vdevs = data.get("vdevs") or []
                if (
                    isinstance(status, dict)
                    and status.get("state") == want_state
                    and len(vdevs) == want_vdevs
                ):
                    return data
        time.sleep(0.1)
    raise RuntimeError(
        f"timed out waiting for pool state={want_state} vdevs={want_vdevs}; last={last_info}"
    )


def preallocate_file(path: Path, size_mb: int) -> None:
    cmd = [
        "fio",
        "--name=prealloc",
        f"--filename={path}",
        "--rw=write",
        "--bs=1m",
        "--direct=1",
        "--ioengine=psync",
        f"--size={size_mb}M",
        "--output-format=json",
    ]
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"prealloc fio failed for {path}: rc={res.returncode}\n{res.stderr}\n{res.stdout}"
        )


def build_fio_cmd(
    workload: str,
    mounts: list[Path],
    file_mb: int,
    runtime: int,
    ramp: int,
    seed: int,
    json_out: Path,
) -> list[str]:
    base = [
        "fio",
        "--group_reporting",
        "--time_based",
        f"--ramp_time={ramp}",
        f"--runtime={runtime}",
        f"--size={file_mb}M",
        "--output-format=json",
        f"--output={json_out}",
        "--randrepeat=1",
        f"--randseed={seed}",
        "--norandommap=1",
    ]

    if workload == "seq_read_1m":
        return base + [
            "--name=job0",
            f"--filename={mounts[0] / 'bench.dat'}",
            "--rw=read",
            "--bs=1m",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=32",
        ]
    if workload == "seq_write_1m":
        return base + [
            "--name=job0",
            f"--filename={mounts[0] / 'bench.dat'}",
            "--rw=write",
            "--bs=1m",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=32",
        ]
    if workload == "rand_read_4k":
        return base + [
            "--name=job0",
            f"--filename={mounts[0] / 'bench.dat'}",
            "--rw=randread",
            "--bs=4k",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=32",
        ]
    if workload == "rand_write_4k":
        return base + [
            "--name=job0",
            f"--filename={mounts[0] / 'bench.dat'}",
            "--rw=randwrite",
            "--bs=4k",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=32",
        ]
    if workload == "multi_seq_read_256k":
        cmd = base + [
            "--rw=read",
            "--bs=256k",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=16",
        ]
        for i, mnt in enumerate(mounts):
            cmd += [f"--name=v{i}", f"--filename={mnt / 'bench.dat'}"]
        return cmd
    if workload == "multi_seq_write_256k":
        cmd = base + [
            "--rw=write",
            "--bs=256k",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=16",
        ]
        for i, mnt in enumerate(mounts):
            cmd += [f"--name=v{i}", f"--filename={mnt / 'bench.dat'}"]
        return cmd
    if workload == "multi_rand_rw_64k":
        cmd = base + [
            "--rw=randrw",
            "--rwmixread=70",
            "--bs=64k",
            "--direct=1",
            "--ioengine=io_uring",
            "--iodepth=16",
        ]
        for i, mnt in enumerate(mounts):
            cmd += [f"--name=v{i}", f"--filename={mnt / 'bench.dat'}"]
        return cmd
    if workload == "fs_buffered_sync":
        return base + [
            "--name=job0",
            f"--filename={mounts[0] / 'bench.dat'}",
            "--rw=write",
            "--bs=64k",
            "--direct=0",
            "--ioengine=psync",
            "--fsync=64",
        ]
    raise ValueError(f"unknown workload '{workload}'")


def extract_fio_metrics(fio_json: dict[str, Any]) -> dict[str, Any]:
    job = fio_json["jobs"][0]
    read = job["read"]
    write = job["write"]

    def pct(op: dict[str, Any], key: str) -> float:
        clat = op.get("clat_ns") or {}
        percentile = clat.get("percentile") or {}
        val = percentile.get(key)
        return round(val / 1000.0, 1) if val is not None else 0.0

    read_mib = round(read.get("bw_bytes", 0) / (1024 * 1024), 2)
    write_mib = round(write.get("bw_bytes", 0) / (1024 * 1024), 2)
    read_iops = round(read.get("iops", 0.0), 1)
    write_iops = round(write.get("iops", 0.0), 1)

    return {
        "read_mib_s": read_mib,
        "write_mib_s": write_mib,
        "total_mib_s": round(read_mib + write_mib, 2),
        "read_iops": read_iops,
        "write_iops": write_iops,
        "total_iops": round(read_iops + write_iops, 1),
        "read_p50_us": pct(read, "50.000000"),
        "read_p99_us": pct(read, "99.000000"),
        "write_p50_us": pct(write, "50.000000"),
        "write_p99_us": pct(write, "99.000000"),
        "usr_cpu_pct": round(job.get("usr_cpu", 0.0), 1),
        "sys_cpu_pct": round(job.get("sys_cpu", 0.0), 1),
    }


def generate_perf_reports(perf_data: Path, base_out: Path, keep_data: bool) -> dict[str, str]:
    reports = {
        "self": Path(f"{base_out}.self.txt"),
        "tree": Path(f"{base_out}.tree.txt"),
        "threads": Path(f"{base_out}.threads.txt"),
    }
    cmds = {
        "self": [
            "perf",
            "report",
            "--stdio",
            "-i",
            str(perf_data),
            "--no-children",
            "-g",
            "none",
            "--sort=comm,dso,symbol",
            "--percent-limit=0.5",
        ],
        "tree": [
            "perf",
            "report",
            "--stdio",
            "-i",
            str(perf_data),
            "--children",
            "--call-graph=fractal,2.0,8,callee",
            "--percent-limit=2.0",
        ],
        "threads": [
            "perf",
            "report",
            "--stdio",
            "-i",
            str(perf_data),
            "--no-children",
            "-g",
            "none",
            "--sort=comm",
            "--percent-limit=0.1",
        ],
    }
    out_paths: dict[str, str] = {}
    for kind, cmd in cmds.items():
        res = run_cmd(cmd, check=False)
        text = res.stdout if res.returncode == 0 else f"perf report failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}"
        reports[kind].write_text(text)
        out_paths[kind] = str(reports[kind])
    if keep_data and perf_data.exists():
        dst = Path(f"{base_out}.perf.data")
        shutil.copy2(perf_data, dst)
    if perf_data.exists():
        perf_data.unlink()
    return out_paths


def extract_stats(st_payload: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(st_payload, dict):
        return {}
    data = st_payload.get("data")
    if not isinstance(data, dict):
        return {}
    status = data.get("status")
    if not isinstance(status, dict):
        return {}
    stats = status.get("stats")
    return stats if isinstance(stats, dict) else {}


def run_workload(
    *,
    workload: str,
    mounts: list[Path],
    file_mb: int,
    runtime: int,
    ramp: int,
    seed: int,
    topo: str,
    tag: str,
    ferraid_bin: str,
    run_dir: Path | None,
    host_dir: Path | None,
    daemon_pid: int | None,
    perf_event: str | None,
    profile_system: bool,
    profiles_dir: Path,
    keep_perf_data: bool,
    expected_failed: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fio-out-") as fio_tmp:
        json_out = Path(fio_tmp) / "fio.json"
        cmd = build_fio_cmd(workload, mounts, file_mb, runtime, ramp, seed, json_out)

        stats_before: dict[str, Any] = {}
        if daemon_pid is not None and run_dir is not None and host_dir is not None:
            _, st_payload = ferraid_status_json(ferraid_bin, run_dir, host_dir)
            stats_before = extract_stats(st_payload)

        fio_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Wait through ramp_time before capturing steady-state CPU% and perf samples.
        if ramp > 0:
            deadline = time.monotonic() + ramp
            while time.monotonic() < deadline and fio_proc.poll() is None:
                time.sleep(0.1)

        cpu_before = read_thread_cpu(daemon_pid) if daemon_pid is not None else {}
        t0 = time.monotonic()

        perf_proc: subprocess.Popen[str] | None = None
        perf_data: Path | None = None
        perf_base: Path | None = None
        perf_sys_proc: subprocess.Popen[str] | None = None
        perf_sys_data: Path | None = None
        perf_sys_base: Path | None = None

        if daemon_pid is not None and perf_event is not None and fio_proc.poll() is None:
            profiles_dir.mkdir(parents=True, exist_ok=True)
            perf_base = profiles_dir / f"{tag}_{topo}_{workload}"
            perf_data = Path(fio_tmp) / f"{tag}_{topo}_{workload}.perf.data"
            perf_proc = subprocess.Popen(
                [
                    "perf",
                    "record",
                    "-F",
                    "999",
                    "-e",
                    perf_event,
                    "-g",
                    "--call-graph",
                    "fp",
                    "-p",
                    str(daemon_pid),
                    "-o",
                    str(perf_data),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if profile_system:
                perf_sys_base = profiles_dir / f"{tag}_{topo}_{workload}_sys"
                perf_sys_data = Path(fio_tmp) / f"{tag}_{topo}_{workload}_sys.perf.data"
                perf_sys_proc = subprocess.Popen(
                    [
                        "perf",
                        "record",
                        "-F",
                        "999",
                        "-e",
                        perf_event,
                        "-g",
                        "--call-graph",
                        "fp",
                        "-a",
                        "-o",
                        str(perf_sys_data),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

        fio_stdout, fio_stderr = fio_proc.communicate(timeout=max(120, runtime * 10 + 60))
        wall_s = time.monotonic() - t0
        cpu_after = read_thread_cpu(daemon_pid) if daemon_pid is not None else {}

        perf_reports: dict[str, str] = {}
        perf_sys_reports: dict[str, str] = {}
        for p_proc, p_data, p_base, target in (
            (perf_proc, perf_data, perf_base, perf_reports),
            (perf_sys_proc, perf_sys_data, perf_sys_base, perf_sys_reports),
        ):
            if p_proc is not None and p_data is not None and p_base is not None:
                if p_proc.poll() is None:
                    p_proc.send_signal(signal.SIGINT)
                try:
                    _p_out, p_err = p_proc.communicate(timeout=60)
                except subprocess.TimeoutExpired:
                    p_proc.kill()
                    _p_out, p_err = p_proc.communicate()
                if p_err:
                    print(f"  [perf {p_base.name}] {p_err.strip()}", flush=True)
                if p_data.exists() and p_data.stat().st_size > 0:
                    target.update(generate_perf_reports(p_data, p_base, keep_perf_data))
                else:
                    print(f"  [perf {p_base.name}] warn: empty or missing {p_data}", flush=True)

        if fio_proc.returncode != 0:
            raise RuntimeError(
                f"fio failed for {topo}/{workload}: rc={fio_proc.returncode}\n"
                f"stderr: {fio_stderr}\nstdout: {fio_stdout}"
            )
        fio_json = json.loads(json_out.read_text())

    metrics = extract_fio_metrics(fio_json)
    thread_cpu = diff_thread_cpu_pct(cpu_before, cpu_after, wall_s)

    stats_after: dict[str, Any] = {}
    disks_failed = 0
    degraded_reads_delta = 0
    write_amp_x100: int | None = None
    if daemon_pid is not None and run_dir is not None and host_dir is not None:
        _, st_payload = ferraid_status_json(ferraid_bin, run_dir, host_dir)
        stats_after = extract_stats(st_payload)
        if stats_after:
            disks_failed = int(stats_after.get("disks_failed", 0))
            degraded_reads_delta = int(stats_after.get("degraded_reads", 0)) - int(
                stats_before.get("degraded_reads", 0)
            )
            dg = int(stats_after.get("guest_write_bytes", 0)) - int(
                stats_before.get("guest_write_bytes", 0)
            )
            dd = int(stats_after.get("dev_write_bytes", 0)) - int(
                stats_before.get("dev_write_bytes", 0)
            )
            di = int(stats_after.get("intent_write_bytes", 0)) - int(
                stats_before.get("intent_write_bytes", 0)
            )
            if dg > 0:
                write_amp_x100 = ((dd + di) * 100) // dg

    if daemon_pid is not None and disks_failed != expected_failed:
        raise RuntimeError(
            f"unexpected disks_failed={disks_failed} (expected {expected_failed}) "
            f"after {topo}/{workload}"
        )

    rec: dict[str, Any] = {
        "topology": topo,
        "workload": workload,
        "n_jobs": len(mounts) if workload.startswith("multi_") else 1,
        "wall_s": round(wall_s, 2),
        **metrics,
        "thread_cpu_pct": thread_cpu,
        "disks_failed": disks_failed,
        "degraded_reads_delta": degraded_reads_delta,
        "write_amp_x100": write_amp_x100,
    }
    if perf_reports:
        rec["perf_reports"] = perf_reports
    if perf_sys_reports:
        rec["perf_sys_reports"] = perf_sys_reports
    return rec


def run_topology(
    *,
    topo_spec: str,
    workloads: list[str],
    fs_type: str,
    disk_mb: int,
    file_mb: int,
    runtime: int,
    ramp: int,
    seed: int,
    tag: str,
    ferraid_bin: str,
    perf_event: str | None,
    profile_system: bool,
    profiles_dir: Path,
    keep_perf_data: bool,
) -> list[dict[str, Any]]:
    topo, n_data, n_parity, degraded = parse_topology(topo_spec)
    print(f"\n=== Topology {topo} ({fs_type}, disk={disk_mb} MiB, file={file_mb} MiB) ===", flush=True)

    nullb_names: list[str] = []
    nullb_paths: list[Path] = []
    mounts: list[Path] = []
    daemon: subprocess.Popen[str] | None = None
    daemon_log_fh = None
    run_dir: Path | None = None
    host_dir: Path | None = None
    tmp_dirs: list[Path] = []
    results: list[dict[str, Any]] = []

    try:
        for i in range(n_data):
            name = f"fb_d{i}"
            nullb_names.append(name)
            nullb_paths.append(create_nullb(name, disk_mb))
        for j in range(n_parity):
            name = f"fb_p{j}"
            nullb_names.append(name)
            nullb_paths.append(create_nullb(name, disk_mb))

        if topo == "raw":
            mnt = MOUNT_ROOT / "v0"
            mounts.append(mnt)
            mkfs_and_mount(nullb_paths[0], mnt, fs_type)
            preallocate_file(mnt / "bench.dat", file_mb)
            run_cmd(["sync"])
            for wl in workloads:
                print(f"  -> {topo}/{wl} ...", flush=True)
                rec = run_workload(
                    workload=wl,
                    mounts=mounts,
                    file_mb=file_mb,
                    runtime=runtime,
                    ramp=ramp,
                    seed=seed,
                    topo=topo,
                    tag=tag,
                    ferraid_bin=ferraid_bin,
                    run_dir=None,
                    host_dir=None,
                    daemon_pid=None,
                    perf_event=None,
                    profile_system=False,
                    profiles_dir=profiles_dir,
                    keep_perf_data=keep_perf_data,
                    expected_failed=0,
                )
                results.append(rec)
            return results

        run_dir = Path(tempfile.mkdtemp(prefix="fb-", dir="/tmp"))
        host_dir = Path(tempfile.mkdtemp(prefix="fbh-", dir="/tmp"))
        tmp_dirs.extend([run_dir, host_dir])
        daemon_log_path = host_dir / "daemon.stderr.log"

        data_devs = nullb_paths[:n_data]
        parity_devs = nullb_paths[n_data:]

        create_cmd = [
            ferraid_bin,
            "--run-dir",
            str(run_dir),
            "--host-config-dir",
            str(host_dir),
            "pool",
            "create",
            "bench",
            "--yes",
        ]
        for p in data_devs:
            create_cmd += ["--data", str(p)]
        for p in parity_devs:
            create_cmd += ["--parity", str(p)]
        res = run_cmd(create_cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"pool create failed for {topo}: rc={res.returncode}\n"
                f"stderr: {res.stderr}\nstdout: {res.stdout}"
            )

        daemon_log_fh = daemon_log_path.open("w")
        daemon = subprocess.Popen(
            [
                ferraid_bin,
                "--run-dir",
                str(run_dir),
                "--host-config-dir",
                str(host_dir),
                "up",
                "bench",
                "--foreground",
            ],
            stdout=daemon_log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )

        data = wait_for_pool_state(
            ferraid_bin, run_dir, host_dir, daemon, "healthy", n_data
        )
        vdevs = sorted(
            data["vdevs"],
            key=lambda v: int(str(v["label"]).split("-")[-1]),
        )
        for i, vdev in enumerate(vdevs):
            bdev = Path(vdev["bdev_path"])
            mnt = MOUNT_ROOT / f"v{i}"
            mounts.append(mnt)
            mkfs_and_mount(bdev, mnt, fs_type)
            preallocate_file(mnt / "bench.dat", file_mb)
        run_cmd(["sync"])

        expected_failed = 0
        if degraded:
            fail_res = run_cmd(
                [
                    ferraid_bin,
                    "--run-dir",
                    str(run_dir),
                    "--host-config-dir",
                    str(host_dir),
                    "disk",
                    "fail",
                    "bench",
                    "data-0",
                    "--yes",
                ],
                check=False,
            )
            if fail_res.returncode != 0:
                raise RuntimeError(
                    f"disk fail failed for {topo}: rc={fail_res.returncode}\n"
                    f"stderr: {fail_res.stderr}\nstdout: {fail_res.stdout}"
                )
            wait_for_pool_state(
                ferraid_bin, run_dir, host_dir, daemon, "degraded", n_data
            )
            expected_failed = 1

        for wl in workloads:
            print(f"  -> {topo}/{wl} ...", flush=True)
            rec = run_workload(
                workload=wl,
                mounts=mounts,
                file_mb=file_mb,
                runtime=runtime,
                ramp=ramp,
                seed=seed,
                topo=topo,
                tag=tag,
                ferraid_bin=ferraid_bin,
                run_dir=run_dir,
                host_dir=host_dir,
                daemon_pid=daemon.pid,
                perf_event=perf_event,
                profile_system=profile_system,
                profiles_dir=profiles_dir,
                keep_perf_data=keep_perf_data,
                expected_failed=expected_failed,
            )
            results.append(rec)
        return results
    finally:
        unmount_all(mounts)
        if daemon is not None and run_dir is not None and host_dir is not None:
            run_cmd(
                [
                    ferraid_bin,
                    "--run-dir",
                    str(run_dir),
                    "--host-config-dir",
                    str(host_dir),
                    "down",
                    "bench",
                ],
                check=False,
                timeout=60,
            )
            try:
                daemon.wait(timeout=20)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait(timeout=10)
        if daemon_log_fh is not None:
            daemon_log_fh.close()
        for name in reversed(nullb_names):
            destroy_nullb(name)
        for d in tmp_dirs:
            shutil.rmtree(d, ignore_errors=True)


def print_markdown_table(records: list[dict[str, Any]]) -> None:
    print()
    print(
        "| topology | workload | total MiB/s | read MiB/s | write MiB/s | IOPS | "
        "r p50/p99 us | w p50/p99 us | coord CPU% | vd sum CPU% | write_amp |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in records:
        tcpu = r.get("thread_cpu_pct") or {}
        coord_pct = tcpu.get("ferraid-coord", 0.0)
        vd_pct = round(
            sum(v for k, v in tcpu.items() if k.startswith("ferraid-vd")), 1
        )
        wamp = f"{r['write_amp_x100'] / 100.0:.2f}x" if r.get("write_amp_x100") is not None else "-"
        print(
            f"| {r['topology']} | {r['workload']} | {r['total_mib_s']:.1f} | "
            f"{r['read_mib_s']:.1f} | {r['write_mib_s']:.1f} | {r['total_iops']:.0f} | "
            f"{r['read_p50_us']:.0f}/{r['read_p99_us']:.0f} | "
            f"{r['write_p50_us']:.0f}/{r['write_p99_us']:.0f} | "
            f"{coord_pct:.1f} | {vd_pct:.1f} | {wamp} |"
        )
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topologies", default=DEFAULT_TOPOLOGIES)
    parser.add_argument("--workloads", default=DEFAULT_WORKLOADS)
    parser.add_argument("--fs", choices=("xfs", "ext4"), default="xfs")
    parser.add_argument("--disk-mb", type=int, default=512)
    parser.add_argument("--file-mb", type=int, default=256)
    parser.add_argument("--runtime", type=int, default=6)
    parser.add_argument("--ramp", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-system", action="store_true")
    parser.add_argument("--keep-perf-data", action="store_true")
    parser.add_argument("--out-dir", default="target/bench-ramdisk")
    parser.add_argument("--tag", default="bench")
    args = parser.parse_args()

    if args.file_mb >= args.disk_mb - 64:
        raise SystemExit(
            f"--file-mb ({args.file_mb}) must leave >= 64 MiB headroom below --disk-mb ({args.disk_mb})"
        )

    ferraid_bin = os.environ.get("FERRAID_BIN") or shutil.which("ferraid")
    if not ferraid_bin or not os.access(ferraid_bin, os.X_OK):
        raise SystemExit("error: FERRAID_BIN is not set or not executable")

    ensure_nullb_ready()

    perf_event: str | None = None
    if args.profile:
        perf_event = probe_perf_event()
        if perf_event is None:
            raise SystemExit("error: --profile requested, but perf record probe failed")
        print(f"perf profiling enabled using event: {perf_event}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir = out_dir / "profiles"

    topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]

    all_records: list[dict[str, Any]] = []
    for topo in topologies:
        all_records.extend(
            run_topology(
                topo_spec=topo,
                workloads=workloads,
                fs_type=args.fs,
                disk_mb=args.disk_mb,
                file_mb=args.file_mb,
                runtime=args.runtime,
                ramp=args.ramp,
                seed=args.seed,
                tag=args.tag,
                ferraid_bin=ferraid_bin,
                perf_event=perf_event,
                profile_system=args.profile_system,
                profiles_dir=profiles_dir,
                keep_perf_data=args.keep_perf_data,
            )
        )

    payload = {
        "tag": args.tag,
        "git_rev": os.environ.get("FERRAID_BENCH_GIT_REV", "unknown"),
        "seed": args.seed,
        "fs": args.fs,
        "disk_mb": args.disk_mb,
        "file_mb": args.file_mb,
        "runtime": args.runtime,
        "ramp": args.ramp,
        "perf_event": perf_event,
        "kernel": os.uname().release,
        "cpus": os.cpu_count(),
        "records": all_records,
    }
    out_json = out_dir / f"{args.tag}.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print_markdown_table(all_records)
    print(f"wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
