#!/usr/bin/env python3
"""Host QEMU orchestrator for ferraid hardware-failure conformance tests."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

REPO_DIR = Path(__file__).resolve().parent.parent
ROOT_IMG_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB sparse raw ext4 root
DISK_IMG_BYTES = 330 * 1024 * 1024  # 330 MiB sparse raw SCSI disks (comfortably above XFS 300 MiB min + 3 MiB GPT overhead + ~27 MiB headroom)
CARGO_PROFILE = os.environ.get("FERRAID_CONFORMANCE_PROFILE") or "test-opt"
DISK_SPECS: tuple[tuple[int, str, str], ...] = (
    (0, "disk0.img", "FERRAID_D0"),
    (1, "disk1.img", "FERRAID_D1"),
    (2, "disk2.img", "FERRAID_P0"),
    (3, "disk3.img", "FERRAID_SPARE0"),
)
DISK_NAME_RE = re.compile(r"disk[0-3]\.img")

_ACTIVE_PROC: subprocess.Popen[bytes] | None = None
_ACTIVE_TMP_DIRS: list[Path] = []


def log(msg: str) -> None:
    print(f"[ferraid-hw] {msg}", flush=True)


def kill_and_reap(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def _signal_handler(signum: int, _frame: object) -> None:
    global _ACTIVE_PROC
    proc, _ACTIVE_PROC = _ACTIVE_PROC, None
    kill_and_reap(proc)
    for d in list(_ACTIVE_TMP_DIRS):
        shutil.rmtree(d, ignore_errors=True)
    _ACTIVE_TMP_DIRS.clear()
    signal.signal(signum, signal.SIG_DFL)
    raise SystemExit(128 + signum)


def _ensure_within_repo(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO_DIR):
        raise RuntimeError(
            f"{label} ({resolved}) is outside REPO_DIR ({REPO_DIR}); "
            f"the VM 9p 'repo' mount only exposes {REPO_DIR} "
            f"(unset CARGO_TARGET_DIR or set it to a path inside {REPO_DIR})"
        )
    return resolved


def build_artifacts() -> tuple[Path, Path, Path]:
    env = os.environ.copy()
    target_dir = Path(env["CARGO_TARGET_DIR"]) if env.get("CARGO_TARGET_DIR") else (REPO_DIR / "target")
    if not target_dir.is_absolute():
        target_dir = REPO_DIR / target_dir
    target_dir = _ensure_within_repo(target_dir, "Cargo target directory")

    if not env.get("LIBCLANG_PATH"):
        clang_libs = sorted(glob.glob("/nix/store/*clang*-lib/lib"))
        if clang_libs:
            env["LIBCLANG_PATH"] = clang_libs[0]
        elif os.path.isdir("/etc/current-system-sw/lib"):
            env["LIBCLANG_PATH"] = "/etc/current-system-sw/lib"

    if CARGO_PROFILE == "dev":
        profile_args: list[str] = []
    else:
        profile_args = [f"--profile={CARGO_PROFILE}"]

    log("building ephemeral NixOS VM (nix/vm.nix)...")
    vm_out = Path(
        subprocess.run(
            [str(REPO_DIR / "nix/build-vm.sh")],
            cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, text=True, check=True,
        ).stdout.strip()
    )
    if not (vm_out / "bin/run-ferraid-vm-vm").is_file():
        raise RuntimeError(f"VM runner missing under {vm_out}")

    log(f"building ferraid-cli and ferraid-test qemu_hardware (profile={CARGO_PROFILE})...")
    bin_res = subprocess.run(
        ["cargo", "build", *profile_args, "-p", "ferraid-cli", "--bin", "ferraid", "--message-format=json"],
        cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, text=True, check=True,
    )
    ferraid_bin: Path | None = None
    for line in bin_res.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = msg.get("target", {})
        if (
            msg.get("reason") == "compiler-artifact"
            and target.get("name") == "ferraid"
            and "bin" in target.get("kind", [])
        ):
            exe = msg.get("executable")
            if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
                ferraid_bin = Path(exe)
    if ferraid_bin is None:
        raise RuntimeError("built ferraid binary not found in cargo build output")
    ferraid_bin = _ensure_within_repo(ferraid_bin, "ferraid binary")

    test_res = subprocess.run(
        ["cargo", "test", *profile_args, "-p", "ferraid-test", "--test", "qemu_hardware", "--no-run", "--message-format=json"],
        cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, text=True, check=True,
    )

    test_exe: Path | None = None
    for line in test_res.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("profile", {}).get("test", False)
            and msg.get("target", {}).get("kind") == ["test"]
        ):
            exe = msg.get("executable")
            if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
                test_exe = Path(exe)
                break
    if test_exe is None:
        raise RuntimeError("no qemu_hardware integration test executable found")
    test_exe = _ensure_within_repo(test_exe, "qemu_hardware test executable")

    link_dst = test_exe.parent.parent / "ferraid"
    if not (link_dst.exists() and os.path.samefile(ferraid_bin, link_dst)):
        link_dst.unlink(missing_ok=True)
        os.link(ferraid_bin, link_dst)

    return vm_out, test_exe, ferraid_bin


def find_mkfs_ext4(vm_out: Path) -> str:
    if found := shutil.which("mkfs.ext4"):
        return found
    runner = vm_out / "bin/run-ferraid-vm-vm"
    if runner.is_file():
        m = re.search(r"""/nix/store/[^\s"']+/bin/mkfs\.ext4""", runner.read_text(encoding="utf-8", errors="replace"))
        if m and os.access(m.group(0), os.X_OK):
            return m.group(0)
    raise RuntimeError(f"could not locate mkfs.ext4 in PATH or inside {runner}")


def create_sparse_file(path: Path, size_bytes: int) -> None:
    with open(path, "wb") as f:
        os.ftruncate(f.fileno(), size_bytes)


def write_json_atomic(path: Path, data: dict[str, object]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json_with_retry(path: Path, timeout: float = 1.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while True:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected JSON object")
            return data
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"failed to parse {path}: {exc}") from exc
            time.sleep(0.05)


def write_cmd_sh(run_dir: Path, test_exe: Path, test_name: str, ferraid_bin: Path) -> None:
    (run_dir / "exit_code").unlink(missing_ok=True)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(REPO_DIR))}",
        "mkdir -p /run/ferraid-bin",
        f"cp -f {shlex.quote(str(ferraid_bin))} /run/ferraid-bin/ferraid && chmod 0755 /run/ferraid-bin/ferraid",
        "export FERRAID_BIN=/run/ferraid-bin/ferraid",
        f"{shlex.quote(str(test_exe))} --ignored --exact {shlex.quote(test_name)} --test-threads=1 --nocapture",
    ]
    cmd_path = run_dir / "cmd.sh"
    with open(cmd_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.chmod(cmd_path, 0o755)


def build_qemu_argv(
    vm_out: Path, qmp_sock: Path, run_dir: Path, attached_disks: list[tuple[int, Path, str]]
) -> list[str]:
    argv = [
        str(vm_out / "bin/run-ferraid-vm-vm"),
        "-serial", "stdio",
        "-monitor", "none",
        "-qmp", f"unix:{qmp_sock},server=on,wait=off",
        "-virtfs", f"local,path={run_dir},security_model=none,mount_tag=vmrun",
        "-device", "virtio-scsi-pci,id=scsi0",
    ]
    for idx, disk_path, serial in attached_disks:
        argv += [
            "-blockdev",
            f"driver=raw,node-name=d{idx},cache.direct=false,cache.no-flush=false,"
            f"file.driver=file,file.filename={disk_path},file.cache.direct=false,file.cache.no-flush=false",
            "-device", f"scsi-hd,bus=scsi0.0,drive=d{idx},id=hd{idx},serial={serial},write-cache=on",
        ]
    return argv


def launch_qemu(argv: list[str], tmp_vm: Path, qemu_tmp: Path, qmp_sock: Path) -> subprocess.Popen[bytes]:
    global _ACTIVE_PROC
    qmp_sock.unlink(missing_ok=True)
    env = os.environ.copy()
    env.pop("QEMU_OPTS", None)
    env.update({"NIX_DISK_IMAGE": str(tmp_vm / "vm-root.raw"), "TMPDIR": str(qemu_tmp), "USE_TMPDIR": "1"})
    proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    _ACTIVE_PROC = proc
    return proc


def check_exit_code(run_dir: Path, label: str) -> None:
    ec_path = run_dir / "exit_code"
    if not ec_path.is_file():
        raise RuntimeError(f"{label}: VM exited without writing {ec_path}")
    code = ec_path.read_text(encoding="utf-8").strip()
    if code != "0":
        raise RuntimeError(f"{label}: guest test failed with exit code {code!r}")


def count_valid_jsonl_lines(path: Path) -> int:
    try:
        raw = path.read_bytes()
    except OSError:
        return 0
    count = 0
    for line in raw.split(b"\n")[:-1]:
        stripped = line.strip()
        if stripped:
            try:
                json.loads(stripped.decode("utf-8"))
                count += 1
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    return count


class QmpClient:
    """Line-delimited JSON QMP client over AF_UNIX."""

    def __init__(self, sock_path: Path, timeout: float = 20.0) -> None:
        self._buf = b""
        self._sock = self._connect_with_retry(sock_path, timeout)
        try:
            self.recv_until(lambda m: "QMP" in m, timeout=10.0)
            self._send({"execute": "qmp_capabilities"})
            self.recv_until(lambda m: "return" in m, timeout=10.0)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _connect_with_retry(sock_path: Path, timeout: float) -> socket.socket:
        deadline = time.monotonic() + timeout
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(2.0)
                sock.connect(str(sock_path))
                return sock
            except OSError as exc:
                sock.close()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"QMP connect to {sock_path} timed out: {exc}") from exc
                time.sleep(0.1)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _send(self, obj: dict[str, object]) -> None:
        self._sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))

    def _recv_msg(self, deadline: float) -> dict[str, object]:
        while True:
            if (nl := self._buf.find(b"\n")) != -1:
                raw_line, self._buf = self._buf[:nl], self._buf[nl + 1 :]
                if text := raw_line.decode("utf-8").strip():
                    msg = json.loads(text)
                    if not isinstance(msg, dict):
                        raise RuntimeError(f"non-object QMP message: {msg!r}")
                    return msg
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for QMP message")
            self._sock.settimeout(remaining)
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout as exc:
                raise TimeoutError("timed out waiting for QMP message") from exc
            if not chunk:
                raise RuntimeError("QMP socket closed unexpectedly")
            self._buf += chunk

    def recv_until(self, pred: Callable[[dict[str, object]], bool], timeout: float = 30.0) -> dict[str, object]:
        deadline = time.monotonic() + timeout
        while True:
            msg = self._recv_msg(deadline)
            if "error" in msg:
                raise RuntimeError(f"QMP error: {msg['error']}")
            if pred(msg):
                return msg

    def device_del(self, dev_id: str, node_name: str) -> None:
        self._send({"execute": "device_del", "arguments": {"id": dev_id}})
        got_return = got_deleted = False

        def _done(msg: dict[str, object]) -> bool:
            nonlocal got_return, got_deleted
            if "return" in msg:
                got_return = True
            elif msg.get("event") == "DEVICE_DELETED" and isinstance(msg.get("data"), dict):
                if msg["data"].get("device") == dev_id:
                    got_deleted = True
            return got_return and got_deleted

        self.recv_until(_done, timeout=30.0)
        self._send({"execute": "blockdev-del", "arguments": {"node-name": node_name}})
        self.recv_until(lambda m: "return" in m, timeout=30.0)

    def device_add(self, dev_id: str, node_name: str, filename: Path, serial: str) -> None:
        cache = {"direct": False, "no-flush": False}
        self._send({
            "execute": "blockdev-add",
            "arguments": {
                "driver": "raw", "node-name": node_name, "cache": cache,
                "file": {"driver": "file", "filename": str(filename), "cache": cache},
            },
        })
        self.recv_until(lambda m: "return" in m, timeout=30.0)
        self._send({
            "execute": "device_add",
            "arguments": {
                "driver": "scsi-hd", "bus": "scsi0.0", "drive": node_name,
                "id": dev_id, "serial": serial, "write-cache": "on",
            },
        })
        self.recv_until(lambda m: "return" in m, timeout=30.0)


def prepare_workspace(mkfs_ext4: str) -> tuple[Path, Path, Path, list[tuple[int, Path, str]]]:
    tmp_vm = Path(tempfile.mkdtemp(prefix="ferraid-hw-"))
    _ACTIVE_TMP_DIRS.append(tmp_vm)
    run_dir, qemu_tmp = tmp_vm / "vmrun", tmp_vm / "qemu_tmp"
    run_dir.mkdir()
    qemu_tmp.mkdir()
    root_img = tmp_vm / "vm-root.raw"
    create_sparse_file(root_img, ROOT_IMG_BYTES)
    subprocess.run(
        [mkfs_ext4, "-q", "-F", "-L", "nixos", "-E", "lazy_itable_init=1,lazy_journal_init=1,nodiscard", str(root_img)],
        check=True,
    )
    disks = []
    for idx, name, serial in DISK_SPECS:
        p = tmp_vm / name
        create_sparse_file(p, DISK_IMG_BYTES)
        disks.append((idx, p, serial))
    return tmp_vm, run_dir, qemu_tmp, disks


def cleanup_workspace(tmp_vm: Path) -> None:
    global _ACTIVE_PROC
    proc, _ACTIVE_PROC = _ACTIVE_PROC, None
    kill_and_reap(proc)
    shutil.rmtree(tmp_vm, ignore_errors=True)
    if tmp_vm in _ACTIVE_TMP_DIRS:
        _ACTIVE_TMP_DIRS.remove(tmp_vm)


def wait_and_yank(proc: subprocess.Popen[bytes], ready: Callable[[], bool], label: str, timeout: float) -> None:
    global _ACTIVE_PROC
    deadline = time.monotonic() + timeout
    while True:
        if ready():
            log(f"[{label}] condition met; yanking power (SIGKILL) in 0.15s")
            time.sleep(0.15)
            if (rc := proc.poll()) is not None:
                _ACTIVE_PROC = None
                raise RuntimeError(f"{label}: guest exited prematurely (rc={rc}) before power yank")
            kill_and_reap(proc)
            _ACTIVE_PROC = None
            return
        if (rc := proc.poll()) is not None:
            _ACTIVE_PROC = None
            raise RuntimeError(f"{label}: guest exited prematurely (rc={rc}) before yank condition")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label} timed out after {timeout:.0f}s")
        time.sleep(0.05)


def run_powercut(vm_out: Path, test_exe: Path, ferraid_bin: Path, mkfs_ext4: str) -> None:
    global _ACTIVE_PROC
    log("=== scenario: powercut (3 cold boots) ===")
    tmp_vm, run_dir, qemu_tmp, disks = prepare_workspace(mkfs_ext4)
    qmp_sock = tmp_vm / "qmp.sock"
    oracle_path, rebuild_marker = run_dir / "oracle.jsonl", run_dir / "rebuild_active"
    argv = build_qemu_argv(vm_out, qmp_sock, run_dir, disks)

    try:
        log("[powercut boot 1] qemu_powercut_boot1_setup_and_load")
        write_cmd_sh(run_dir, test_exe, "qemu_powercut_boot1_setup_and_load", ferraid_bin)
        proc = launch_qemu(argv, tmp_vm, qemu_tmp, qmp_sock)
        wait_and_yank(proc, lambda: count_valid_jsonl_lines(oracle_path) >= 10, "powercut boot 1", 180.0)

        log("[powercut boot 2] qemu_powercut_boot2_verify_and_mid_rebuild_yank")
        write_cmd_sh(run_dir, test_exe, "qemu_powercut_boot2_verify_and_mid_rebuild_yank", ferraid_bin)
        proc = launch_qemu(argv, tmp_vm, qemu_tmp, qmp_sock)
        wait_and_yank(proc, rebuild_marker.exists, "powercut boot 2", 240.0)

        log("[powercut boot 3] qemu_powercut_boot3_resume_and_final_verify")
        write_cmd_sh(run_dir, test_exe, "qemu_powercut_boot3_resume_and_final_verify", ferraid_bin)
        proc = launch_qemu(argv, tmp_vm, qemu_tmp, qmp_sock)
        try:
            proc.wait(timeout=300.0)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("powercut boot 3 timed out after 300s") from exc
        _ACTIVE_PROC = None
        check_exit_code(run_dir, "powercut boot 3")
        log("=== scenario: powercut PASSED ===")
    finally:
        cleanup_workspace(tmp_vm)


def dispatch_qmp(qmp: QmpClient, req: dict[str, object], tmp_vm: Path) -> None:
    op, dev_id, node = req.get("op"), req.get("id"), req.get("node")
    if not isinstance(dev_id, str) or not dev_id or not isinstance(node, str) or not node:
        raise ValueError(f"invalid QMP id/node: {req!r}")
    if op == "device_del":
        log(f"[hotplug qmp] device_del id={dev_id} node={node}")
        qmp.device_del(dev_id, node)
    elif op == "device_add":
        disk, serial = req.get("disk"), req.get("serial")
        if not isinstance(disk, str) or not DISK_NAME_RE.fullmatch(disk):
            raise ValueError(f"disallowed disk filename: {disk!r}")
        if not isinstance(serial, str) or not serial:
            raise ValueError(f"invalid QMP serial: {serial!r}")
        disk_path = tmp_vm / disk
        if not disk_path.is_file():
            raise ValueError(f"disk image not found: {disk_path}")
        log(f"[hotplug qmp] device_add id={dev_id} node={node} disk={disk} serial={serial}")
        qmp.device_add(dev_id, node, disk_path, serial)
    else:
        raise ValueError(f"unsupported QMP op: {op!r}")


def run_hotplug(vm_out: Path, test_exe: Path, ferraid_bin: Path, mkfs_ext4: str) -> None:
    global _ACTIVE_PROC
    log("=== scenario: hotplug (QMP virtio-scsi cable-yank & hot-replug) ===")
    tmp_vm, run_dir, qemu_tmp, disks = prepare_workspace(mkfs_ext4)
    qmp_sock, req_path, ack_path = tmp_vm / "qmp.sock", run_dir / "qmp_req.json", run_dir / "qmp_ack.json"
    # Attach only disk0..2 initially; disk3.img stays unattached until QMP device_add
    argv = build_qemu_argv(vm_out, qmp_sock, run_dir, disks[:3])
    qmp: QmpClient | None = None

    try:
        write_cmd_sh(run_dir, test_exe, "qemu_hotplug_scsi_cable_yank_and_replug", ferraid_bin)
        proc = launch_qemu(argv, tmp_vm, qemu_tmp, qmp_sock)
        deadline = time.monotonic() + 300.0
        while True:
            if req_path.is_file():
                try:
                    req = read_json_with_retry(req_path)
                    req_path.unlink(missing_ok=True)
                    if qmp is None:
                        qmp = QmpClient(qmp_sock, timeout=20.0)
                    dispatch_qmp(qmp, req, tmp_vm)
                    ack: dict[str, object] = {"ok": True}
                except Exception as exc:
                    req_path.unlink(missing_ok=True)
                    if qmp is not None:
                        qmp.close()
                        qmp = None
                    log(f"[hotplug qmp] error: {exc}")
                    ack = {"ok": False, "error": str(exc)}
                write_json_atomic(ack_path, ack)
            if proc.poll() is not None:
                _ACTIVE_PROC = None
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("hotplug scenario timed out after 300s")
            time.sleep(0.05)

        check_exit_code(run_dir, "hotplug")
        log("=== scenario: hotplug PASSED ===")
    finally:
        if qmp is not None:
            qmp.close()
        cleanup_workspace(tmp_vm)


def main() -> int:
    parser = argparse.ArgumentParser(description="Host QEMU orchestrator for ferraid hardware-failure tests.")
    parser.add_argument("--scenario", choices=["all", "powercut", "hotplug"], default="all")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    vm_out, test_exe, ferraid_bin = build_artifacts()
    mkfs_ext4 = find_mkfs_ext4(vm_out)

    for name in (["powercut", "hotplug"] if args.scenario == "all" else [args.scenario]):
        if name == "powercut":
            run_powercut(vm_out, test_exe, ferraid_bin, mkfs_ext4)
        else:
            run_hotplug(vm_out, test_exe, ferraid_bin, mkfs_ext4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
