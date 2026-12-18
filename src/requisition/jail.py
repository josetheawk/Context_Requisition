"""Run the model's shell commands in a jail: bubblewrap, inside a systemd scope that caps memory and processes.

The jail sees only its own folder, read-write at /work, plus /usr and a few /etc files read-only, and a fresh /tmp,
/proc and /dev. It has no network (every namespace is unshared), a cleared environment, and nothing of the home
folder. The road, the history, CR.md, .git and .venv inside the folder are bound read-only over themselves, so a
command cannot change them.

Limits: a timeout (the whole process group is killed), output capped at its head and tail, memory and process
count capped by the scope (MemoryMax, TasksMax), and file size capped by prlimit."""
from __future__ import annotations

import functools
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TIMEOUT = 30.0          # seconds
MAX_OUTPUT = 8000       # bytes kept: the first half and the last half
MEMORY = "2G"
TASKS = 128             # processes and threads: a fork bomb stops here
FILE_SIZE = 100_000_000   # bytes, the largest file a command may write
ETC = ["/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime"]   # what g++ and friends need from /etc
READ_ONLY = [".requisition", "CR.md", ".git", ".venv"]               # inside the folder, never changed by a command


@dataclass(frozen=True)
class Ran:
    command: str
    code: int | None        # None when it was killed at the timeout or stopped
    output: str             # stdout and stderr together, capped
    seconds: float
    note: str = ""          # "timed out after 30 s", "stopped", "output cut: 2,345,678 bytes in all"


def jail(root: Path, command: str) -> list[str]:
    """The full command line that runs `command` in the jail for folder `root`."""
    line = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={MEMORY}", "-p", "MemorySwapMax=0", "-p", f"TasksMax={TASKS}",
            "--", "prlimit", f"--fsize={FILE_SIZE}", "--",
            "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
            "--ro-bind", "/usr", "/usr"]
    for name in ("bin", "lib", "lib64", "sbin"):          # on Fedora these are links into /usr
        line += ["--symlink", f"usr/{name}", f"/{name}"]
    for path in ETC:
        if Path(path).exists():
            line += ["--ro-bind", path, path]
    line += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(root), "/work"]
    for name in READ_ONLY:
        if (root / name).exists():
            line += ["--ro-bind", str(root / name), f"/work/{name}"]
    line += ["--chdir", "/work", "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/work",
             "--setenv", "TMPDIR", "/tmp", "--setenv", "LANG", "C.UTF-8", "/bin/sh", "-c", command]
    return line


def run(root: Path, command: str, timeout: float = TIMEOUT, max_output: int = MAX_OUTPUT,
        stop: threading.Event | None = None) -> Ran:
    """Run one command (a shell script) in the jail and wait for it, at most `timeout` seconds."""
    start = time.monotonic()
    proc = subprocess.Popen(jail(root, command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    head, tail, total = bytearray(), bytearray(), [0]
    half = max_output // 2

    def read() -> None:                    # keep the first and the last half of the output, count the rest
        while chunk := os.read(proc.stdout.fileno(), 65536):
            total[0] += len(chunk)
            room = max(0, half - len(head))
            head.extend(chunk[:room])
            tail.extend(chunk[room:])
            del tail[:-half]
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    killed = ""
    while proc.poll() is None:
        if time.monotonic() - start > timeout:
            killed = f"timed out after {timeout:.0f} s"
        elif stop is not None and stop.is_set():
            killed = "stopped"
        if killed:
            os.killpg(proc.pid, signal.SIGKILL)     # bwrap dies, and with it everything in its namespace
            break
        time.sleep(0.05)
    proc.wait()
    reader.join(timeout=2)
    proc.stdout.close()
    output, cut = head.decode(errors="replace"), total[0] - len(head) - len(tail)
    if cut > 0:
        output += f"\n[... {cut:,} bytes cut ...]\n"
    output += tail.decode(errors="replace")
    note = killed or (f"output cut: {total[0]:,} bytes in all" if cut > 0 else "")
    return Ran(command, None if killed else proc.returncode, output, time.monotonic() - start, note)


@functools.cache
def available() -> bool:
    """Whether the jail works on this machine: bwrap, prlimit and a systemd user session, tried with one real run.
    CI runners often have none of them, or block the namespaces bwrap needs."""
    if not all(shutil.which(tool) for tool in ("bwrap", "systemd-run", "prlimit")):
        return False
    with tempfile.TemporaryDirectory() as folder:
        try:
            return run(Path(folder), "true", timeout=20).code == 0
        except OSError:
            return False
