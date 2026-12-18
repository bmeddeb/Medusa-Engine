"""Run the cached Studio Qwen4 reference with a system-wide memory guard.

Sample every two seconds. Stop at 1 GiB additional swap-outs, as in the
Studio run, or as an extra precaution after three consecutive critical samples.
"""
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

import models


def sample():
    level, usage = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"],
        text=True, timeout=5).splitlines()
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
    used = re.search(r"\bused\s*=\s*([\d.]+)\s*([KMGT])", usage)
    size = re.search(r"page size of (\d+) bytes", vm)
    pages = re.search(r"^Swapouts:\s*(\d+)", vm, re.MULTILINE)
    if not (used and size and pages):
        raise ValueError("Cannot parse macOS swap counters")
    mib = float(used[1]) * 1024 ** ("KMGT".index(used[2]) - 1)
    return int(level), mib, int(size[1]) * int(pages[1]) / 2**20


def stop(child):
    # Keep the session leader unreaped during the grace period so its PID
    # cannot be reused while stopping sandboxed descendants.
    try:
        os.killpg(child.pid, signal.SIGTERM)
        time.sleep(1)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def monitor(log):
    writer = csv.writer(log)
    writer.writerow(["utc", "memory_pressure_level", "swap_used_mib", "cumulative_swapout_mib"])

    def record():
        level, used, total = sample()
        writer.writerow([datetime.now(timezone.utc).isoformat(), level, used, total])
        log.flush()
        return level, total

    level, baseline = record()
    if level >= 4:
        print("Memory pressure is critical. Skipping the Qwen4 run.", file=sys.stderr)
        return 1
    critical = 0
    child = status = None
    try:
        child = subprocess.Popen([sys.executable, "-B", "-u", "scripts/reference.py", "qwen4"],
                                 start_new_session=True)
        while True:
            try:
                status = child.wait(timeout=2)
                return status if status >= 0 else 128 - status
            except subprocess.TimeoutExpired:
                pass
            level, total = record()
            critical = critical + 1 if level >= 4 else 0
            if total - baseline >= 1024 or critical >= 3:
                print(f"Stopping hybrid run after {total-baseline:.2f} MiB swapped out "
                      f"and {critical} consecutive critical samples", file=sys.stderr)
                return 1
    finally:
        try:
            if child is not None and status is None and child.returncode is None:
                stop(child)
        finally:
            record()


def main():
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -B scripts/watch_hybrid.py")
    models.require_studio()
    Path("target").mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir="target", prefix="hybrid-memory.", suffix=".csv",
                                     newline="", delete=False) as log:
        print(f"Memory samples in {log.name}", flush=True)
        return monitor(log)


if __name__ == "__main__":
    def interrupted(signum, frame):
        sys.exit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    sys.exit(main())
