"""Offline tests. Run with python3 -B scripts/test_watch_hybrid.py."""
import csv
import io
import signal
import subprocess
import unittest
from unittest.mock import call, patch

import watch_hybrid as watch

NORMAL = (1, 4096, 1600)
CRITICAL = (4, 4096, 1600)
TIMEOUT = subprocess.TimeoutExpired("reference", 2)


class WatchTest(unittest.TestCase):
    def test_counters(self):
        system = "1\ntotal = 4096.00M  used = 201.50M free = 3894.50M (encrypted)\n"
        vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts:   65536.\n"
        with patch.object(subprocess, "check_output", side_effect=[system, vm]):
            self.assertEqual(watch.sample(), (1, 201.5, 1024))

    def test_studio_guard(self):
        with patch.object(watch.sys, "argv", ["watch_hybrid.py"]), \
             patch.object(watch.models, "require_studio", side_effect=SystemExit), \
             patch.object(subprocess, "Popen") as launch, self.assertRaises(SystemExit):
            watch.main()
        launch.assert_not_called()

    def monitor(self, samples, waits, stopped=False):
        log = io.StringIO()
        with patch.object(watch, "sample", side_effect=samples), \
             patch.object(subprocess, "Popen") as launch, patch.object(watch.time, "sleep"), \
             patch.object(watch.os, "killpg") as kill, patch.object(watch.sys, "stderr", io.StringIO()):
            launch.return_value.pid = 1234
            launch.return_value.returncode = None
            launch.return_value.wait.side_effect = waits
            try:
                return watch.monitor(log)
            finally:
                launch.assert_called_once_with([watch.sys.executable, "-B", "-u", "scripts/reference.py", "qwen4"],
                                               start_new_session=True)
                self.assertEqual(kill.call_args_list, [call(1234, signal.SIGTERM),
                                                       call(1234, signal.SIGKILL)] if stopped else [])
                rows = list(csv.DictReader(io.StringIO(log.getvalue())))
                self.assertEqual(len(rows), sum(isinstance(s, tuple) for s in samples))
                self.assertEqual(float(rows[-1]["cumulative_swapout_mib"]), samples[-1][2])

    def test_skip_on_initial_critical_pressure(self):
        with patch.object(watch, "sample", return_value=CRITICAL), patch.object(subprocess, "Popen") as launch:
            with patch.object(watch.sys, "stderr", io.StringIO()):
                self.assertEqual(watch.monitor(io.StringIO()), 1)
        launch.assert_not_called()

    def test_nonzero_status_and_pressure_reset(self):
        samples = [NORMAL, CRITICAL, CRITICAL, NORMAL, CRITICAL, NORMAL]
        self.assertEqual(self.monitor(samples, [TIMEOUT]*4 + [7]), 7)

    def test_stop_on_delta_or_sustained_critical(self):
        for middle in [[(1, 0, 2623), (1, 0, 2624)], [CRITICAL]*3]:
            self.assertEqual(self.monitor([NORMAL, *middle, NORMAL], [TIMEOUT]*len(middle) + [-15], True), 1)

    def test_cleanup_on_interrupt_or_failed_read(self):
        with self.assertRaises(KeyboardInterrupt):
            self.monitor([NORMAL, NORMAL], [KeyboardInterrupt(), -15], True)
        with self.assertRaises(ValueError):
            self.monitor([NORMAL, ValueError(), NORMAL], [TIMEOUT, -15], True)


if __name__ == "__main__":
    unittest.main()
