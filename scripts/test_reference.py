"""Offline tests for the pinned llama.cpp runners. Run with python3 -B scripts/test_reference.py."""
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import reference as ref


def rows():
    return [dict(ref.HYBRID, n_prompt=p, n_gen=n, build_number=ref.BUILD, backends="MTL,BLAS",
                 gpu_info="Apple", samples_ts=[24, 19, 21], type_k="f16", type_v="f16",
                 lazy_mode="on", load_mode="mmap") for p, n in [(512, 0), (3968, 0), (0, 128)]]


def launch(args, **kwargs):
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.wait.return_value = 0
    if "-o" in args:
        data = json.dumps(rows()).encode()
    else:
        tokens = 56 if args[-1] == ref.ADD else 1068
        kwargs["stderr"].write(f"""common_perf_print: prompt eval time = 51.25 ms / {tokens} tokens
common_perf_print:        eval time = 1000.00 ms / 29 runs
33554432 maximum resident set size
67108864 peak memory footprint
""".encode())
        data = b"reply"
    proc.stdout = io.BytesIO(data)
    return proc


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        output = patch.object(ref.sys, "stdout", io.StringIO())
        output.start()
        self.addCleanup(output.stop)

    def test_control(self):
        for bench in (True, False):
            self.assertEqual(ref.options(False, bench), ["-ngl", "99", "-fa", "on", *ref.COMMON])

    def test_studio_before_model_io(self):
        with patch.object(ref.sys, "argv", ["reference.py", "qwen4"]), \
             patch.object(ref.models, "require_studio", side_effect=SystemExit), \
             patch.object(ref.models, "process") as verify, self.assertRaises(SystemExit):
            ref.main()
        verify.assert_not_called()

    def test_hybrid_run(self):
        with patch.object(ref.sys, "argv", ["reference.py", "qwen4"]), \
             patch.object(ref.models, "require_studio") as guard, patch.object(ref.models, "process"), \
             patch.object(ref, "tools"), patch.object(ref.subprocess, "run") as run, \
             patch.object(ref.subprocess, "Popen", side_effect=launch):
            ref.main()
        guard.assert_called_once()
        out, = Path("target").glob("llama-qwen4.*")
        calls = [c.args[0] for c in run.call_args_list]
        self.assertEqual(calls.count(["vm_stat"]), 2)
        self.assertEqual(calls.count(["sysctl", "vm.swapusage"]), 2)
        self.assertEqual(json.loads((out / "profile.json").read_text())["profile"], "hybrid")
        commands = [json.loads(s)["argv"] for s in (out / "commands.jsonl").read_text().splitlines()]
        self.assertEqual(len(commands), 7)
        for i, args in enumerate(commands):
            for key, value in [("-ncmoe", "40"), ("-fa", "off"), ("-t", "6"), ("-ngl", "99")]:
                self.assertEqual(args[args.index(key)+1], value)
            self.assertEqual("--no-repack" in args, i < 6)
            self.assertEqual("--repack" in args, i == 6)
        self.assertEqual(args[args.index("--repack")+1], "0")
        with (out / "replies.csv").open() as stream:
            replies = list(csv.DictReader(stream))
        self.assertEqual(len(replies), 6)
        self.assertEqual(float(replies[0]["prompt_eval_ms"]), 51.25)
        self.assertEqual(float(replies[0]["decode_tokens_per_s"]), 29)
        self.assertEqual(len(json.loads((out / "throughput.json").read_text())), 3)

    def test_reject_drift_in_any_hybrid_row(self):
        for key in ref.HYBRID:
            cases = rows()
            cases[-1][key] = "unexpected"
            with self.subTest(key=key), patch.object(ref, "measure", return_value=(json.dumps(cases), "", 0, 0)), \
                 self.assertRaisesRegex(SystemExit, key):
                ref.throughput(Path.cwd(), Path("bench"), Path("weights"), True)


if __name__ == "__main__":
    unittest.main()
