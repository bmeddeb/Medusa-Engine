"""Offline tests for the verification benchmark."""
import csv
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import verify_qwen4 as verify


class VerifyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.pins = Path("benchmarks/qwen4/rows.csv")
        self.pins.parent.mkdir(parents=True)
        rows = ["tensor,row,packed_sha256,f32_le_sha256"]
        lines = ['architecture="qwen4exp" tensors=912 index_ms=12.345 counts_by_shard_and_type={(0, 1): 4}',
                 "token_embd.weight TensorInfo { ... }", "per_layer_token_embd.weight TensorInfo { ... }",
                 "verified_shards=2 sha256_seconds=2.140"]
        for k, name in enumerate(verify.TABLES):
            for i in [0, 4, 7]:
                packed = f"{k+i:064x}"
                decoded = f"{i+10:064x}" if k else ""
                rows.append(f"{name},{i},{packed},{decoded}")
                lines.append(f"{name} row={i} packed_sha256={packed}")
                if k:
                    lines.append(f"row={i} f32_le_sha256={decoded}")
        self.pins.write_text("\n".join(rows))
        self.log = "\n".join(lines + ["    2.20 real   1.20 user  0.56 sys",
                                    "    10000  maximum resident set size", "    20000  peak memory footprint"])

    def test_validation(self):
        pins = verify.expected_rows(self.pins)
        self.assertEqual(verify.parse(self.log, pins), (12.345, 2.14, 2.2, 10000, 20000))
        for key in ["qwen4exp", "912", "verified_shards=2", "packed_sha256=0", "f32_le_sha256=0",
                    "2.20 real", "peak memory footprint", "maximum resident set size"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.parse(self.log.replace(key, "bad", 1), pins)
        with self.assertRaises(ValueError):
            verify.parse(self.log + "\n" + pins[0], pins)
        self.pins.write_text(self.pins.read_text().replace("0"*64, "invalid", 1))
        with self.assertRaises(ValueError):
            verify.expected_rows(self.pins)

    @staticmethod
    def artifact(binary, features):
        return json.dumps({"reason": "compiler-artifact", "target": {"name": "qwen4_inspect", "kind": ["example"]},
                           "features": features, "executable": str(binary)})

    def test_rejects_wrong_missing_or_duplicate_executable(self):
        fast = self.artifact("probe", ["qwen4-fast-verify"])
        for output in ("", self.artifact("probe", []), fast + "\n" + fast):
            build = SimpleNamespace(stdout=output)
            with self.subTest(output=output), patch.object(verify.subprocess, "run", return_value=build):
                with self.assertRaises(ValueError):
                    verify.build_probe("fast", {})

    def test_alternation_and_binary_isolation(self):
        builds, trials = [], []
        target = Path("external cache").resolve()

        stale = target / "release/examples/qwen4_inspect"
        stale.parent.mkdir(parents=True)
        stale.write_text("stale")

        def run(args, *, env, check, **kwargs):
            self.assertTrue(check)
            self.assertEqual(env["LC_ALL"], "C")
            self.assertEqual(env["CARGO_TARGET_DIR"], str(target))
            if args[0] == "cargo":
                for flag in ["--release", "--offline", "--locked", "--no-default-features"]:
                    self.assertIn(flag, args)
                builds.append("fast" if "qwen4-fast-verify" in args else "baseline")
                self.assertIn("--message-format=json-render-diagnostics", args)
                binary = target / "aarch64-apple-darwin/release/examples/qwen4_inspect"
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_text(builds[-1])
                features = ["qwen4-fast-verify"] if builds[-1] == "fast" else []
                return SimpleNamespace(stdout=self.artifact(binary, features))
            else:
                self.assertEqual(args[:2], ["/usr/bin/time", "-l"])
                trials.append(args[2].read_text())
                kwargs["stdout"].write(self.log.encode())

        with patch.dict(os.environ, CARGO_TARGET_DIR="external cache"), \
             patch.object(verify.models, "require_studio") as guard, patch.object(verify.subprocess, "run", run), \
             patch.object(verify.sys, "stdout", io.StringIO()):
            verify.run(Path.cwd(), 3)
        guard.assert_called_once()
        self.assertEqual(builds, ["baseline", "fast"])
        self.assertEqual(trials, builds + builds[::-1] + builds)
        with next(Path("target").glob("verify-qwen4.*/trials.csv")).open() as stream:
            self.assertEqual([r["variant"] for r in csv.DictReader(stream)], trials)


if __name__ == "__main__":
    unittest.main()
