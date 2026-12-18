"""Compare full Qwen4 verification in fresh processes without flushing OS caches."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile

import models

TABLES = ("token_embd.weight", "per_layer_token_embd.weight")
METRICS = ("index_ms", "sha256_seconds", "wall_s", "peak_rss_bytes", "peak_footprint_bytes")
VARIANTS = ("baseline", "fast")


def expected_rows(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != ["tensor", "row", "packed_sha256", "f32_le_sha256"]:
            raise ValueError("unexpected rows.csv header")
        rows = {}
        for name, row, packed, decoded in reader:
            hashes = [packed, decoded] if name == TABLES[1] else [packed]
            if (name not in TABLES or not re.fullmatch(r"0|[1-9]\d*", row)
                    or (name, int(row)) in rows or (name == TABLES[0] and decoded)
                    or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
                raise ValueError("invalid or duplicate pinned row")
            rows[name, int(row)] = hashes
    lines = []
    for name in TABLES:
        indices = sorted(i for tensor, i in rows if tensor == name)
        if len(indices) != 3 or indices[0] or indices[1] != (indices[2]+1)//2:
            raise ValueError(f"expected first, middle and final rows for {name}")
        for i in indices:
            hashes = rows[name, i]
            lines.append(f"{name} row={i} packed_sha256={hashes[0]}")
            if len(hashes) == 2:
                lines.append(f"row={i} f32_le_sha256={hashes[1]}")
    return lines


def parse(log, expected):
    lines = log.splitlines()
    if len(lines) < 16 or lines[4:13] != expected:
        raise ValueError("missing or mismatched embedding hashes")
    header = re.fullmatch(r'architecture="qwen4exp" tensors=912 index_ms=(\d+\.\d+) counts_by_shard_and_type=\{.+\}', lines[0])
    shards = re.fullmatch(r"verified_shards=2 sha256_seconds=(\d+\.\d+)", lines[3])
    if not header or not shards or not all(lines[i].startswith(name+" TensorInfo {")
                                           for i, name in enumerate(TABLES, 1)):
        raise ValueError("unexpected architecture, tensors or verification result")
    wall, = re.findall(r"^[ \t]*(\d+\.\d+) real[ \t]+[\d.]+ user[ \t]+[\d.]+ sys$", log, re.M)
    sizes = []
    for field in ("maximum resident set size", "peak memory footprint"):
        value, = re.findall(rf"^[ \t]*(\d+)[ \t]+{field}$", log, re.M)
        sizes.append(int(value))
    metrics = (float(header[1]), float(shards[1]), float(wall), *sizes)
    if (any(not math.isfinite(x) or x <= 0 for x in metrics)
            or any("=" in line for line in lines[13:])):
        raise ValueError("invalid timing, memory or extra output")
    return metrics


def build_probe(name, env):
    # Cargo can use target/<triple>/release even for a native build. The
    # unqualified path may contain a stale binary from an earlier invocation.
    feature = "qwen4-fast-verify"
    flags = [] if name == "baseline" else ["--features", feature]
    build = subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "--example",
                            "qwen4_inspect", "--no-default-features", "--message-format=json-render-diagnostics",
                            *flags], check=True, env=env, stdout=subprocess.PIPE, text=True)
    artifacts = []
    for line in build.stdout.splitlines():
        msg = json.loads(line)
        if (msg.get("reason") == "compiler-artifact" and msg["target"]["name"] == "qwen4_inspect"
                and "example" in msg["target"]["kind"] and msg.get("executable")):
            artifacts.append(msg)
    if len(artifacts) != 1 or (feature in artifacts[0]["features"]) != (name == "fast"):
        raise ValueError(f"expected one {name} qwen4_inspect executable from Cargo")
    return Path(artifacts[0]["executable"])


def run(folder, pairs):
    models.require_studio()
    expected = expected_rows(Path("benchmarks/qwen4/rows.csv"))
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), LC_ALL="C")
    Path("target").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="verify-qwen4.", dir="target"))
    print(f"Local results in {out}", flush=True)
    results = {name: [] for name in VARIANTS}
    with tempfile.TemporaryDirectory(dir=out) as work, (out / "trials.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "order", "variant", *METRICS])
        print("pair,order,variant," + ",".join(METRICS), flush=True)
        for name in VARIANTS:
            shutil.copy(build_probe(name, env), Path(work) / name)
        for pair in range(1, pairs+1):
            order = VARIANTS if pair % 2 else VARIANTS[::-1]
            for pos, name in enumerate(order, 1):
                log = out / f"{pair}-{name}.log"
                with log.open("wb") as raw:
                    subprocess.run(["/usr/bin/time", "-l", Path(work) / name, folder], env=env,
                                   check=True, stdout=raw, stderr=subprocess.STDOUT)
                try:
                    metrics = parse(log.read_text(), expected)
                except ValueError as exc:
                    raise ValueError(f"{log}: {exc}") from exc
                results[name].append(metrics)
                writer.writerow([pair, pos, name, *metrics])
                stream.flush()
                print(pair, pos, name, *metrics, sep=",", flush=True)
    for i, metric in enumerate(METRICS):
        a, b = ([row[i] for row in results[name]] for name in VARIANTS)
        speed = f", median paired speedup {median(x/y for x, y in zip(a, b)):.3f}x" if i < 3 else ""
        print(f"{metric} median baseline {median(a)}, fast {median(b)}{speed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    if args.pairs < 1 or not args.model_dir.is_dir():
        parser.error("expected a model directory and a positive pair count")
    run(args.model_dir.resolve(), args.pairs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
