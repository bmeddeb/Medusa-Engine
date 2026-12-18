"""Run the independent llama.cpp Metal baseline from the repository root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import models

BUILD = 13368
PACKAGE = f"llama-b{BUILD}-bin-macos-arm64.tar.gz"
URL = f"https://github.com/ggml-org/llama.cpp/releases/download/b{BUILD}/{PACKAGE}"
DIGEST = "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"
PROFILE = "(version 1) (allow default) (deny network*) (deny process-fork)"
OPTIONS = ["-ngl", "99", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
           "-b", "256", "-ub", "128", "--load-mode", "mmap", "--lazy-mode", "on",
           "-ot", "per_layer_token_embd=CPU"]
ADD = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code."
TREE = "Write a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests."


def tools(fetch):
    archive = Path("target") / PACKAGE
    if fetch and not archive.exists():
        with tempfile.TemporaryDirectory(dir="target") as work:
            part = Path(work) / PACKAGE
            subprocess.run(["/usr/bin/curl", "--disable", "-fL", "--proto", "=https",
                            "--proto-redir", "=https", "-o", part, URL], check=True)
            models.verify(part, 17_629_551, DIGEST)
            models.publish(part, archive)
    if not archive.exists():
        sys.exit(f"Missing {archive}. Pass --fetch-tools to download the official Mac archive.")
    models.verify(archive, 17_629_551, DIGEST)
    return archive


def measure(out, name, command):
    log = out / (name + ".log")
    args = ["/usr/bin/time", "-l", "/usr/bin/sandbox-exec", "-p", PROFILE, *command]
    # Keep stderr out of the pipe while waiting for the first streamed byte.
    with log.open("wb") as err:
        start = perf_counter_ns()
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=err, env={"PATH": "", "LC_ALL": "C"}, bufsize=0) as proc:
            byte = proc.stdout.read(1)
            first = perf_counter_ns()
            data = byte + proc.stdout.read()
            status = proc.wait()
        end = perf_counter_ns()
    if status or not data.strip():
        sys.exit(f"{name} failed (status {status}). See {log}")
    return data, log.read_text(errors="replace"), (first-start)/1e6, (end-start)/1e6


def capture(out, binary, model):
    csv_path = out / "replies.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "run", "prompt_tokens", "eval_runs", "launch_first_byte_ms",
                         "process_ms", "peak_rss_bytes", "peak_footprint_bytes", "stdout_sha256"])
        for case, prompt, limit in [("short", ADD, 64), ("context", " context"*1010+"\n"+TREE, 96)]:
            samples, hashes = [], set()
            for run in range(1, 4):
                name = f"{case}-{run}"
                data, log, first, elapsed = measure(out, name, [
                    binary, "-m", model, *OPTIONS, "--offline", "--no-warmup", "--no-display-prompt",
                    "--simple-io", "--color", "off", "--jinja", "-cnv", "-st", "--reasoning", "off",
                    "--perf", "--seed", "42", "--temp", "0", "-c", "4096", "-n", str(limit),
                    "-sys", "You are a coding assistant.", "-p", prompt])
                (out / (name + ".txt")).write_bytes(data)
                def field(pattern):
                    match = re.search(pattern, log)
                    if not match:
                        sys.exit(f"Missing {pattern} in {name}.log")
                    return int(match.group(1))
                count = field(r"prompt eval time[^/]+/\s*(\d+) tokens")
                steps = field(r"\beval time[^/]+/\s*(\d+) runs")
                if count < (1000 if case == "context" else 20) or not steps:
                    sys.exit(f"Unexpected token counts in {name}.log")
                rss = field(r"(\d+)\s+maximum resident set size")
                footprint = field(r"(\d+)\s+peak memory footprint")
                digest = hashlib.sha256(data).hexdigest()
                writer.writerow([case, run, count, steps, round(first, 3), round(elapsed, 3), rss, footprint, digest])
                stream.flush()
                hashes.add(digest)
                samples.append(first)
            print(f"{case} median launch to first byte {statistics.median(samples):.1f} ms, "
                  f"{len(hashes)} distinct stdout hashes in 3 trials", flush=True)


def throughput(out, binary, model):
    data, _, _, _ = measure(out, "bench", [
        binary, "-m", model, *OPTIONS, "-p", "512,3968", "-n", "128", "-r", "3", "-o", "json"])
    rows = json.loads(data)
    if {(r["n_prompt"], r["n_gen"]) for r in rows} != {(512, 0), (3968, 0), (0, 128)}:
        sys.exit("Unexpected throughput cases")
    for r in rows:
        if (r["build_number"] != BUILD or "MTL" not in r["backends"] or not r["gpu_info"]
                or r["type_k"] != "f16" or r["type_v"] != "f16" or r["lazy_mode"] != "on"
                or r["load_mode"] != "mmap" or len(r["samples_ts"]) != 3 or min(r["samples_ts"]) <= 0):
            sys.exit("Unexpected reference build, settings or samples")
        r["model_filename"] = model.name
        case = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
        print(f"{case} median {statistics.median(r['samples_ts']):.2f} tokens/s")
    (out / "throughput.json").write_text(json.dumps(rows, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=models.MODELS)
    parser.add_argument("--fetch-tools", action="store_true", help="fetch the pinned 17.6 MB tools if missing")
    args = parser.parse_args()
    folder, files = models.MODELS[args.model]
    base = Path("models") / folder
    models.process(base, files, False)
    model = (base / Path(files[0][0]).name).absolute()
    Path("target").mkdir(exist_ok=True)
    archive = tools(args.fetch_tools)
    out = Path(tempfile.mkdtemp(prefix=f"llama-{args.model}.", dir="target"))
    print(f"llama.cpp b{BUILD} reference results in {out}", flush=True)
    with (out / "system.txt").open("w") as info:
        for cmd in [["date", "-u"], ["git", "rev-parse", "HEAD"], ["sw_vers"],
                    ["sysctl", "hw.model", "machdep.cpu.brand_string", "hw.memsize", "vm.swapusage"]]:
            subprocess.run(cmd, stdout=info, check=True)
        with tempfile.TemporaryDirectory(dir="target") as work:
            subprocess.run(["/usr/bin/tar", "-xzf", archive, "-C", work], check=True)
            binaries = (Path(work) / f"llama-b{BUILD}").resolve()
            capture(out, binaries / "llama-completion", model)
            throughput(out, binaries / "llama-bench", model)
        subprocess.run(["sysctl", "vm.swapusage"], stdout=info, check=True)


if __name__ == "__main__":
    main()
