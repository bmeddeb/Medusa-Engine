"""Run from the project root with the binary directory printed by startup.sh."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

PROFILE = "(version 1) (allow default) (deny network*) (deny process-fork)"
ENV = {"PATH": "", "RAYON_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}
ADD = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code."
TREE = " context" * (3968 - 44) + "\nWrite a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests."
# benchmarks/prefill/pairs.csv, 4k, 16 tokens. Excludes the CLI's final LF.
TREE_SHA = "6273279ccc203bc4a28041f1f7992f1399735354bc6fb83edbc6e963b01be9ad"


def measure(exe, prompt, limit, tokens, generated, finish):
    cmd = ["/usr/bin/sandbox-exec", "-p", PROFILE, exe, Path.cwd() / "models/qwen-coder", prompt, str(limit)]
    start = perf_counter_ns()
    with subprocess.Popen(cmd, env=ENV, bufsize=0, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        byte = proc.stdout.read(1)
        first = perf_counter_ns()
        rest, err = proc.communicate()
        end = perf_counter_ns()
    if proc.returncode or not byte:
        raise SystemExit(f"{exe} failed: {err.decode(errors='replace')}")
    line, = [s for s in err.decode().splitlines() if s.startswith("device=")]
    fields = dict(item.split("=", 1) for item in line.split())
    expected = dict(device="metal", model=exe.name, input=str(tokens), generated=str(generated), finish=finish)
    if not expected.items() <= fields.items():
        raise SystemExit(f"Unexpected metadata: {line}")
    times = [int(fields[k]) for k in ("device_ms", "load_ms", "first_ms", "total_ms")]
    reply = byte + rest
    digest = hashlib.sha256(reply[:-1]).hexdigest()
    if not reply.endswith(b"\n") or times != sorted(times):
        raise SystemExit(f"Invalid reply or timings: {line}")
    matches = reply == Path("tests/add.txt").read_bytes() if prompt == ADD else digest == TREE_SHA
    if not matches:
        raise SystemExit(f"Unexpected reply from {exe}: {digest}")
    return [f"{(first-start)/1e6:.3f}", f"{(end-start)/1e6:.3f}", *times, digest]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 launch.py BINARY_DIRECTORY")
    directory = Path(sys.argv[1]).resolve()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("case,pair,order,variant,prompt_tokens,generated_tokens,finish,launch_first_ms,launch_total_ms,device_ms,load_ms,first_ms,total_ms,sha256".split(","))
    for case, prompt, limit, tokens, generated, finish in [
        ("short", ADD, 64, 42, 30, "Stop"),
        ("4k", TREE, 16, 3968, 16, "Limit"),
    ]:
        for pair in range(1, 5):
            models = ("prefill", "startup") if pair % 2 else ("startup", "prefill")
            for order, model in enumerate(models, 1):
                row = measure(directory / model, prompt, limit, tokens, generated, finish)
                out.writerow([case, pair, order, model, tokens, generated, finish, *row])
                sys.stdout.flush()
