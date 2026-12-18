"""Verify pinned models from the repository root. Downloads require --download."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys


QWEN4 = "unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL"
MODELS = {
    "control": ("qwen-coder", [
        ("Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/ebb2015119c907b064c512bf053e945850b5875f/"
         "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", 491_400_064,
         "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"),
        ("Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/ea3f2471cf1b1f0db85067f1ef93848e38e88c25/"
         "tokenizer.json", 7_031_645,
         "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    ]),
    "qwen4": ("qwen4", [
        (f"{QWEN4}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24_719_106_144,
         "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
        (f"{QWEN4}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240,
         "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ]),
}


def require_studio():
    def sysctl(name):
        return subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True).strip()

    refused = "Qwen4 download requires a Mac Studio with at least 32 GiB of memory"
    if int(sysctl("hw.memsize")) < 32 * 2**30:
        sys.exit(refused)
    data = subprocess.check_output(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"])
    if json.loads(data)["SPHardwareDataType"][0]["machine_name"] != "Mac Studio":
        sys.exit(refused)


def length(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        sys.exit(f"Expected a regular file at {path}")
    if path.suffix == ".part" and info.st_nlink != 1:
        sys.exit(f"Refusing to write a hard-linked partial file at {path}")
    return info.st_size


def verify(path, size, expected):
    if length(path) != size:
        sys.exit(f"Expected {size:,} bytes at {path}. Existing files are never replaced.")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        sys.exit(f"SHA-256 mismatch for {path}. Inspect and move it aside before retrying.")


def publish(part, final):
    # Same directory, atomic creation. Never replace a concurrent arrival.
    os.link(part, final)
    part.unlink()


def process(folder, files, download):
    pending = []
    needed = 0
    for remote, size, digest in files:
        final = folder / Path(remote).name
        if length(final) is not None:
            verify(final, size, digest)
            print(f"Verified {final}")
        elif not download:
            sys.exit(f"Missing {final}. Use --download to fetch missing files.")
        else:
            part = final.with_name(final.name + ".part")
            have = length(part) or 0
            if have > size:
                sys.exit(f"Oversized partial file at {part}. Move it aside before retrying.")
            needed += size - have
            pending.append((remote, size, digest, final, part, have))

    if needed:
        # Leave workspace for the build, logs and macOS paging.
        needed += 6 * 2**30
        free = shutil.disk_usage(folder).free
        if free < needed:
            sys.exit(f"{folder} needs {needed:,} bytes of free space. Only {free:,} available.")
    for remote, size, digest, final, part, have in pending:
        if have < size:
            print(f"Downloading {final} from byte {have:,}", flush=True)
            subprocess.run([
                "/usr/bin/curl", "--disable", "--fail", "--location", "--proto", "=https",
                "--proto-redir", "=https", "--continue-at", "-", "--output", str(part),
                f"https://huggingface.co/{remote}",
            ], check=True)
        verify(part, size, digest)
        publish(part, final)
        print(f"Verified {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--download", action="store_true", help="fetch or resume missing files on macOS")
    args = parser.parse_args()
    directory, files = MODELS[args.model]
    folder = Path("models") / directory
    if not args.download:
        return process(folder, files, False)
    if sys.platform != "darwin":
        sys.exit("Downloads require macOS")
    if args.model == "qwen4":
        require_studio()
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process(folder, files, True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
