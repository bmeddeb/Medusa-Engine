#!/bin/sh
# Run on an idle Apple silicon Mac from the Medusa-Engine project root.
set -eu
export LC_ALL=C RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
unset CARGO_BUILD_TARGET
if [ "$(uname -sm)" != "Darwin arm64" ] || ! rustc -vV | grep -q '^host: aarch64-apple-darwin$'; then
    echo "Use a native arm64 shell and Rust toolchain on macOS." >&2
    exit 1
fi
for file in qwen2.5-coder-0.5b-instruct-q4_k_m.gguf tokenizer.json; do
    if [ ! -s "models/qwen-coder/$file" ]; then
        echo "Missing models/qwen-coder/$file. See STUDIO.md." >&2
        exit 1
    fi
done

# The existing tests and scripts write fixed paths under target/. Isolate those
# paths and local logs from the shareable results, reusing the release cache.
mkdir -p target/release
out=$(mktemp -d "$PWD/target/native.XXXXXX")
work=$(mktemp -d "$PWD/target/control.XXXXXX")
printf 'Results in %s\nLocal log in %s/run.log\n' "$out" "$work" >&2
exec 3>&2
exec > "$work/run.log" 2>&1
trap 'if [ "$?" -ne 0 ]; then tail -n 30 "$work/run.log" >&3; fi' 0
{
    date -u '+%Y-%m-%dT%H:%M:%SZ'
    printf 'commit: '
    git rev-parse --verify HEAD 2>/dev/null || echo unavailable
    sw_vers
    sysctl hw.model machdep.cpu.brand_string hw.memsize hw.physicalcpu hw.logicalcpu
    system_profiler SPDisplaysDataType | grep -E 'Chipset Model:|Total Number of Cores:|Metal Support:' || :
    rustc -vV
    cargo --version
    python3 --version
} > "$out/system.txt"
cp -R Cargo.toml Cargo.lock src examples tests scripts "$work"
mkdir "$work/target"
ln -s "$PWD/target/release" "$work/target/release"
ln -s "$PWD/models" "$work/models"
cd "$work"
export CARGO_TARGET_DIR="$PWD/target"
shasum -a 256 Cargo.toml Cargo.lock src/*.rs src/*.metal examples/*.rs tests/*.rs tests/add.txt \
    scripts/*.sh scripts/*.awk scripts/*.py > "$out/sources.sha256"

echo "Checking dependencies and running Metal tests" >&3
cargo fetch --locked --offline --target aarch64-apple-darwin || cargo fetch --locked --target aarch64-apple-darwin
export CARGO_NET_OFFLINE=true
cargo test --release --locked --offline --features metal-startup --lib startup -- --include-ignored --nocapture --test-threads=1
cp target/startup-quality.csv "$out/quality.csv"
cargo test --release --locked --offline --features metal-startup --test generation -- --ignored
cargo test --release --locked --offline --features reference,metal-startup --lib match_stock -- --ignored --nocapture

echo "Measuring startup, launch and context" >&3
sh scripts/startup.sh > "$out/pairs.csv"
awk -f scripts/startup.awk "$out/pairs.csv" > "$out/summary.txt"
# Only this invocation can have created a startup directory in this workspace.
set -- target/startup.????????
if [ "$#" -ne 1 ] || [ ! -x "$1/prefill" ] || [ ! -x "$1/startup" ]; then
    echo "Expected one fresh pair of startup binaries." >&2
    exit 1
fi
python3 scripts/launch.py "$1" > "$out/launch.csv"
sh scripts/context.sh --startup > "$out/context.csv"
echo "Passed startup quality, generation recovery and stock Candle parity." >> "$out/summary.txt"
cat "$out/summary.txt" >&3
printf 'Complete. Results in %s\n' "$out" >&3
