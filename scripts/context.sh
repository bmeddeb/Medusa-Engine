#!/bin/sh
# macOS. Each fresh process loads one model and runs all three prompts once.
set -eu
export CARGO_TARGET_DIR="$PWD/target"
case "${1:-}" in
    "") control=vocab; candidate=attention; extra=""; dir=context ;;
    --kv16|--prefill|--startup)
        if [ "$1" = --startup ]; then
            control=prefill
            candidate=startup
        elif [ "$1" = --prefill ]; then
            control=kv16
            candidate=prefill
        else
            control=attention
            candidate=kv16
        fi
        dir="context-$candidate"
        extra=",finish,metal_after_load_bytes,metal_first_bytes,peak_footprint_bytes"
        # The example's --kv16 argument enables allocation and finish columns.
        # The compiled feature determines which implementation runs.
        set -- --kv16 ;;
    *) echo "usage: sh scripts/context.sh [--kv16|--prefill|--startup]" >&2; exit 2 ;;
esac
out="$CARGO_TARGET_DIR/$dir"
mkdir -p "$out"
for name in "$control" "$candidate"; do
    cargo build --locked --offline --release --example context --features "metal-$name"
    cp "$CARGO_TARGET_DIR/release/examples/context" "$out/$name"
done

profile='(version 1) (allow default) (deny network*) (deny process-fork)'
printf 'run,variant,peak_rss_bytes,prompt_tokens,generated_tokens,steps,load_us,first_us,decode_us,total_us,tokens_per_s,sha256%s\n' "$extra"
for run in 1 2 3; do
    case "$run" in
        1|3) order="$control $candidate" ;;
        2) order="$candidate $control" ;;
    esac
    for name in $order; do
        stats="$out/$name-$run.stats"
        results="$out/$name-$run.csv"
        /usr/bin/env -i PATH="" RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
            /usr/bin/time -l /usr/bin/sandbox-exec -p "$profile" "$out/$name" \
            "$PWD/models/qwen-coder" "$@" > "$results" 2> "$stats" \
            || { cat "$stats" >&2; exit 1; }
        rss=$(awk '/maximum resident set size/ { print $1 }' "$stats")
        test -n "$rss"
        # The KV16 experiment allows rounding changes. Subsequent variants
        # must reproduce the control output and finish reason.
        if [ "$candidate" != kv16 ]; then
            cut -d, -f1-3,9-10 "$results" > "$out/current"
            if [ "$run" = 1 ] && [ "$name" = "$control" ]; then
                cp "$out/current" "$out/expected"
            fi
            cmp "$out/current" "$out/expected" >&2
        fi
        # Peak RSS, peak footprint and load time apply to the whole process.
        suffix=""
        if [ -n "$extra" ]; then
            footprint=$(awk '/peak memory footprint/ { print $1 }' "$stats")
            test -n "$footprint"
            suffix=",$footprint"
        fi
        awk -v prefix="$run,$name,$rss," -v suffix="$suffix" '{ print prefix $0 suffix }' "$results"
    done
done
