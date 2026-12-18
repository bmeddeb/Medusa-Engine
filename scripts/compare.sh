#!/bin/sh
# macOS only. Run from the project root with verified local weights.
set -eu
export CARGO_TARGET_DIR="$PWD/target"
out=$CARGO_TARGET_DIR/compare
mkdir -p "$out"
devices="cpu metal"
builds="reference-metal packed-metal reference-cpu packed-cpu"
if [ "${1:-}" = "--gemv" ]; then
    devices=metal
    builds="reference-metal packed-metal gemv-metal"
elif [ "${1:-}" = "--kquants" ]; then
    devices=metal
    builds="reference-metal gemv-metal kquants-metal"
elif [ "${1:-}" = "--blocks" ]; then
    devices=metal
    builds="reference-metal kquants-metal blocks-metal"
elif [ "${1:-}" = "--attention" ]; then
    devices=metal
    builds="reference-metal vocab-metal attention-metal"
elif [ "${1:-}" = "--kv16" ]; then
    devices=metal
    builds="reference-metal attention-metal kv16-metal"
elif [ "${1:-}" = "--prefill" ]; then
    devices=metal
    builds="reference-metal kv16-metal prefill-metal"
elif [ "${1:-}" = "--vocab" ]; then
    devices=metal
    builds="reference-metal blocks-metal vocab-metal"
fi
for name in $builds; do
    case "$name" in
        reference-metal) features=reference,metal ;;
        packed-metal) features=metal ;;
        gemv-metal) features=metal-gemv ;;
        kquants-metal) features=metal-kquants ;;
        blocks-metal) features=metal-blocks ;;
        vocab-metal) features=metal-vocab ;;
        attention-metal) features=metal-attention ;;
        kv16-metal) features=metal-kv16 ;;
        prefill-metal) features=metal-prefill ;;
        reference-cpu) features=reference ;;
        packed-cpu) features='' ;;
    esac
    cargo build --release --locked --offline --features "$features"
    cp "$CARGO_TARGET_DIR/release/medusa-engine" "$out/$name"
done

prompt='Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.'
profile='(version 1) (allow default) (deny network*) (deny process-fork)'
printf 'trial,variant,binary_bytes,peak_rss_bytes,first_ms,total_ms\n'
for device in $devices; do
    for trial in 0 1 2 3; do
        case "${1:-}:$trial" in
            --gemv:0|--gemv:1) order="reference packed gemv" ;;
            --gemv:2) order="packed gemv reference" ;;
            --gemv:3) order="gemv reference packed" ;;
            --kquants:0|--kquants:1) order="reference gemv kquants" ;;
            --kquants:2) order="gemv kquants reference" ;;
            --kquants:3) order="kquants reference gemv" ;;
            --blocks:0|--blocks:1) order="reference kquants blocks" ;;
            --blocks:2) order="kquants blocks reference" ;;
            --blocks:3) order="blocks reference kquants" ;;
            --vocab:0|--vocab:1) order="reference blocks vocab" ;;
            --vocab:2) order="blocks vocab reference" ;;
            --vocab:3) order="vocab reference blocks" ;;
            --attention:0|--attention:1) order="reference vocab attention" ;;
            --attention:2) order="vocab attention reference" ;;
            --attention:3) order="attention reference vocab" ;;
            --kv16:0|--kv16:1) order="reference attention kv16" ;;
            --kv16:2) order="attention kv16 reference" ;;
            --kv16:3) order="kv16 reference attention" ;;
            --prefill:0|--prefill:1) order="reference kv16 prefill" ;;
            --prefill:2) order="kv16 prefill reference" ;;
            --prefill:3) order="prefill reference kv16" ;;
            *:0|*:2) order="reference packed" ;;
            *) order="packed reference" ;;
        esac
        for model in $order; do
            name=$model-$device
            exe=$out/$name
            stats=$out/$name.stats
            /usr/bin/env -i PATH="" RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
                /usr/bin/time -l /usr/bin/sandbox-exec -p "$profile" "$exe" \
                "$PWD/models/qwen-coder" "$prompt" 64 > "$out/$name.txt" 2> "$stats" \
                || { cat "$stats" >&2; exit 1; }
            grep -q "device=$device model=$model input=42 generated=30 finish=Stop" "$stats"
            cmp tests/add.txt "$out/$name.txt" >&2
            # First trial warms shader and filesystem caches.
            [ "$trial" != 0 ] || continue
            awk -v trial="$trial" -v name="$name" -v bytes="$(stat -f %z "$exe")" '
                /maximum resident set size/ { rss=$1 }
                /^device=/ {
                    for (i=1;i<=NF;i++) {
                        split($i,pair,"=")
                        metric[pair[1]]=pair[2]
                    }
                }
                END {
                    if (!rss || !metric["first_ms"] || !metric["total_ms"]) exit 1
                    print trial "," name "," bytes "," rss "," metric["first_ms"] "," metric["total_ms"]
                }
            ' "$stats"
        done
    done
done
