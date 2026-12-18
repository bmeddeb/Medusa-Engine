#!/bin/sh
# macOS. Compare --gemv, --kquants, --blocks, --vocab or --attention with its predecessor, or pass a prior executable.
set -eu
export CARGO_TARGET_DIR="$PWD/target"
out="$CARGO_TARGET_DIR/decode"
mkdir -p "$out"
build_decode() {
    cargo build --locked --offline --release --example decode --features "$1"
    cp "$CARGO_TARGET_DIR/release/examples/decode" "$out/$2"
}
candidate=packed
case "${1:-}" in
    --attention)
        control=vocab
        candidate=attention
        build_decode metal-vocab "$control"
        build_decode metal-attention "$candidate" ;;
    --vocab)
        control=blocks
        candidate=vocab
        build_decode metal-blocks "$control"
        build_decode metal-vocab "$candidate" ;;
    --blocks)
        control=kquants
        candidate=blocks
        build_decode metal-kquants "$control"
        build_decode metal-blocks "$candidate" ;;
    --kquants)
        control=gemv
        candidate=kquants
        build_decode metal-gemv "$control"
        build_decode metal-kquants "$candidate" ;;
    --gemv)
        control=packed
        candidate=gemv
        build_decode metal "$control"
        build_decode metal-gemv "$candidate" ;;
    "")
        control=reference
        build_decode reference,metal "$control"
        build_decode metal "$candidate" ;;
    *)
        control=baseline
        cp "$1" "$out/$control"
        build_decode metal "$candidate" ;;
esac

profile='(version 1) (allow default) (deny network*) (deny process-fork)'
printf 'run,variant,peak_rss_bytes,case,trial,prompt_tokens,steps,elapsed_us,tokens_per_s,sha256\n'
for run in 1 2 3 4; do
    case "$run" in
        1|3) order="$control $candidate" ;;
        2|4) order="$candidate $control" ;;
    esac
    for name in $order; do
        stats="$out/$name.stats"
        results="$out/$name.csv"
        /usr/bin/env -i PATH="" RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
            /usr/bin/time -l /usr/bin/sandbox-exec -p "$profile" "$out/$name" \
            "$PWD/models/qwen-coder" > "$results" 2> "$stats" \
            || { cat "$stats" >&2; exit 1; }
        rss=$(awk '/maximum resident set size/ { print $1 }' "$stats")
        test -n "$rss"
        # Require the same prompts, decode counts and output hashes every time.
        cut -d, -f1-4,7 "$results" > "$out/current"
        if [ "$run" = 1 ] && [ "$name" = "$control" ]; then
            cp "$out/current" "$out/expected"
        fi
        cmp "$out/current" "$out/expected" >&2
        awk -F, -v prefix="$run,$name,$rss," '$2 != 0 { print prefix $0 }' "$results"
    done
done
