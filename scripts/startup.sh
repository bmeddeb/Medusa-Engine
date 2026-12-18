#!/bin/sh
# macOS. Run from the project root with the verified model in models/qwen-coder.
# Each invocation gets a fresh process. Filesystem and shader caches are shared.
set -eu
export CARGO_TARGET_DIR="$PWD/target"
mkdir -p "$CARGO_TARGET_DIR"
out=$(mktemp -d "$CARGO_TARGET_DIR/startup.XXXXXXXX")
printf 'Startup binaries, replies and raw timings in %s\n' "$out" >&2
for model in prefill startup; do
    cargo build --release --locked --offline --features "metal-$model"
    cp "$CARGO_TARGET_DIR/release/medusa-engine" "$out/$model"
done

profile='(version 1) (allow default) (deny network*) (deny process-fork)'
printf 'case,phase,pair,order,variant,prompt_tokens,generated_tokens,finish,device_ms,load_ms,first_ms,total_ms,wall_s,binary_bytes,peak_rss_bytes,peak_footprint_bytes,sha256\n'
for task in short context; do
    case "$task" in
        short)
            prompt='Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.'
            input=42 limit=64 generated=30 finish=Stop pairs=6
            expected=1610463765e63c25d15715fc17e168f16da3f4cdc62b2e97687af7dac1841cd0 ;;
        context)
            tree='Write a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests.'
            prompt=$(awk -v tree="$tree" 'BEGIN { for (i=0;i<1010;i++) printf " context"; printf "\n%s", tree }')
            input=1054 limit=16 generated=16 finish=Limit pairs=3
            # The 16-token prefill fixture plus the CLI's trailing newline.
            expected=942f8ee52e23a58c77ec8bcdfe5484011c537bdbc0e64ade9e05254982cec0aa ;;
    esac
    pair=0
    while [ "$pair" -le "$pairs" ]; do
        phase=measured
        if [ "$pair" -eq 0 ]; then phase=initial; fi
        case $((pair % 2)) in
            0) models="prefill startup" ;;
            1) models="startup prefill" ;;
        esac
        order=0
        for model in $models; do
            order=$((order + 1))
            exe="$out/$model"
            stats="$out/$task-$pair-$model.stats"
            reply="$out/$task-$pair-$model.txt"
            /usr/bin/env -i PATH="" RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
                /usr/bin/time -l /usr/bin/sandbox-exec -p "$profile" "$exe" \
                "$PWD/models/qwen-coder" "$prompt" "$limit" > "$reply" 2> "$stats" \
                || { cat "$stats" >&2; exit 1; }
            if [ "$task" = short ]; then cmp tests/add.txt "$reply" >&2; fi
            hash=$(shasum -a 256 < "$reply")
            hash=${hash%% *}
            if [ "$hash" != "$expected" ]; then
                printf 'Unexpected SHA-256 %s for %s\n' "$hash" "$reply" >&2
                exit 1
            fi
            bytes=$(stat -f %z "$exe")
            awk -v task="$task" -v phase="$phase" -v pair="$pair" -v order="$order" \
                -v model="$model" -v bytes="$bytes" -v hash="$hash" \
                -v input="$input" -v generated="$generated" -v finish="$finish" '
                BEGIN { OFS="," }
                $2 == "real" { wall=$1 }
                /maximum resident set size/ { rss=$1 }
                /peak memory footprint/ { footprint=$1 }
                /^device=/ {
                    records++
                    for (i=1;i<=NF;i++) {
                        split($i, field, "=")
                        m[field[1]]=field[2]
                    }
                }
                END {
                    if (records != 1 || m["device"] != "metal" || m["model"] != model ||
                        m["input"] != input || m["generated"] != generated || m["finish"] != finish ||
                        !wall || !rss || !footprint) exit 1
                    # All four CLI times are cumulative from before device setup.
                    split("device_ms load_ms first_ms total_ms", keys, " ")
                    for (i=1;i<=4;i++) {
                        t=m[keys[i]]
                        if (t !~ /^[0-9]+$/ || t+0 < previous) exit 1
                        previous=t+0
                    }
                    print task,phase,pair,order,model,input,generated,finish,m["device_ms"],m["load_ms"],m["first_ms"],m["total_ms"],wall,bytes,rss,footprint,hash
                }
            ' "$stats" || { cat "$stats" >&2; exit 1; }
        done
        pair=$((pair + 1))
    done
done
