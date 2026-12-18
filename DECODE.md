# Metal decoding on the M4 · 17 December 2026

On this M4 the biggest gain came with a 1,054-token prompt. The optimized engine produced **117.4 tokens/s** after the first token, up from **71.0 tokens/s** on the previous packed implementation. The 128-token completion on a short prompt gave mixed results.

| Workload | Input tokens | Timed steps | Previous packed | Optimized | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust addition function | 42 | 29 | 139.3 tok/s | 159.4 tok/s | +14% |
| Binary search tree | 43 | 127 | 108.5 tok/s | 102.7 tok/s | −5% |
| Tree with repeated context | 1,054 | 95 | 71.0 tok/s | 117.4 tok/s | +65% |

These are medians of 12 measured replies per cell in the [alternating process trials](decode-results.csv). The median of four process peaks was 839.2 MiB RSS before and 842.1 MiB after (+0.34%). This workload runs the long prompt last. Candle resets the cache contents after each turn but retains its high-water capacity for the next allocation.

### Why the tree result is mixed

Across separate processes the median rate for this prompt ranged from 90 to 157 tokens/s on the optimized build. To check the 5% slowdown, a second test kept both models loaded on one Metal device, warmed each up once, then alternated which engine went first in each of [16 pairs](paired-code.csv). The optimized engine was faster in 16 of 16 pairs. The two medians were 129.3 and 150.5 tokens/s (+16%). All 32 replies matched the original hash.

The paired test puts the two timed requests closer together. It also changes memory pressure by keeping both models loaded. Treat the speedup for this prompt as workload dependent. Only separate processes were used for the memory comparison.

### Fresh-process check

On the original 42-token task, peak RSS was **55% lower than stock Candle**. The previous packed build measured 821 MiB in the [first experiment](BENCHMARK.md), about 5 MiB below the new build. In the [new trials](startup-results.csv), the optimized build also finished the reply sooner than stock on all three runs.

| Metal implementation | Peak RSS | First text | After first text | Total |
| --- | ---: | ---: | ---: | ---: |
| Stock Candle | 1,841 MiB | 1,352 ms | 190 ms | 1,542 ms |
| Optimized Medusa-Engine | 826 MiB | 1,227 ms | 173 ms | 1,400 ms |

These medians include file verification and load in first-text and total time. First-ever Metal shader compilation can add substantial time. The warm benchmarks exclude it.

## Implementation

- **Single-token attention.** Candle’s Metal SDPA kernel reads both KV heads directly from their padded cache views. Each head serves seven queries. This removes two full-prefix copies per layer per step, plus the intermediate score and softmax tensors. The single query can see every stored position. CPU attention and multi-token prefill still use the grouped implementation with masking where needed.
- **Paired projections.** On both CPU and Metal the loader stacks the original quantized rows for query/key and gate/up in pairs. One matrix multiply computes each pair. Query and key also share a bias addition and rotary pass before splitting into views. Values stay separate because the pinned model varies their quantization by layer.
- **Memory.** Embeddings remain in Q5_0, the output matrix stays Q8_0, and the F32 KV cache grows in 256-token blocks. No second set of model weights is kept. The context cap remains 4,096 tokens. The loader verifies both files before reading projection offsets.

## Reproduce

Run from the project root on macOS with the verified files and cached dependencies.

```sh
# Stock Candle versus current one on a clean build
sh scripts/decode.sh > stock-comparison.csv
# Separate fresh-process check of startup and memory on both devices
sh scripts/compare.sh > startup.csv
```

The historical comparisons below require the original machine's saved binaries.

```sh
# Previous packed implementation versus current one on the original machine
sh scripts/decode.sh target/pre-optimization-decode > before-after.csv
# Rerun the two frozen builds together for the tree case only
RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false ./target/pre-optimization-pairs > pairs.csv
```

The first command uses a local release build of the [timing example](examples/decode.rs) linked against the original packed implementation. The second runs a frozen diagnostic containing both versions. Both binaries and the diagnostic sources under `target/metal-trial/` are local, ignored by Git and removed by `cargo clean`. To compare future changes, save `target/decode/packed` under another name before editing and pass that path to the script. The [original experiment](BENCHMARK.md) describes the older packed model and the stock reference.

The [Metal harness](scripts/decode.sh) alternates order over four pairs of fresh processes. Each process loads the same pinned Qwen2.5-Coder-0.5B-Instruct Q4_K_M once and runs all three cases. For each prompt it checks that the first sampled token emits text, warms up once and times three complete replies. The timer starts in the first callback and ends when the engine returns. It includes subsequent sampling, detokenization and cache cleanup. It excludes loading, prompt processing, the first token and first-use shader compilation. The short case counts the final stop token. The longer cases intentionally stop at the requested limit.

The CSV repeats each process’s peak RSS on its nine rows. Count it once per process. RSS includes loading, warmups and all cases and cannot isolate GPU allocations. All measurements used stripped release builds, Candle 0.11.1, a 24 GiB Apple M4, four Rayon threads, an empty PATH and a macOS sandbox denying network and subprocess creation.

## Correctness

All 72 replies in the main comparison matched the baseline output hashes for their respective prompts. The [Metal attention test](src/qwen2.rs) checks the grouped implementation against direct cache reads at nine lengths from 1 to 4,096, including both sides of the 1,024-token kernel change. The [model comparison](src/lib.rs) checks the entire vocabulary at five positions through token 287. Maximum absolute logit error versus stock Candle was zero on CPU and 0.00001526 on Metal. All five next-token selections matched. Small floating-point differences may still change other greedy completions.
