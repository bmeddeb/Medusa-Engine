# Fused transformer blocks on the M4

**Use `metal-blocks` for repeated requests on this M4.** Across 64 matched reply pairs, it improved median decoding throughput by **9.8%** over [metal-kquants](KQUANTS.md) and won 62 times. For the Rust binary search tree, the median time for the last 127 steps fell from 818 to 731 ms. The feature is opt-in.

These results cover one Apple M4 with 24 GiB, Rust 1.98, Candle 0.11.1 and the [verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M files](README.md#model-data). Both paths use batch size one, greedy decoding, FP32 activations and the original quantized weights.

## Paired decoding

| Prompt | Input tokens | Timed steps | metal-kquants tok/s | metal-blocks tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust addition | 42 | 29 | 169.1 | 180.0 | +9.02% | 16/16 |
| Binary search tree | 43 | 127 | 155.2 | 173.6 | +10.05% | 32/32 |
| Tree with repeated context | 1,054 | 95 | 146.4 | 157.3 | +9.90% | 14/16 |

The [paired test](src/gemv_pairs.rs) alternated which engine went first on one device. Each session measured 8 short pairs, 16 tree pairs and 8 long-context pairs after warmup. The first session gained 10.28% and the repeat gained 8.85%. All [128 timed replies](benchmarks/blocks/pairs.csv) matched the [previous output hashes](decode-results.csv).

The rate columns show separate medians. For paired gain, divide each control time by the adjacent candidate time, subtract one and take the median. This keeps changes in absolute speed between runs from dominating the comparison. Timing begins at the first text callback and includes subsequent sampling, detokenization, the short prompt's stop token and KV cleanup. Prompt processing and model load fall outside this interval.

## Memory and startup

The [fresh-process test](benchmarks/blocks/startup.csv) ran the addition prompt with one warmup per build followed by three measured processes each, rotating order. The table gives medians. First text includes device setup, model verification, loading and prefill.

| Metal build | Peak RSS | First text | Total |
| --- | ---: | ---: | ---: |
| Stock Candle | 1,840.1 MiB | 1,392 ms | 1,602 ms |
| metal-kquants | 820.3 MiB | 1,250 ms | 1,418 ms |
| metal-blocks | 820.3 MiB | 1,280 ms | 1,435 ms |

This preserves the **55.4% reduction in peak RSS** versus stock Candle. The 17 ms increase in total time for this short request suggests little benefit from the new path when starting a process for every prompt.

The [repeated-request test](benchmarks/blocks/loaded.csv) used four fresh processes per build, alternating order. Each process loaded one model and ran a warmup plus three timed replies for each prompt. Counting each process peak once, median RSS was **856.7 MiB for metal-kquants and 852.3 MiB for metal-blocks**. RSS includes CPU allocations and cannot isolate GPU memory. The two-model paired runs are excluded from these memory estimates.

All 72 timed replies matched previous hashes. In this separate-process test, median throughput rose 14.1% on addition, 14.6% on the tree and only 0.3% on the long context. Absolute rates varied widely across processes. The adjacent pairs control better for that drift, but the long-context gain was less consistent across test methods.

## What changed in each layer

The [decoder](src/blocks.rs) reuses one set of scratch buffers across all 24 layers. It still uses Candle’s Metal queue, tracked buffer bindings, and one- or two-pass vector attention. The [new kernels](src/blocks.metal) share the [packed dot products](src/gemv.metal) with the earlier implementation.

| Work per block | Previous dispatches | Fused dispatches |
| --- | ---: | ---: |
| Input RMS normalization | 1 | 1 |
| Q/K and V projections, both bias additions, rotary position encoding and two KV writes | 7 | 1 |
| Attention below 1,024 keys | 1 | 1 |
| Attention output projection | 1 | 1 |
| Residual addition and feed-forward RMS normalization | 2 | 1 |
| Gate and up projections, SiLU and multiplication | 3 | 1 |
| Down projection with residual addition | 1 | 1 |
| **Total** | **16** | **7** |

At 1,024 keys and above, attention adds one dispatch to each path. During prefill, the existing multi-token matrix kernels fill the same cache used by single-token decoding. Each layer holds its two key heads and two value heads in one allocation. Capacity grows in 256-token increments. Only the initialized prefix is copied during growth and the turn releases its cache on exit.

### Dispatch and synchronization measurements

A separate [instrumented run](benchmarks/blocks/calls.csv) counted Metal API calls from the input ID through greedy sampling and scalar readback. Counters ran in a temporary copy of Candle’s Metal backend. The project and timing binaries use unmodified dependencies. The table shows median calls per step, including embedding, final normalization, vocabulary projection and argmax. Cache growth is separated from steady decoding.

| Keys | Samples per build | Compute dispatches | Buffer barriers | Command buffer commits | CPU waits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 1,024 | 12 | 388 → 172 | 332 → 168 | 8 → 4 | 1 → 1 |
| At least 1,024 | 10 | 412 → 196 | 356 → 192 | 8 → 4 | 1 → 1 |
| Growth at 257 | 1 | 484 → 196 | 403 → 168 | 11 → 4 | 1 → 1 |
| Growth at 1,025 | 1 | 508 → 220 | 427 → 192 | 11 → 4 | 1 → 1 |

For each build the probe prefills 43, 255, 1,022 or 1,054 repeated IDs, then samples six steps from each prefix. Token IDs agreed in every case. The CSV also records GPU fence waits, which vary with command completion. Counts measure work encoded through the API. They do not measure time spent stalled. Each path still reads back the selected ID once per token for stop detection, text streaming and cancellation.

## Submission schedule

Candle reuses its compute encoder and normally commits a command buffer after 50 encoder acquisitions. Batch size affects how soon the GPU can start work. One acquisition for a whole layer kept all 24 layers in a single command buffer for a typical decode step. The selected schedule acquires a guard for each of seven stages. This lets Candle submit work while the CPU encodes later layers. Both passes of long-context attention use the same guard.

In the [schedule test](benchmarks/blocks/schedule.csv), one loaded engine generated the tree reply with all three schedules. After warmup, 12 rounds covered all six execution orders twice. The median rates were 145.3 tok/s with one acquisition per layer, 155.8 with three and 161.0 with seven. Seven beat one in every round and three in 8 of 12. The [earlier three-stage pilot](benchmarks/blocks/pilot.csv) is excluded from the final 64 pairs.

## Correctness

The [cache boundary test](src/gemv_pairs.rs) alternates prefill and direct KV writes, crosses 256 and 1,024 tokens, then resets the cache and starts again. All 16 next-token choices agreed with metal-kquants. Maximum absolute logit difference was 0.00003434. A separate test verified both KV heads through the 4,096-token limit and rejected overflow. The [stock Candle check](src/lib.rs) compared all vocabulary scores at 128, 256, 285, 286 and 287 tokens. All five greedy choices agreed, with maximum absolute error 0.00001264. Different reduction orders can still affect other prompts.

## Reproduction

Use cached dependencies and local model files from the project root on macOS. Run comparisons sequentially on an idle GPU. The recorded timings used the default Candle submission threshold, four Rayon threads and a sandbox denying network access and subprocesses.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --release --offline --locked --features metal-blocks -- --include-ignored --skip paired_metal_decode --test-threads=1
cargo test --release --offline --locked --features reference,metal-blocks --lib match_stock -- --ignored --nocapture

# Preserve target/block-pairs.csv before running a second session.
cargo test --release --offline --locked --features metal-blocks --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --blocks > target/blocks-memory.csv
sh scripts/decode.sh --blocks > target/blocks-loaded.csv
```
