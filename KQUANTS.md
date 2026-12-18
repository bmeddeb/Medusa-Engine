# Q4_K and Q6_K feed-forward decoding on the M4

**The fused kernels made decoding 1.8% faster in the median matched pair.** They won 51 of 64 pairs against [metal-gemv](GEMV.md). For the binary search tree, the median time after first text fell from 749 to 730 ms. The improvement varied between sessions. Keep `metal-kquants` opt-in for this checkpoint.

The measurements use a 24 GiB Apple M4, Rust 1.98, Candle 0.11.1 and the [verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M files](README.md#model-data). Both builds use greedy decoding, packed embeddings, grouped attention, and custom Q5_0 and Q8_0 kernels.

## Decoding results

The table shows median tokens per second across two runs. For each pair, the gain is the control's elapsed time divided by the candidate's elapsed time, minus one. The median of these ratios keeps adjacent measurements together. It can differ from the ratio of the two column medians.

| Prompt | Input tokens | Timed steps | metal-gemv | metal-kquants | Median paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust addition | 42 | 29 | 164.6 | 167.7 | +1.85% | 13/16 |
| Binary search tree | 43 | 127 | 169.6 | 173.9 | +1.67% | 27/32 |
| Tree with repeated context | 1,054 | 95 | 148.9 | 152.1 | +1.85% | 11/16 |

The [paired benchmark](src/gemv_pairs.rs) warmed up each prompt and alternated which model ran first on one Metal device. The first session gained 2.80% and the repeat gained 0.83%. The candidate won 22 of 32 pairs when it ran first and 29 of 32 when it ran second. Each session had 8 short pairs, 16 tree pairs and 8 longer-context pairs. The [128 timed replies](benchmarks/kquants/pairs.csv) cover decoding after the first text callback through KV cleanup, including detokenization and the short reply's stop token. Loading, compilation and prompt processing are outside the timer.

## Memory and startup

The [short-request run](benchmarks/kquants/startup.csv) used one fresh process per request, one warmup per build, then three measured runs in rotating order. Each column is a median. The clock starts before device creation, checksum verification and loading.

| Metal build | Peak RSS | First text | Total |
| --- | ---: | ---: | ---: |
| Stock Candle | 1,841.2 MiB | 1,386 ms | 1,584 ms |
| metal-gemv | 824.3 MiB | 1,271 ms | 1,439 ms |
| metal-kquants | 821.0 MiB | 1,302 ms | 1,468 ms |

The new build retained **55.4% lower peak RSS than stock Candle**. The 3.3 MiB difference between the packed builds is small. The new build took 29 ms longer overall than metal-gemv on this short request. The paired decode gain does not guarantee lower one-shot latency.

The [multi-request run](benchmarks/kquants/loaded.csv) measured four processes per build. Each kept one model loaded for all three prompts, with a warmup and three timed replies per prompt. Counting each process peak once, median RSS was **860.6 MiB for metal-gemv and 862.7 MiB for metal-kquants**. The ranges overlapped. RSS includes CPU allocations and cannot isolate GPU memory. The two-model timing process is excluded from memory comparisons.

In those separate processes, median throughput rose 3.0% on addition, 4.4% on the tree and 3.6% with repeated context. This comparison leaves a larger gap between measurements of the same prompt. The paired test above gives a more direct comparison.

## How the kernels work

Each of the 24 feed-forward blocks projects 4,864 FP32 activations down to 896 outputs. The [Metal kernels](src/down.metal) read 19 consecutive GGUF blocks of 256 weights per output row. They accumulate in FP32 and add the residual after the SIMD reduction. That saves a separate addition dispatch per layer, or 24 per single-token forward pass. The [dispatcher](src/gemv.rs) shares the same packed weight buffer with Candle for multi-token prefill. It does not retain a second weight layout.

| Format | Layers | Rows per SIMD group | Lanes per block | Candle | Custom | Throughput gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 12 | 2 | 16 | 35.00 µs | 32.89 µs | +6.42% |
| Q6_K | 12 | 1 | 8 | 44.98 µs | 42.01 µs | +7.07% |

These timings isolate matrix-vector multiplication **before residual fusion**. Both winners use two 32-lane SIMD groups per threadgroup. Q4_K reuses input sums across two rows and extracts the 6-bit scales and minima from the header. Q6_K reads its 210-byte blocks with two-byte alignment, combines the two bit planes into signed values scaled by four, then divides once after reduction.

The [two sweeps](benchmarks/kquants/sweep.csv) tested 36 layouts per format against Candle on all 12 separate matrices of each type. Each round used 12 passes over those matrices with a fixed synthetic FP32 vector. We synchronized before and after each batch, divided elapsed time by 144 and took the median of 18 timed batches per layout. Each sweep shuffled the layouts and discarded a warmup round. Zero rows, lanes and groups identify Candle. The selected layouts won both sweeps. Their maximum absolute errors against Candle were 0.00000239 for Q4_K and 0.00000096 for Q6_K, rounded up.

The [unfused decoder](benchmarks/kquants/unfused.csv) improved by only 0.62% in the median pair and won 18 of 32. A [direct comparison](benchmarks/kquants/fusion.csv) on the tree prompt measured a further 1.84% median gain from adding the residual in the shader, with 12 wins out of 16. The final paired results above measure the combined change directly.

## Correctness

All measured reply hashes matched the [previous fixtures](decode-results.csv). The [full-model test](src/lib.rs) checked every vocabulary score against stock Candle at 128, 256, 285, 286 and 287 tokens. The largest absolute logit difference was 0.00001812 and all five next-token choices agreed. Other prompts can diverge because the reductions change floating-point summation order. Synthetic tests cover signed scales, packed minima, block boundaries, sliced buffers, multi-token fallback and invalid matrix sizes.

## Reproduce the installed comparison

Run from the project root on macOS with cached dependencies, local weights and an idle GPU. Run timing and memory separately. The recorded benchmark processes ran with network access and subprocess creation disabled.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --release --offline --locked --features metal-kquants -- --include-ignored --skip paired_metal_decode --test-threads=1
cargo test --release --offline --locked --features reference,metal-kquants --lib match_stock -- --ignored --nocapture

# Save target/kquants-pairs.csv before running another session.
cargo test --release --offline --locked --features metal-kquants --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --kquants > target/kquants-memory.csv
sh scripts/decode.sh --kquants > target/kquants-loaded.csv
```
