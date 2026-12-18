# Metal vocabulary projection and greedy selection

**For repeated requests on this M4, use `metal-vocab`.** It increased median paired decoding throughput by **15.4%** over [metal-blocks](BLOCKS.md) and won all 64 pairs. The 127 timed Rust tree steps took 570 ms at the median, down from 653 ms. The CPU default and earlier Metal features remain available.

This experiment used the [verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M files](README.md#model-data), one Apple M4 with 24 GiB, Candle 0.11.1 and Rust 1.98. It targets batch size one and greedy decoding. The model's output matrix uses Q8_0. All eight bits of each weight and the original FP16 scales are preserved.

## Decoding after first text

| Prompt | Input tokens | Timed steps | metal-blocks tok/s | metal-vocab tok/s | Paired gain | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust addition | 42 | 29 | 192.0 | 223.4 | +15.59% | 16/16 |
| Rust binary search tree | 43 | 127 | 194.5 | 222.8 | +15.52% | 32/32 |
| Tree with repeated context | 1,054 | 95 | 173.3 | 195.5 | +13.37% | 16/16 |

The [paired benchmark](src/gemv_pairs.rs) loads both variants on one device, warms up each prompt and alternates which engine goes first. Each [session](benchmarks/vocab/pairs.csv) included 8 addition pairs, 16 tree pairs and 8 long-context pairs. Median paired gains were 15.22% and 15.45%. The repeat included a guard against an empty set of candidates. All 128 timed replies matched the [previous output hashes](decode-results.csv).

Each rate is the median for that build. Paired gain is the median of `control_us / candidate_us - 1` for adjacent replies. Absolute speeds varied between sessions. Timing starts at the first text callback and includes subsequent sampling, detokenization, any stop token and KV cleanup. The separate `first_us` column includes tokenization and prefill with an already loaded model. Median time to first text on the long prompt went from 718 to 708 ms.

## Memory and startup

The [single-request test](benchmarks/vocab/startup.csv) starts a fresh process for the addition prompt. One warmup per build preceded three measured processes each in rotating order. First text includes device setup, model verification, loading and prefill.

| Metal build | Median peak RSS | First text | Total |
| --- | ---: | ---: | ---: |
| Stock Candle | 1,840.7 MiB | 1,358 ms | 1,547 ms |
| metal-blocks | 818.2 MiB | 1,240 ms | 1,382 ms |
| metal-vocab | 823.5 MiB | 1,240 ms | 1,363 ms |

Peak RSS increased by 5.3 MiB over metal-blocks on this workload. The reduction from stock Candle was **55.3%**. Startup dominates this short request, so the total time improved by only 19 ms.

The [repeated-request test](benchmarks/vocab/loaded.csv) used four processes per build in alternating order. Each process loaded one model, then ran one warmup and three timed replies per prompt. Median peak RSS, counting each process once, went from **852.3 to 853.9 MiB**. The measurements overlap across processes. RSS measures the whole process and cannot isolate GPU memory. The two-model timing runs are excluded from these memory estimates.

All 72 timed replies matched the same hashes. Using the separate-process medians, throughput rose 15.6% on addition, 15.9% on the tree and 13.9% on the long prompt.

## How selection works

The [loader](src/vocab.rs) processes 128 rows at a time. It separates scales, high four bits and low four bits in each tile. The resulting 151,936 × 896 projection occupies the same 144,643,072 bytes as the original. The upload buffer is temporary. Only one copy of these weights remains on the device. For prompt chunks before the last one, [the model](src/qwen2.rs) fills the KV cache and skips the unused final normalization and projection.

The [Metal kernels](src/vocab.metal) select one token in four steps.

1. **Bound every score.** Read scales and high bits for all rows, a logical 76,575,744 weight bytes. The byte count comes from the layout. Physical memory traffic can differ. Each signed byte is `h + l`, with `h` a signed multiple of 16 and `0 ≤ l ≤ 15`. For activation `x` and scale `d`, the contribution is at most `(h + 7.5) × x × d + 7.5 × |x × d|`. The implementation increases the second coefficient to 7.625 and adds a per-row floor of 1e-20 for floating-point rounding.
2. **Set a cutoff.** Take the adjacent pair containing the highest upper bound and evaluate both full Q8_0 scores. The higher score is a lower bound on the winning score.
3. **Refine candidates.** Retain a pair if either bound meets or exceeds the cutoff. Reconstruct every signed byte in those rows, evaluate both full dot products and keep a local winner for each 64 rows. No fixed shortlist size is imposed.
4. **Select the token.** Reduce the 2,374 local winners on the GPU, breaking ties in favor of the lowest ID. After command completion the host reads one shared 32-bit ID. Streaming, cancellation and stop handling still require one CPU wait per generated token.

### Time spent on projection and selection

On [275 matched hidden vectors](benchmarks/vocab/head.csv), median wall time for the output projection, greedy selection and ID readback fell from **1.769 to 1.138 ms**. The median paired time reduction was **36.0%** and the new path won all 275 comparisons. The test alternates order and starts with the GPU synchronized after checking full scores. It excludes the transformer, final normalization, tokenizer and KV cleanup. This isolates the operation, so these times cannot simply be subtracted from streaming latency.

## Validation and limitations

The [score check](benchmarks/vocab/scores.csv) compared the full reconstructed projection with the previous Q8_0 kernel on 275 hidden vectors from the three timed prompts and a multilingual prompt. All **41,782,400 scores** matched with zero maximum absolute difference. Every selected ID agreed with the full argmax. The smallest observed margin between a computed upper bound and its full score was 4.062. These checks cover the tested vectors and hardware. The rounding margin is empirical.

The median refinement pass scored 12 rows, in addition to the two rows used to set the cutoff. The largest pass scored 25,446 rows on the multilingual prompt. A flat score distribution can force evaluation of the entire vocabulary and make this approach slower. A [three-bit screening simulation](benchmarks/vocab/three-bit.csv) left all 151,936 rows at the median, so the implementation uses four high bits. The simulation kept the same storage layout and measured candidate counts only.

The [synthetic tests](src/vocab.rs) cover byte reconstruction, invalid scales, ties across tiles, signed zero, negative scores, a near tie, the final token ID and nonfinite inputs. The [prefill test](src/gemv_pairs.rs) checks the first emitted token against metal-blocks for prompts of 127, 128, 129, 256 and 257 tokens. [Generation tests](tests/generation.rs) reuse an engine after cancellation, callback failure and length limits.

Against [stock Candle](src/lib.rs), the full model agreed on all five greedy choices at 128, 256, 285, 286 and 287 tokens. The maximum absolute logit difference was 0.00001264. That comparison also includes the earlier transformer kernel changes. Different prompts or hardware may produce other results.

## Other kernels tested

A [68-configuration sweep](benchmarks/vocab/wide.csv) on the actual output matrix and a fixed synthetic input varied tile layout, rows per SIMD group, bytes per lane, reduction and threadgroup width. All cases selected token 5922. The first sweep used 8 shuffled rounds of 12 projections. The [eight finalists](benchmarks/vocab/sweep.csv) ran for 48 rounds of 10. Times in microseconds include synchronization once per batch, divided by the batch size. They exclude token readback.

The `layout` column uses 0 for GGUF, 1 for 128-row tiles with separate scales and 2 for 16-row panels. The `fold` column uses 0 for a separate custom scan, 1 for one winner per SIMD group, 2 for one per threadgroup and 3 for the previous projection plus Candle argmax. Each SIMD group has 32 lanes. The fastest median came from layout 1, two rows, eight bytes, fold 2 and eight groups. It took 1,601 µs versus 1,676 µs for the control and won 40 of 48 rounds.

The [full Q8_0 tiled version](benchmarks/vocab/tiled.csv) gained just 0.39% in actual decoding and won 17/32 pairs. [Direct ID readback](benchmarks/vocab/direct.csv) brought that to 0.76% and 18/32 wins. A separate [readback test](benchmarks/vocab/readback.csv) timed six synchronous selections per sample over 128 pairs and found a 2.30% median throughput gain for that operation. The large gain came from reducing weight reads. The [first split-bit implementation](benchmarks/vocab/planes.csv) gained 13.81% in decoding before vectorizing bounds and scanning pairs. These exploratory runs are excluded from the final 64 pairs.

## Reproduction

Run from the project root with local model files and cached dependencies on macOS. Use an idle GPU and run the commands sequentially. The paired decoding runs and the two shell scripts used a sandbox that disabled networking and subprocess creation for the measured engines. The score test writes `target/vocab-scores.csv` and `target/vocab-head.csv`. Save `target/vocab-pairs.csv` before repeating a session.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --release --offline --locked --features metal-vocab -- --include-ignored --skip paired_metal_decode --test-threads=1
cargo test --release --offline --locked --features reference,metal-vocab --lib match_stock -- --ignored --nocapture
cargo test --release --offline --locked --features metal-vocab --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --vocab > target/vocab-memory.csv
sh scripts/decode.sh --vocab > target/vocab-loaded.csv
```
