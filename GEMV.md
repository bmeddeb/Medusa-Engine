# Quantized matrix-vector kernels on the M4

**Use `metal-gemv` for repeated requests on the tested M4.** The custom kernels improved median decoding throughput by 7–8% over the existing packed Metal engine on all three prompts. They were faster in all 64 timed pairs across two sessions. For one short request including model load, total latency was effectively unchanged.

The experiment is opt-in. The `metal` feature keeps Candle’s kernels as a control. Both paths use the existing [packed embeddings and attention](DECODE.md), the same SHA-256-verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M, and greedy decoding. These measurements cover one 24 GiB Apple M4 with Rust 1.98 and Candle 0.11.1.

## Paired decoding

Each entry shows median tokens per second, with the existing Metal path first. The last column compares the two medians in the repeat session.

| Prompt | Input tokens | Timed steps | First session | Repeat session | Repeat gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust addition | 42 | 29 | 136.2 → 146.9 | 169.4 → 183.0 | +8.0% |
| Binary search tree | 43 | 127 | 136.7 → 146.9 | 153.4 → 165.6 | +8.0% |
| Tree with repeated context | 1,054 | 95 | 126.9 → 136.0 | 149.4 → 160.3 | +7.3% |

The [paired test](src/gemv_pairs.rs) keeps both engines loaded on one device, warms up each case and alternates which implementation goes first. Each session measures 8 short pairs, 16 tree pairs and 8 long-context pairs. For example, the median time for the last 127 steps of the tree reply fell from 828 to 767 ms in the repeat. Absolute rates moved between sessions, so compare each engine with its same-session control. See the [128 measured replies](benchmarks/gemv/pairs.csv).

Timing starts on the first text callback after verifying each case produces text on the first token. It includes subsequent sampling, detokenization and KV cleanup. The short case includes the stop token. The other cases reach their generation limits. Verification, loading, prompt evaluation and first-use shader compilation fall outside this interval.

## Memory and startup

[Fresh processes](benchmarks/gemv/startup.csv) ran the same 42-token addition prompt. Each session used one warmup and three measurements per implementation with rotating order. The following medians cover six measured processes per build across both sessions.

| Metal build | Peak RSS | First text | After first text | Total |
| --- | ---: | ---: | ---: | ---: |
| Stock Candle | 1,840.2 MiB | 1,396 ms | 196 ms | 1,593.5 ms |
| Packed engine | 824.5 MiB | 1,259.5 ms | 173.5 ms | 1,432.5 ms |
| Packed with custom kernels | 822.6 MiB | 1,271.5 ms | 158.5 ms | 1,429.5 ms |

The new path kept the **55% reduction in peak RSS** versus stock Candle. The two packed builds had overlapping peak measurements. First text includes device selection, checksum verification and loading. Each column is a separate median. A first-ever shader compilation can cost extra time.

A separate [multi-request run](benchmarks/gemv/loaded.csv) used four processes per build. Each loaded a single model and ran all three prompts with warmups and three timed replies per prompt. Counting each process peak once, median RSS was **862.1 MiB packed and 860.4 MiB custom**. This includes loading and all turns. RSS cannot isolate GPU memory. All 72 timed replies matched the prior hashes.

Alternating whole processes gave smaller gains on the short prompts. Median throughput rose 2.5% on the addition task, 5.2% on the tree and 9.0% on the longer context. This test leaves more time between measurements of the same prompt. The paired comparison puts those requests next to each other and has two models resident, so its peak memory is excluded.

## Kernel choices

The [Metal source](src/gemv.metal) specializes the 896-column projections. It reads original GGUF blocks and accumulates in FP32. The [Rust dispatcher](src/gemv.rs) compiles the pipelines once per model load, checks SIMD width and matrix dimensions, and uses Candle’s existing command encoder. Multi-token projections reuse the same weight buffer through Candle. The 4,864-column feed-forward down projections stay on Candle.

| Format | Selected implementation | Candle time | Selected time |
| --- | --- | ---: | ---: |
| Q5_0 | One lane per 22-byte block, two rows per SIMD group | 1,752.0 µs | 1,492.4 µs |
| Q8_0 | Four lanes per 34-byte block, four rows per SIMD group | 1,590.3 µs | 1,487.3 µs |

The [exploratory sweep](benchmarks/gemv/sweep.csv) evaluated 18 Q5_0 and 32 Q8_0 variants. Each timing is the median of six batches, normalized per matrix-vector operation. The Q5_0 sweep concatenated the 24 layers’ gate/up rows into a single matrix and timed 20 operations per batch. Q8_0 used the vocabulary projection with 24 operations per batch. These large-matrix tests selected candidates. The paired measurements above capture the actual decoding gain.

In the CSV, `r` denotes rows per SIMD group and `g` denotes SIMD groups per threadgroup. Both selected kernels use four groups of 32 threads. For Q5_0, `lanes` is the number of lanes per block. For Q8_0, `layout0` keeps the original blocks and `layout1` separates scales. `dot0` keeps eight sequential FP32 terms and `dot1` uses two vector dot products. The selected Q8_0 layout avoided repacking and had zero error on the probe vector. The next fastest candidate was within 1%.

An additional [Q5_0 activation fusion trial](benchmarks/gemv/fusion.csv) won only 8 of 16 pairs with a 0.7% increase in median throughput. The engine keeps the existing activation.

## Correctness and reproduction

All paired replies matched the [earlier output hashes](decode-results.csv). The [full-model check](src/lib.rs) compared the entire vocabulary with stock Candle at positions 128, 256, 285, 286 and 287. Next-token choices matched at all five positions. The largest absolute logit difference was 0.00001741. Q5_0 changes the summation order, so other prompts can still diverge. The block-level test checks both formats with offset views and multi-token inputs. For a multi-token slice that starts partway through a buffer, the dispatcher first creates a zero-offset copy because Candle 0.11.1’s matrix-matrix kernel assumes that layout.

Run from the project root with cached dependencies and the [two local model files](README.md#model-data). Use a quiet GPU and run the timing and memory commands separately. The recorded inference runs used four Rayon threads and a macOS sandbox denying network access and subprocess creation.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --release --offline --locked --features metal-gemv -- --include-ignored --skip paired_metal_decode
cargo test --release --offline --locked --features reference,metal-gemv --lib match_stock -- --ignored --nocapture

# Writes target/gemv-pairs.csv
cargo test --release --offline --locked --features metal-gemv --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --gemv > target/gemv-memory.csv
sh scripts/decode.sh --gemv > target/gemv-loaded.csv
```
