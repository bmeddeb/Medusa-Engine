# Long-context attention on the M4

**Use `metal-attention` for long prompts.** At 3,968 input tokens, the median time to first text went from 4.61 to 2.22 seconds. Median paired throughput after first text increased by 6.8%. The whole 96-token request took 2.75 seconds at the median, down from 5.20 seconds. These measurements start with a loaded model.

The opt-in feature extends [metal-vocab](VOCAB.md). Both use the [verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M model](README.md#model-data), batch size one, greedy decoding, FP32 attention and the same quantized weights. Tests ran on one 24 GiB Apple M4 with Rust 1.98 and Candle 0.11.1. The context limit remains 4,096 tokens including output.

## Paired results

| Prompt tokens | First text, ms | Total, ms | Previous tok/s | New tok/s | Paired decode gain | Decode wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 30 → 29 | 152 → 151 | 238.0 | 238.4 | −0.04% | 4/8 |
| 43 | 31 → 30 | 569 → 568 | 235.9 | 236.0 | −0.06% | 8/16 |
| 1,054 | 695 → 506 | 1,157 → 955 | 206.2 | 212.6 | +2.94% | 8/8 |
| 2,080 | 1,725 → 1,051 | 2,221 → 1,524 | 192.9 | 200.4 | +4.01% | 6/6 |
| 3,968 | 4,614 → 2,218 | 5,196 → 2,747 | 168.0 | 178.6 | +6.82% | 6/6 |

The [paired test](src/gemv_pairs.rs) keeps both engines on one device, warms each case and alternates execution order. The [88 timed replies](benchmarks/attention/pairs.csv) matched by SHA-256. The first two rows use Rust addition and binary search tree prompts with 29 and 127 timed steps. Longer prompts prepend repeated context to the tree request and time 95 steps after first text. This measures the cost of processing longer inputs. It does not measure retrieval quality.

First text includes tokenization, prompt processing and selection of the first token. Subsequent timing includes detokenization, streaming callbacks, any stop token and cache cleanup. Total time combines both intervals. Rates and times in the table are medians for each build. Decode gains use the median of `vocab_us / attention_us - 1` within each pair. Across the 20 long pairs, first text arrived 39.0% sooner and decode throughput rose 4.0% at the median. Short-prompt decode speeds were essentially unchanged.

The largest case has six pairs. One control reply slowed to 134.6 tok/s, yielding a 31.4% gain for that pair. The other five gains ranged from 3.3% to 10.2%. All pairs are included. In the separate one-model runs, median throughput at this length rose from 173.3 to 181.8 tok/s, a 4.9% gain.

### Check on Rust source

A [separate CLI test](benchmarks/attention/source.csv) asked the model to explain the cache in [blocks.rs](src/blocks.rs) up through the grouped attention method. This gave 2,878 input tokens and 96 generated tokens. Both builds produced identical stdout in both execution orders. With model loading and verification included, first text arrived in 2.72–3.01 seconds for metal-attention and 3.99–5.06 seconds for metal-vocab. The small sample and variable startup times make this a cross-check. It is excluded from the paired table.

## Memory

The [single-model long-context comparison](benchmarks/attention/context.csv) ran all three long prompts in increasing order per process, with three fresh processes per build and alternating order. Median peak RSS fell by **30.2 MiB**, from **885.6 to 855.4 MiB**. The largest request went from 5.04 to 2.69 seconds in this separate run. All 18 replies matched the paired hashes.

| Test | Stock Candle | metal-vocab | metal-attention |
| --- | ---: | ---: | ---: |
| Long prompts through 3,968 input tokens | — | 885.6 MiB | 855.4 MiB |
| Fresh process, 42 input tokens | 1,838.8 MiB | 820.8 MiB | 821.6 MiB |
| Repeated requests through 1,054 input tokens | — | 852.7 MiB | 849.8 MiB |

The [startup comparison](benchmarks/attention/startup.csv) used one warmup per build, then three measured addition requests each in rotating order. The new build kept the **55.3% reduction in peak RSS** versus stock Candle for this test. Startup dominated the short request. With loading and verification included, median total time rose from 1,368 to 1,373 ms and first text from 1,244 to 1,252 ms.

The [repeated-request comparison](benchmarks/attention/loaded.csv) used four fresh processes per build, each with a warmup and three timed replies per prompt. All 72 outputs matched earlier hashes. Median throughput on the 1,054-token prompt rose from 207.0 to 212.9 tok/s, a 2.9% gain. Both short prompts changed by less than 0.3%.

Each peak comes from macOS `/usr/bin/time -l` and covers the entire process, including CPU allocations. For processes serving multiple requests the tables count the peak once. The paired timing run holds two models and is excluded from these memory figures.

## What changed

**Cache allocation and writes.** The [generation loop](src/lib.rs) reserves space for the known prompt before the first chunk. The [cache](src/blocks.rs) uses the power-of-two capacity already provided by Candle's buffer pool, starting at 256 positions. Later growth copies only the live prefix. The previous policy could copy 720 MiB across 24 layers while growing in 256-token increments to 4,096 tokens. Geometric growth copies at most 90 MiB for that sequence of single-token appends. Reserving the measured 3,968-token prompt avoids growth altogether. These are logical copy sizes. Each turn drops the cache on exit, including cancellation and callback errors.

The new [KV write kernel](src/attention.metal) copies two key heads and two value heads into their padded slots in one dispatch per layer during prompt processing. Single-token decoding continues writing directly from the fused QKV projection. The logical cache still holds 24 KiB per token across 24 layers, up to 96 MiB at the cap.

**Prompt processing.** For 128-token chunks and shorter tails starting at offsets divisible by 32, [the model](src/qwen2.rs) uses Candle's fused causal Metal attention. It consumes strided KV views without copying the prefix into dense tensors or materializing the full score matrix. A 128-query chunk with 4,096 keys would otherwise have 28 MiB of FP32 scores per layer. Irregular offsets retain the explicit causal mask and grouped attention calculation.

**Single-token decoding.** Below 256 keys the previous vector kernel remains in use. From 256 onward, each SIMD group reads an eight-key tile for the seven query heads sharing one KV head. The [custom FP32 kernels](src/attention.metal) use 8 × 8 matrix operations, duplicating the seventh query in the unused eighth row. Positions are distributed over 32 splits per KV head. Each split tracks a running maximum, a denominator and 64 weighted values per query. Loads at the partial final tile are clamped and missing positions receive zero probability.

One more dispatch merges the splits at a common maximum. Both dispatches share one encoder guard. The partial records occupy 118,272 bytes, reused across all layers. Sharing loads reduces logical KV access per layer at 4,096 keys from 28 MiB to 4 MiB. Actual traffic depends on GPU caches. The host still waits once for the selected token.

## Validation

- [Cache tests](benchmarks/attention/kv.csv) compare all 896 attention outputs at 20 lengths with incremental growth and again with the full cache reserved. They cover all eight tile remainders, nonzero input offsets, both KV heads, reset, reuse and overflow. Every cached key and value matched at full capacity. Maximum absolute attention difference versus Candle was 0.000000865.
- [Full-model tests](benchmarks/attention/parity.csv) feed the same Rust source tokens to both models through 4,096 positions, including irregular prefill offsets and single-token transitions. The 42 checkpoints cover 6,381,312 logits. Every greedy choice agreed and the maximum absolute logit difference was 0.00003815.
- The [stock Candle comparison](src/lib.rs) matched all five greedy choices at 128, 256, 285, 286 and 287 tokens, with maximum absolute difference 0.00003046. FP32 reductions run in a different order. Close scores could change other outputs.

## Kernel selection

The [vector sweep](benchmarks/attention/decode-sweep.csv) compared the previous decoder with SIMD groups sharing one, two, four or seven queries. The [matrix sweep](benchmarks/attention/mma-sweep.csv) compared two seven-query configurations with 16 combinations of tile width and split count. Both used deterministic FP32 tensors, a 4,096-position cache pitch, one warmup round and eight shuffled rounds. Each sample timed 72 calls with a single completion wait, reported in microseconds per layer. The matrix prototype used initialized padding with masked scores. The final kernel clamps partial loads as well.

| Keys | Previous attention, µs | 8 keys × 32 splits, µs |
| ---: | ---: | ---: |
| 512 | 18.82 | 11.83 |
| 1,054 | 30.17 | 14.84 |
| 2,080 | 42.56 | 25.58 |
| 3,968 | 63.95 | 42.37 |

The eight-key, 32-split version fits in the existing scratch buffer allocation class. At 3,968 keys the eight-key, 64-split version measured 41.93 µs but needed twice the intermediate storage. The table measures one attention operation. The weight projections and token selection still account for most of each decode step.

The [prefill sweep](benchmarks/attention/prefill-sweep.csv) compared the previous grouped attention with Candle's fused causal path and 12 custom matrix configurations. It used six shuffled rounds of nine calls per sample after warmup, with 128 queries except for the 30-query tail at 1,054 keys. At 3,968 keys the grouped baseline took 8,225 µs, the best custom tile took 1,557 µs and Candle's fused kernel took 1,053 µs. The custom tile won at 128 keys. The installed build uses Candle for aligned multi-query chunks to keep the fast long-prompt path simple. An exploratory [chunk comparison](benchmarks/attention/chunks.csv) showed similar results for 128, 256 and 512 tokens, so the chunk size stayed at 128.

In the decode CSVs, `heads=0` denotes the control. Values 1–7 denote query heads per vector kernel, with `groups` SIMD groups per threadgroup. Larger values denote keys per matrix tile, with `groups` giving the number of splits. In the prefill CSV, `width=0` is the grouped baseline, 1 is Candle fused SDPA and other widths are custom key tiles.

## Reproduction

Run from the project root on macOS with cached dependencies, the local verified model and an idle GPU. The [long-context example](examples/context.rs) and [runner](scripts/context.sh) measure the same prompts in separate processes. The shell scripts disable network access and subprocess creation for each measured engine. The paired test writes `target/attention-pairs.csv`. The model test writes `target/attention-parity.csv`.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --release --offline --locked --features metal-attention -- --include-ignored --skip paired_metal_decode --test-threads=1
cargo test --release --offline --locked --features reference,metal-attention --lib match_stock -- --ignored --nocapture
cargo test --release --offline --locked --features metal-attention --lib paired_metal_decode -- --ignored --nocapture
sh scripts/context.sh > target/attention-context.csv
sh scripts/compare.sh --attention > target/attention-memory.csv
sh scripts/decode.sh --attention > target/attention-loaded.csv
```
