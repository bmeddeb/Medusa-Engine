# Faster prompt processing on the M4

**Use `metal-prefill` for a loaded engine.** On this M4, time to first text fell by a median of 25.0% across 28 paired requests. All 28 reached first text sooner, with a 27.6% median paired reduction at 3,968 input tokens. The [FP16 cache](KV16.md) stays at 12 KiB per token. All 108,634,240 next-token scores checked against `metal-kv16` matched exactly. A fresh CLI process took 40 ms longer to show the first text on the short addition task.

These measurements use the same [verified Qwen2.5-Coder-0.5B-Instruct Q4_K_M](README.md#model-data), a 24 GiB M4 MacBook Air, batch size one, Rust 1.98 and Candle 0.11.1. The CPU default, quantized weights, 128-token chunks, greedy selection, single-token kernels and 4,096-token prompt-plus-output limit remain unchanged.

## Time to first token with a loaded model

The [timing test](src/prefill_pairs.rs) calls the public generation API and timestamps the first nonempty text callback. Both models are loaded before timing. The interval includes tokenization, prompt processing, the first vocabulary selection and conversion to text. Each trial verifies that all 16 tokens emitted their own chunk. This makes first text a user-visible measure of time to first token for these prompts.

| Input tokens | Prompt | KV16, ms | Prefill, ms | Paired reduction |
| ---: | --- | ---: | ---: | ---: |
| 42 | Rust addition | 31.7 | 24.2 | 23.2% |
| 43 | Rust tree | 32.5 | 24.6 | 23.4% |
| 1,054 | Padded Rust tree | 676 | 486 | 23.8% |
| 1,778 | Metal shader | 1,172 | 862 | 26.1% |
| 2,080 | Padded Rust tree | 1,356 | 1,011 | 25.5% |
| 2,917 | Rust API | 2,076 | 1,541 | 26.0% |
| 3,968 | Padded Rust tree | 2,885 | 2,125 | 27.6% |

Each workload had one warmup per variant and four timed pairs. The [shared harness](src/kv_pairs.rs) alternates order so each variant goes first twice. Latencies are medians across the four trials of each variant. The reduction column is the median of the four within-pair fractional reductions in latency. It can differ from the ratio of the displayed medians.

The individual latency reductions ranged from 13.7% to 34.3%. The 3,968-token request saved 761 ms comparing the two per-build medians.

The three padded cases repeat the word “context” before the Rust tree request to reach known lengths. The two source requests use the actual Metal attention shader and the Rust library. The installed build's [timings and hashes](benchmarks/prefill/pairs.csv) are the primary comparison. The [initial run](benchmarks/prefill/initial.csv) completed before the internal handling of unsampled chunks was changed to return no hidden state. It showed 22.6–27.8% median paired reductions and 28 wins in 28 pairs. Timings varied across runs, so compare variants within the same run.

## Longer answers and memory use

The [separate-process test](benchmarks/prefill/context.csv) ran three fresh processes per variant. Each loaded one model and answered prompts of increasing length with 96 generated tokens apiece. The table reports medians of the three measurements in each column. Generation times exclude loading.

| Input tokens | First text, ms KV16 → prefill | Total, ms KV16 → prefill | Decode tokens/s KV16 → prefill |
| ---: | ---: | ---: | ---: |
| 1,054 | 583 → 445 | 1,049 → 947 | 199.4 → 188.8 |
| 2,080 | 1,384 → 988 | 1,978 → 1,551 | 160.9 → 171.3 |
| 3,968 | 3,044 → 2,410 | 3,622 → 2,984 | 161.5 → 166.0 |

At 3,968 tokens, time to first text fell by 634 ms (20.8%) and total time by 638 ms (17.6%) comparing medians. The control's first process took 4.99 seconds to load and another 6.99 seconds to produce its first text at 1,054 tokens. This outlier is retained in the raw results. All nine process comparisons favored prefill on first text and total time. Decode rates varied in both directions, including a 5.3% drop at 1,054 tokens. The optimization targets the prompt stage.

| Memory metric | KV16 | Prefill |
| --- | ---: | ---: |
| Logical KV cache at 4,096 positions | 48 MiB | 48 MiB |
| Metal allocation after load | 465.45 MiB | 465.70 MiB |
| Metal allocation at first text, 3,968 tokens | 518.77 MiB | 517.89 MiB |
| Peak process footprint | 1,081.67 MiB | 1,068.34 MiB |
| Peak resident set size | 857.08 MiB | 854.06 MiB |

The [context example](examples/context.rs) snapshots Metal's `current_allocated_size()`, including pooled buffers. macOS `/usr/bin/time -l` reports the two process peaks across all three prompts. The table counts each process peak once. These measurements overlap. Peak footprint was 13.33 MiB lower and peak RSS was 3.02 MiB lower. The two KV heads, 64 components, keys and values and 24 layers still require 6,144 half values per position.

**Fresh-process tradeoff.** The [startup test](benchmarks/prefill/startup.csv) rotates stock Candle, KV16 and prefill, with one warmup per binary followed by three measured processes each. Median first text on the 42-token addition prompt took 1,422, 1,281 and 1,321 ms respectively. Total times were 1,627, 1,417 and 1,486 ms. This includes model verification and loading. Peak RSS was 1,840.6, 822.1 and 820.5 MiB respectively. Prefill retained a 55.4% saving versus stock. Reusing a loaded engine avoids this startup cost on each request.

## Changes in the prompt path

**Gate, up and SwiGLU.** The [baseline projection measurements](benchmarks/prefill/baseline.csv) identified the 9,728-row Q5_0 projection as the largest matrix operation. The [new Metal kernel](src/prefill.metal) unpacks a tile of 16 gate channels and the corresponding 16 up channels into threadgroup memory. Up to four SIMD groups share that tile across as many as 128 tokens. It keeps the existing half-weight rounding, FP32 activations and FP32 matrix accumulation order. It writes the activated 4,864-wide product directly. A full chunk previously needed a 4.75 MiB FP32 gate/up tensor and a 2.375 MiB SiLU result before the product. Both intermediates are eliminated.

The [dispatcher](src/prefill.rs) chooses 16-token groups through 48 tokens and for 65–96, a 64-token group for 49–64, and a 128-token group for 97–128. Smaller groups reduce wasted work on tails. The last tile clamps out-of-range reads to the last live token and suppresses those writes. A final one-token chunk goes through the existing single-token decoder.

| Tokens | Candle gate/up and SwiGLU, µs | Selected fused kernel, µs |
| ---: | ---: | ---: |
| 16 | 375.6 | 217.9 |
| 43 | 710.6 | 464.8 |
| 128 | 1,767.8 | 1,035.8 |

These [layer timings](benchmarks/prefill/gate.csv) used real first-layer weights, deterministic FP32 activations, one warmup and four shuffled measured rounds. Each sample timed five calls followed by a completion wait, normalized per call. For example, `f32_128_32_32_8` groups 32 output channels and 128 tokens per threadgroup, 32 channels and 32 tokens per SIMD group, with eight elements of row padding. The [first fusion attempt](benchmarks/prefill/unrounded.csv) let Metal reassociate the final product and changed some values by up to 0.00000191. Materializing the FP32 SiLU result in a volatile local before multiplication restored the original rounding point. The [remaining projection sweep](benchmarks/prefill/projections.csv) found mixed results across formats and lengths. The selected path keeps Candle's Q/K, V, attention-output and down multiplications for multi-token inputs.

**Attention preparation.** A [second shader](src/prompt_qkv.metal) adds biases, rotates the query and key pairs, transposes into head order, writes half K/V and creates the temporary FP32 attention view in one dispatch. Explicit fused multiply-add order in both halves matches Candle on this GPU. Previous chunks are widened from half. The current chunk stays at its original precision in the temporary view. Aligned multi-token attention still uses Candle's fused causal kernel. No FP32 history is persisted across layers.

**Earlier chunks.** The [model](src/qwen2.rs) still fills every layer's cache. For an unsampled chunk, the last layer stops after preparing Q/K/V. Its attention output and feed-forward result would have been discarded. The final chunk computes the full result for the vocabulary head.

## Correctness

- The [QKV test](src/prompt_qkv.rs) checks bit patterns against Candle and the previous FP16 cache on eight chunk lengths, sliced inputs, rotary offsets and growth past 256 positions. It checks the stored prefix again after the final append.
- The [SwiGLU test](src/prefill.rs) checks all 4,620,800 outputs at 20 lengths from 2 to 128, including the dispatch boundaries and a nonzero activation offset.
- The [full-model test](src/prefill_quality.rs) follows the KV16 greedy history for 715 steps across 11 prompts. [Per-step scores](benchmarks/prefill/quality.csv) cover every one of the 151,936 vocabulary entries. Maximum absolute difference and mean KL divergence were zero, all top choices agreed and neither stop decision changed. The test fails on any nonzero score difference. A separate comparison of the FP16 control with FP32 KV also matched all 715 greedy choices, though those scores differed as expected from [FP16 rounding](KV16.md).
- All 28 measured pairs produced identical text and finish reasons. The 18 long-context replies and [16 standalone CLI replies](benchmarks/prefill/replies.csv) also matched the previous FP16 hashes. The eight CLI prompts include Rust source, a shader, CLI and shell review, Go, Python and Spanish. They preserve the earlier prompts exactly, including the 2,867-token snapshot of the Rust API. The timed API prompt uses the updated source. CLI hashes include a final newline.

This measures preservation of the FP16 control on the tested model, prompts and hardware. It does not establish general model accuracy or identical results across GPU families and compiler versions.

## Reproduce

From the project root on macOS, use an idle GPU, cached dependencies and the verified local files. The [context](scripts/context.sh) and [startup](scripts/compare.sh) runners prevent the measured binaries from accessing the network or launching processes.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo run --release --locked --offline --features metal-prefill -- models/qwen-coder 'Write a Rust unit test.' 96
cargo test --release --locked --offline --features metal-prefill -- --include-ignored --skip paired_metal_decode --skip paired_kv_decode --skip paired_prefill --test-threads=1
cargo test --release --locked --offline --features reference,metal-prefill --lib match_stock -- --ignored --nocapture
cargo test --release --locked --offline --features metal-prefill --lib paired_prefill -- --ignored --nocapture
awk -f scripts/prefill.awk target/prefill-pairs.csv
sh scripts/context.sh --prefill > target/prefill-context.csv
sh scripts/compare.sh --prefill > target/prefill-memory.csv
```

The [summary script](scripts/prefill.awk) checks the paired outputs and ordering before computing the median latency reductions. To inspect the recorded run directly, use `awk -f scripts/prefill.awk benchmarks/prefill/pairs.csv`. The paired test writes `target/prefill-pairs.csv` and the distinct text outputs in `target/prefill-examples`. The score comparison writes `target/prefill-quality.csv`.
