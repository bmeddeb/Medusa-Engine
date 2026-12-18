# First experiment · 17 December 2026

**Keep embeddings quantized.** On this Apple M4 with 24 GiB RAM, the specialized implementation reduced median peak resident memory by 38% on CPU and 55% on Metal. All 12 measured answers matched [the expected Rust function](tests/add.txt) byte for byte.

| Device | Implementation | Peak RSS | Executable | First text | End of reply | After first text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | Candle reference | 1,392 MiB | 5.40 MiB | 1,797 ms | 2,250 ms | 466 ms |
| CPU | Medusa-Engine | 868 MiB | 5.19 MiB | 1,751 ms | 2,202 ms | 457 ms |
| Metal | Candle reference | 1,840 MiB | 6.31 MiB | 1,454 ms | 1,664 ms | 222 ms |
| Metal | Medusa-Engine | 821 MiB | 6.10 MiB | 1,281 ms | 1,523 ms | 242 ms |

Metal delivered first text 173 ms earlier. The remaining output took 20 ms longer. The [follow-up](DECODE.md) measures single-token decoding on a loaded engine and rechecks peak memory. CPU timing differences were small relative to the variation in these trials.

## What changed

- **Packed lookup.** Stock Candle expands 151,936 input rows of width 896 into an F32 tensor. The new path keeps Q5_0 rows compressed and calls Candle’s row lookup for requested IDs. That table occupies about 89 MiB instead of 519 MiB. The separate Q8_0 output projection is unchanged.
- **Attention.** Each KV head serves seven query heads. Grouping queries avoids materializing seven copies of the keys and values. A per-layer cache grows in 256-token blocks. The engine checks a 4,096-token total budget before inference and releases KV data at the end of each request.
- **Prompt memory.** The engine builds one causal mask per prefill block and discards it after the forward pass. This avoids retaining a new mask for each distinct prompt length. Rotary tables cover the configured context. Only the final prompt position needs the output normalization and projection.

The measurements include all of those changes together. The 430 MiB table reduction describes stored weights. Peak RSS also includes transient allocations during loading and inference. RSS cannot isolate GPU memory.

## How to reproduce

Run `sh scripts/compare.sh > trial.csv` from the project root on macOS after building the four configurations. The [recorded trials](results.csv) predate the Metal decoding changes. The script now builds the current implementation. The harness uses separate stripped Rust release binaries, an empty PATH, four Rayon threads and a macOS sandbox denying network access and subprocess creation. Both variants use Candle 0.11.1, the same pinned Qwen GGUF, and the same input formatting, 128-token prefill blocks and greedy sampling. The reference uses the upstream Qwen2 model in this project's wrapper.

Each configuration runs once to warm the system caches and three more times in alternating order. Each measured process loads the model once, encodes 42 prompt tokens and samples 30 tokens including the stop token. The table reports medians of the per-run values. First text and end of reply are measured from before device selection and include SHA-256 checks and model load. After first text is the median of the within-run differences. First-ever shader compilation and long-context performance need separate measurements.

The [numerical comparison](src/lib.rs) checks every output logit at positions 128, 256, 285, 286 and 287. It crosses a KV growth boundary, processes Unicode and covers the first and last vocabulary IDs. Both implementations chose the same next token at each checkpoint on each device. The largest absolute difference was zero on CPU and 0.00003815 on Metal. The [generation test](tests/generation.rs) also checks recovery after cancellation, callback error and length truncation.
