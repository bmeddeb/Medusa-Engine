# Faster verified Metal startup on the M4

**Use `metal-startup` for a fresh engine.** The short Rust request reached first text in 314 ms, down from 1,276 ms with [metal-prefill](PREFILL.md). Peak resident memory fell by about 150 MiB. The loader still verifies the entire checkpoint and tokenizer every time. Once loaded, the engine uses exactly the same prompt, decode and FP16 cache kernels.

These measurements used [Qwen2.5-Coder-0.5B-Instruct Q4_K_M](README.md#model-data), a 24 GiB M4 MacBook Air, Candle 0.11.1, Rust 1.98, release builds and batch size one. The Cargo default remains CPU. Neither a server nor a persistent model cache is required.

## First text in a fresh process

The [CLI comparison](benchmarks/startup/pairs.csv) times device creation through the first streamed text callback. The ready time includes device creation, verifying both files, tokenizer setup, shader setup, model loading and synchronization. All times in each row start from the same point. Each measurement creates a process and reloads the model. macOS file and Metal shader caches may be warm. No caches were flushed, so these numbers describe a fresh launch on a running Mac. Startup after reboot or on a different disk may take longer.

| Input | Metric | Prefill | Startup | Paired reduction |
| ---: | --- | ---: | ---: | ---: |
| 42 | Ready | 1,244.5 ms | 270 ms | 78.1% |
| 42 | First text | 1,276 ms | 314 ms | 75.2% |
| 42 | Complete, 30 tokens including stop | 1,427 ms | 473.5 ms | 66.9% |
| 1,054 | Ready | 1,239 ms | 269 ms | 78.4% |
| 1,054 | First text | 1,651 ms | 682 ms | 58.7% |
| 1,054 | Complete, 16 tokens | 1,732 ms | 768 ms | 55.7% |

The [runner](scripts/startup.sh) retains one initial pair per workload separately, then alternates order for six measured pairs of the Rust addition task and three of a padded tree request. The table gives per-build medians. Reductions are medians of within-pair percentages, so they can differ from ratios of displayed times. Startup reached first text sooner in all nine measured pairs. The initial short pair took 1,394 and 341 ms respectively. The initial 1,054-token pair took 1,650 and 691 ms.

On the short task, device creation took a median 6 ms for each build. Subtracting device time per run, model loading fell from 1,238.5 to 264.5 ms. The remaining interval from ready to first text increased from 31.5 to 44 ms. Optimizing loading accounts for the overall improvement.

### What the caller sees

A [separate benchmark](scripts/launch.py) starts the clock in the parent just before launching the sandboxed CLI and stops it when the first byte arrives on stdout. That includes spawn, the macOS sandbox wrapper, the dynamic loader, model startup, prompt work and the first flush. All four pairs per prompt alternated order. The [raw measurements](benchmarks/startup/launch.csv) include both internal and external timers.

| Input | Prefill | Startup | Median paired saving | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 1,316 ms | 332 ms | 982 ms | 74.6% |
| 3,968 | 3,105 ms | 2,119 ms | 979 ms | 31.5% |

The long prompt repeats ` context` before the same Rust tree task and generates 16 tokens. Most of its latency now comes from processing the input. Reusing an engine still avoids startup on later requests.

## Where the time and memory went

The initial [instrumented profile](benchmarks/startup/profile.csv) found a median 897 ms in GGUF SHA-256 alone. Switching the digest implementation and reading in 256 KiB chunks brought this to 173 ms. The two builds still check the same file sizes and SHA-256 values. The [trial log](benchmarks/startup/trials.csv) records three exploratory launches per stage, including the first launch. These trials guided selection. Use the alternating comparisons above for the final numbers.

| Cumulative change | Trial label | Ready, ms | First text, ms | Peak RSS, MiB |
| --- | --- | ---: | ---: | ---: |
| Instrumented prefill | baseline | 1,238 | 1,293 | 818.5 |
| Accelerated SHA-256 and larger reads | hash | 492 | 520 | 819.6 |
| Parallel tokenizer, buffered header and small tensor uploads | combined | 304 | 344 | 825.8 |
| Direct BPE parsing | bpe | 310 | 356 | 810.7 |
| Concurrent embedding and layer loads | parallel | 276 | 312 | 808.7 |
| Tiled upload to shared Metal storage | direct | 269 | 304 | 672.7 |
| Overlap shader setup with verification | overlap | 267 | 309 | 670.7 |

The last two trials were close in time. The first shader setup in the baseline profile took about 94 ms. Subsequent setups took under 1 ms. Overlap allows shader compilation to proceed during verification on a cache miss. These samples do not establish a separate speed gain for that change. Profile columns ending in `total_us` include their substeps. All profile timings use the earlier instrumented binaries.

- The [loader](src/startup.rs) runs the tokenizer and GGUF checks on separate scoped workers while the calling thread creates Metal pipelines from embedded shaders. The optional `ring` dependency supplies accelerated SHA-256 on this M4. The tokenizer parses the verified JSON bytes directly as BPE and shares the original special-token configuration. Candle parses the verified 5,947,776-byte GGUF header in memory. Duplicate tokenizer metadata is discarded.
- Both checks complete before tensor loading. The [model loader](src/qwen2.rs) uses positional reads on a duplicate of the verified file descriptor for the embedding and output matrices while the caller loads the layers. Only the caller encodes GPU commands. The 121 small FP32 norms and biases are handled on the CPU before dense upload, avoiding a GPU round trip for each.
- The [vocabulary loader](src/vocab.rs) packs Q8_0 tiles into a fresh shared Metal buffer. It uses eight tiles of scratch plus one input tile, about 1.05 MiB combined, replacing a 137.94 MiB staging vector. The packed result still occupies exactly 144,643,072 bytes.
- The loader checks GGUF length and modification and change timestamps again after upload. Keep model files immutable during loading. This catches ordinary concurrent edits and does not provide a filesystem snapshot. The release CLI rejected separately altered same-size copies of the GGUF and tokenizer, and a wrong-size GGUF, without emitting model text. A separate test changed the timestamp of a temporary GGUF copy during loading. The loader detected the change and returned an error before generation.

## Memory and loaded generation

| Metric | Prefill | Startup |
| --- | ---: | ---: |
| 42 tokens, peak RSS | 818.7 MiB | 668.4 MiB |
| 42 tokens, peak process footprint | 948.9 MiB | 816.5 MiB |
| 1,054 tokens, peak RSS | 839.6 MiB | 692.3 MiB |
| 1,054 tokens, peak process footprint | 1,001.6 MiB | 872.3 MiB |
| Three long requests, peak RSS | 853.6 MiB | 705.6 MiB |
| Three long requests, peak process footprint | 1,068.3 MiB | 937.8 MiB |
| Metal allocated at ready | 465.703 MiB | 465.828 MiB |
| Metal allocated at first text, 3,968 tokens | 517.891 MiB | 518.016 MiB |
| Logical FP16 cache at 4,096 positions | 48 MiB | 48 MiB |

The long-request figures come from [three processes per build](benchmarks/startup/context.csv), each answering 1,054-, 2,080- and 3,968-token requests in that order with 96 generated tokens each. Each process peak counts once. Metal allocation includes the buffer pool and rose by 128 KiB. The [KV cache](KV16.md) remains 12 KiB per position, half the FP32 storage. macOS peak RSS, peak footprint and Metal allocation overlap and should be read separately.

With loading excluded, median first text at 3,968 tokens took 1,836 ms with prefill and 1,841 ms with startup. Median decode rates were 171.55 and 171.53 tokens/s. There was no consistent improvement in loaded generation. The startup executable grew from 6,616,720 to 6,751,808 bytes.

## Output checks

The [quality test](src/kv_quality.rs) loads the candidate through the public API, checks prompt IDs and scores both models along the prefill control's greedy history. Across [11 prompts and 715 steps](benchmarks/startup/quality.csv), all 151,936 logits per step matched. Maximum absolute difference and mean KL divergence were zero. All token and stop decisions agreed. The Rust source prompt uses the current library and is 3,170 tokens in this run.

The fresh CLI trials verified complete replies, counts and finish reasons. The [eight additional CLI pairs](benchmarks/startup/replies.csv) were byte-identical within each pair. Their hashes also matched the [previous saved outputs](benchmarks/prefill/replies.csv), including the final newline. They use the original Rust source snapshots, shader review, shell and API prompts, Go, Python and Spanish. All nine long-request pairs matched too. The startup build passed 22 library tests and the separate generation recovery test. The stock Candle comparison agreed on the greedy token at all five checkpoints through 287 tokens. The largest logit difference there was 0.0134, the same as the previous FP16 build. This checks preservation of the prior FP16 behavior on these fixtures. It does not establish accuracy on unseen prompts or equality to FP32 logits.

## Reproduce

From the project root on macOS with the two local model files and dependencies already cached, run the following commands separately on an idle GPU. The CLI benchmarks deny network access and child processes. Only the external launch timer uses Python 3.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo build --locked --offline --release --features metal-startup
sh scripts/startup.sh > target/startup.csv
awk -f scripts/startup.awk target/startup.csv
# Use the binary directory printed by startup.sh
python3 scripts/launch.py "$(ls -td target/startup.*/ | head -1)" > target/startup-launch.csv
sh scripts/context.sh --startup > target/startup-context.csv
cargo test --release --locked --offline --features metal-startup --lib startup -- --include-ignored --nocapture --test-threads=1
cargo test --release --locked --offline --features metal-startup --test generation -- --ignored
cargo test --release --locked --offline --features reference,metal-startup --lib match_stock -- --ignored --nocapture
```

Run `awk -f scripts/startup.awk benchmarks/startup/pairs.csv` to validate and summarize the saved measurements. CLI output hashes in the paired data include the final newline. The launch and context tests hash the model text alone.
