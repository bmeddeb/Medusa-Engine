# Medusa-Engine

An independent Rust library and CLI for experimenting with local inference. The default build uses Candle Core and Candle NN 0.11.1 with a specialized Qwen2 implementation. An optional reference build runs the stock Candle Transformers implementation through the same tokenizer, prompt, streaming loop and file checks.

The [Metal decoding experiment](DECODE.md) measures throughput after the first text chunk on short and long prompts. The packed model pairs compatible projections on both devices. Metal reads the KV cache directly during single-token attention.

The [custom Metal kernel experiment](GEMV.md) adds an opt-in `metal-gemv` build for Apple silicon. It reuses the packed model and replaces Candle’s Q5_0 and Q8_0 matrix-vector operations at width 896. The regular `metal` build remains available as the control.

The [feed-forward experiment](KQUANTS.md) adds `metal-kquants`. It includes `metal-gemv` and combines each Q4_K or Q6_K down projection with its residual addition during single-token decoding. Multi-token prefill still uses Candle on the same packed weights.

The [transformer block experiment](BLOCKS.md) adds `metal-blocks` on top of `metal-kquants`. It fuses projection, normalization and cache operations during decoding. On the tested M4 it improved median paired throughput by 9.8% over `metal-kquants`.

The [vocabulary experiment](VOCAB.md) adds `metal-vocab` on top of `metal-blocks`. It screens all 151,936 tokens on the GPU and computes full Q8_0 scores for candidates that can still win. On this M4 it improved median paired decoding throughput by 15.4% while keeping peak RSS 55.3% below stock Candle on the short prompt.

The [long-context experiment](ATTENTION.md) adds `metal-attention` on top of `metal-vocab`. It shares cache reads across seven query heads on Metal and uses fused causal attention during prompt processing. At 3,968 input tokens on this M4, first text went from 4.61 to 2.22 seconds and paired decode throughput rose 6.8%. Median peak RSS fell by 30.2 MiB in the separate long-context comparison.

The [FP16 KV cache experiment](KV16.md) adds `metal-kv16` on top of `metal-attention`. At 3,968 input tokens on this M4, paired decode throughput rose 10.6% and Metal allocated 48 MiB less at first text. All 715 measured token choices matched the FP32 cache. FP16 rounding can change other replies. Short prompts showed little benefit, and one shader review took 4.3% longer overall.

The [prompt processing experiment](PREFILL.md) adds `metal-prefill` on top of `metal-kv16`. It combines the two Q5_0 feed-forward projections with SwiGLU, fuses prompt layout and cache writes, and skips unused work in the final layer. On this M4 the median paired time to first text fell by 25.0% across seven prompts. At 3,968 input tokens it fell from 2.89 to 2.12 seconds comparing per-build medians. The cache still holds 12 KiB per position and all measured logits matched `metal-kv16`.

The [cold startup experiment](STARTUP.md) adds `metal-startup` on top of `metal-prefill`. On this M4, a fresh process reached first text in 314 ms instead of 1,276 ms on the short Rust prompt. Peak RSS fell from 819 to 668 MiB. The loader still verifies both files in full on every load. The FP16 cache stays at 12 KiB per token, and all 715 measured next-token choices and their full scores matched the prefill build.

## Moving to the Mac Studio

Start with the [Studio handoff](STUDIO.md). It covers the native Medusa-Engine control and a separate llama.cpp Metal reference for Qwen4-35B-A3B. The [native Qwen4 reader](STUDIO.md#native-shard-probe) indexes both GGUF shards and reads individual embedding rows on demand. The [paired SHA-256 benchmark](STUDIO.md#paired-sha-256-benchmark) compares serial verification with the opt-in `qwen4-fast-verify` build using the same pinned files. Text generation still supports only the pinned Qwen2.5 model. Model files, executable tools and local benchmark logs stay outside Git.

## Run locally

This checkout has its own ignored model directory. No server, Python, model download or Medusa checkout is required at runtime. Use Rust 1.98 or newer to rebuild.

```sh
# From the project root after supplying the two files under Model data
cargo run --locked --release -- models/qwen-coder 'Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.' 64

# Rebuild the CPU path
cargo run --locked --release -- models/qwen-coder 'What does Rust ownership mean?' 96

# Select Metal explicitly on Apple silicon
cargo run --locked --release --features metal -- models/qwen-coder 'Write a Rust unit test.' 96

# Try the custom Q5_0 and Q8_0 kernels on the same device
cargo run --locked --release --features metal-gemv -- models/qwen-coder 'Write a Rust unit test.' 96

# Include the Q4_K and Q6_K feed-forward kernels
cargo run --locked --release --features metal-kquants -- models/qwen-coder 'Write a Rust unit test.' 96

# Try the fused Metal decoder
cargo run --locked --release --features metal-blocks -- models/qwen-coder 'Write a Rust unit test.' 96

# Include the Q8_0 vocabulary projection and greedy selection kernels
cargo run --locked --release --features metal-vocab -- models/qwen-coder 'Write a Rust unit test.' 96

# Include the FP32 grouped attention and KV cache kernels
cargo run --locked --release --features metal-attention -- models/qwen-coder 'Write a Rust unit test.' 96

# Store keys and values in FP16 and keep attention arithmetic in FP32
cargo run --locked --release --features metal-kv16 -- models/qwen-coder 'Write a Rust unit test.' 96

# Include the fused prompt kernels with the same FP16 KV cache
cargo run --locked --release --features metal-prefill -- models/qwen-coder 'Write a Rust unit test.' 96

# Include faster verified startup and tiled vocabulary uploads
cargo run --locked --release --features metal-startup -- models/qwen-coder 'Write a Rust unit test.' 96
```

Text streams to stdout. Device, input and generated token counts, stop reason and timings go to stderr. The CLI reports cumulative milliseconds to device creation (`device_ms`), a synchronized model (`load_ms`), first text (`first_ms`) and completion (`total_ms`). It defaults to 128 generated tokens. The Metal build fails if the device is unavailable. No path falls back to a network service.

### Model data

Only [Qwen2.5-Coder-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) is supported. On a new checkout, copy the two Apache-2.0 files below into `models/qwen-coder/`, or supply another directory as the first CLI argument. The [loader](src/lib.rs) checks exact byte sizes and SHA-256 digests before loading. The model files are excluded from Git and survive `cargo clean`.

| File | Bytes | Pinned source |
| --- | ---: | --- |
| `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | 491,400,064 | [Qwen GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/blob/ebb2015119c907b064c512bf053e945850b5875f/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf) |
| `tokenizer.json` | 7,031,645 | [Qwen tokenizer](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/blob/ea3f2471cf1b1f0db85067f1ef93848e38e88c25/tokenizer.json) |

### Embed the library

```rust
use medusa_engine::{Device, Engine, SYSTEM};
use std::ops::ControlFlow;

fn main() -> anyhow::Result<()> {
    let mut engine = Engine::load("models/qwen-coder", Device::Cpu)?;
    engine.generate(SYSTEM, "Write a small Rust function.", 64, |chunk| {
        print!("{chunk}");
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(())
}
```

Reuse one `Engine` to keep the verified weights loaded. The single-turn `generate` method accepts a system prompt and one user message. For conversations, supply the full text history to `generate_chat`, ending in a user message.

```rust
use medusa_engine::{Engine, Message, SYSTEM};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};

fn follow_up(engine: &mut Engine, interrupted: &AtomicBool) -> anyhow::Result<()> {
    let turns = [
        Message::User("Choose a language."),
        Message::Assistant("Rust."),
        Message::User("Show a unit test in that language."),
    ];
    engine.generate_chat(SYSTEM, &turns, 128,
        || Ok(interrupted.load(Ordering::Relaxed)),
        |chunk| {
            print!("{chunk}");
            Ok(ControlFlow::Continue(()))
        },
    )?;
    Ok(())
}
```

The engine polls before prefill, between 128-token prompt blocks, between decode steps, and after sampling before delivering a token. A true poll or `ControlFlow::Break(())` from the text callback returns `Finish::Cancelled`. Callback errors propagate. A sampled token suppressed by cancellation still counts in `generated_tokens`. Cancellation is cooperative: it cannot interrupt loading, tokenization or an in-flight forward call, and previously queued GPU work can finish after return. Every return clears the KV cache. The 4,096-token budget includes the system prompt, history, template delimiters and reserved output. Decoding is greedy and text-only. The library never executes generated text or tool calls.

The [MEDUSA-2 qualification](docs/qualification/medusa-2/README.md) records independent token-ID fixtures, full-context CPU/Metal checks, and Medusa session-resume evidence for this history API.

The [MEDUSA-3 qualification](docs/qualification/medusa-3/README.md) records asynchronous cancellation delays, post-signal work, silent-token handling and recovery on the same loaded CPU/Metal engine.

### Checked Metal startup

Enable `metal-startup` for the optimized FP16 path. Call
`Engine::load_metal(dir)` to require Metal. It verifies the local pair before
uploading any checkpoint tensor and never retries on another device.
`Engine::load(dir, Device::Cpu)` skips Metal discovery even in the same build.

```rust
use medusa_engine::{Engine, MetalInitError};
use std::path::Path;

fn open_gpu(dir: &Path) -> anyhow::Result<Engine> {
    Engine::load_metal(dir).inspect_err(|error| {
        if let Some(reason) = error.downcast_ref::<MetalInitError>() {
            eprintln!("{reason}");
        }
    })
}
```

The caller can distinguish `NotCompiled`, `UnsupportedOs`, `Unavailable`,
`UnsupportedDevice` and `Pipeline` on **load**. Only Medusa decides whether to
retry on CPU. Treat all unmarked errors as fatal, including allocation errors,
unknown driver failures and missing, changed or corrupt files. A file error
takes precedence over a simultaneous setup failure. Never retry generation or
replay a cancelled stream.

For diagnostics, `metal_device()` checks the device without reading the model or
compiling its shaders. Pass its entire result to `Engine::load_checked(dir, probe)`
to time discovery separately and preserve file error precedence.

The checked path targets native Apple silicon on macOS 15 or later. Candle
0.11.1 constructs a Metal residency set descriptor, which requires macOS 15.
Discovery checks for a non-removable, unified-memory Apple7-or-newer GPU with
room for the packed vocabulary buffer and 512 threads per group. Pipeline
creation checks SIMD width 32 and individual thread limits. Candle enumerates
again internally. The engine verifies device identity and contains unexpected
constructor panics in unwind builds. A constructor panic is a fatal error.

Run the offline checks with cached dependencies and the [pinned pair](#model-data).
The optimized command includes the invalid shader and missing function tests on
a real GPU. It skips the separate timing and quality benchmarks.

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --offline --locked --release --lib --test generation -- --include-ignored --test-threads=1
cargo test --offline --locked --release --features metal --lib --test generation -- --include-ignored --test-threads=1
cargo test --offline --locked --release --features metal-startup --lib --test generation -- --include-ignored --test-threads=1 --skip paired_ --skip _quality
```

## How to experiment

1. Keep the stock `reference` build as a control. Change the [model implementation](src/qwen2.rs) separately from the shared [generation loop](src/lib.rs).
2. Check the actual next-token scores and output. Run the same test with `--features reference,metal` for the GPU comparison.
3. Use the [fresh-process comparison](scripts/compare.sh) for startup and peak memory, and the [loaded Metal comparison](scripts/decode.sh) for per-token speed. The [first results](BENCHMARK.md) and [decoding results](DECODE.md) cover different workloads.

```sh
cargo fmt --check
cargo test --locked --release
# The remaining tests need the two model files.
RAYON_NUM_THREADS=4 cargo test --locked --release -- --include-ignored
RAYON_NUM_THREADS=4 cargo test --locked --release --features reference --lib match_stock -- --ignored --nocapture
RAYON_NUM_THREADS=4 cargo test --locked --release --features metal -- --include-ignored
RAYON_NUM_THREADS=4 cargo test --locked --release --features reference,metal --lib match_stock -- --ignored --nocapture

# On macOS, after caching the dependencies for all four builds
sh scripts/compare.sh > trial.csv
sh scripts/decode.sh > decode-trial.csv

# Compare metal with metal-gemv
sh scripts/compare.sh --gemv > gemv-startup-trial.csv
sh scripts/decode.sh --gemv > gemv-loaded-trial.csv

# Compare metal-gemv with metal-kquants
cargo test --locked --release --features metal-kquants --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --kquants > kquants-startup-trial.csv
sh scripts/decode.sh --kquants > kquants-loaded-trial.csv

# Compare metal-kquants with metal-blocks
cargo test --locked --release --features metal-blocks --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --blocks > blocks-startup-trial.csv
sh scripts/decode.sh --blocks > blocks-loaded-trial.csv

# Compare metal-blocks with metal-vocab
cargo test --locked --release --features metal-vocab --lib paired_metal_decode -- --ignored --nocapture
sh scripts/compare.sh --vocab > vocab-startup-trial.csv
sh scripts/decode.sh --vocab > vocab-loaded-trial.csv

# Compare metal-vocab with metal-attention, including longer prompts
cargo test --locked --release --features metal-attention --lib paired_metal_decode -- --ignored --nocapture
sh scripts/context.sh > attention-context-trial.csv
sh scripts/compare.sh --attention > attention-startup-trial.csv
sh scripts/decode.sh --attention > attention-loaded-trial.csv

# Compare FP32 and FP16 KV storage, including full-vocabulary score differences
cargo test --locked --release --features metal-kv16 --lib kv16_quality -- --ignored --nocapture
cargo test --locked --release --features metal-kv16 --lib paired_kv_decode -- --ignored --nocapture --test-threads=1
sh scripts/context.sh --kv16 > kv16-context-trial.csv
sh scripts/compare.sh --kv16 > kv16-startup-trial.csv

# Compare prompt processing against the FP16 control
cargo test --locked --release --features metal-prefill --lib prefill_quality -- --ignored --nocapture
cargo test --locked --release --features metal-prefill --lib paired_prefill -- --ignored --nocapture
awk -f scripts/prefill.awk target/prefill-pairs.csv
sh scripts/context.sh --prefill > prefill-context-trial.csv
sh scripts/compare.sh --prefill > prefill-startup-trial.csv

# Compare fresh processes, long-context memory and full vocabulary scores
sh scripts/startup.sh > target/startup.csv
awk -f scripts/startup.awk target/startup.csv
sh scripts/context.sh --startup > target/startup-context.csv
cargo test --locked --release --features metal-startup --lib startup_quality -- --ignored --nocapture

# Save the current implementation as a control before making further changes
cp target/decode/packed target/decode-control
# After changing the engine
sh scripts/decode.sh target/decode-control > next-trial.csv
```

Further experiments could measure startup after a reboot and peak memory over many varied turns. Keep the integrity checks in the normal load path.

## Upstream

[The Qwen2 module](src/qwen2.rs) adapts [Candle’s quantized Qwen2 model](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/quantized_qwen2.rs) under [Apache-2.0](LICENSE-CANDLE). The source header records the changes. Upstream crates remain pinned and unmodified. This project has no dependency on the Medusa agent or its extensions.
