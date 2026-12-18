# Mac Studio handoff

**The M5 Max Studio completed the initial baseline on 18 December 2026.** Clone [Medusa-Engine](https://github.com/bmeddeb/Medusa-Engine) on the Studio, start the session in that checkout and record results in the [private Kite handoff](https://kite.meddeb.me/kite/projects/81e11d4b-36c4-45f4-920f-755f18ffbdc9/pages/90241edc-331e-4236-945e-533744395114/). The existing [M4 measurements](STARTUP.md) used the Air and Qwen2.5-Coder-0.5B.

## Run on the Studio

Use a native Apple silicon shell, macOS with Xcode Command Line Tools, Rust 1.98 or newer, Cargo and Python 3.9 or newer. Use the local SSD with around 50 GB free for model files, builds, logs and paging. Start with an idle GPU. Check memory pressure in Activity Monitor during the large run and stop if the machine starts swapping heavily.

```sh
gh repo clone bmeddeb/Medusa-Engine ~/Medusa-Engine
cd ~/Medusa-Engine
sh scripts/studio.sh --download
```

If already cloned, run just the last command from the repository root. The script checks for a Mac Studio with at least 32 GiB. It records the actual chip and OS. It runs one model at a time. The approved Qwen4 download is for the Studio only. It has not been performed on the Air.

The first run needs internet access for missing Cargo dependencies, the two model sets and the verified [llama.cpp Mac archive](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) (17.6 MB). The CLI benchmarks run with networking and subprocess creation denied. When dependencies, tools and weights are cached, run `CARGO_NET_OFFLINE=true sh scripts/studio.sh` for a disconnected rerun.

## What the three runs establish

| Run | Engine and weights | Comparison |
| --- | --- | --- |
| 1 | Native Medusa-Engine, Qwen2.5-Coder-0.5B-Instruct Q4_K_M | Compare hardware against the M4 on the same code and model. Check `metal-prefill` vs `metal-startup` and stock Candle parity. |
| 2 | llama.cpp b13368, the same 0.5B GGUF | Establish how the independent reference behaves on this Mac. |
| 3 | llama.cpp b13368, Qwen4-35B-A3B UD-Q4_K_XL | Measure feasibility, memory and speed for the larger model. Check its outputs independently. |

**Native Qwen4 inference remains future work.** [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) combines Gated DeltaNet and sparse attention, routed experts and a large n-gram embedding table. The current [24-layer Qwen2 loader](src/qwen2.rs), template, kernels and exact tensor layouts are specialized for the control. Preserve its file checks. The native reader now handles the storage layer separately. Tokenizer parity, n-gram row selection, scale application, layer execution and reference logits remain future work. The 48 MiB cache number applies only to the native 0.5B model.

## Files and recovery

[Model pins](scripts/models.py) include exact revisions, byte counts and SHA-256 digests. Both model sets use Apache-2.0. The control uses the two [Qwen files](README.md#model-data) totaling 498 MB under `models/qwen-coder/`. The [two Unsloth shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL) go together in `models/qwen4/`. The 24.72 GB main file and 11.52 GB embedding file total 36.24 GB on disk. Only the text model is needed. Leave the numbering intact and point llama.cpp to the first file.

The [Unsloth guide](https://unsloth.ai/docs/models/qwen4) recommends UD-Q4_K_XL for 32 GB Macs. The initial full-offload trial hit 9.14 GiB of swap before the first reply. The Qwen4 runner now always uses the successful hybrid settings on the Studio. It uses six CPU threads and places the first 40 layers’ routed experts on CPU (`-ncmoe 40`). It keeps `-ngl 99` for other weights, FP16 K/V and `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` for on-demand embedding reads. Flash Attention is off. Repacking is disabled with `--no-repack` for completion and `--repack 0` for llama-bench. Actual residency depends on the prompt and macOS. Verification reads both shards in full before benchmarking, so the filesystem cache may be warm.

To resume a missing or interrupted stage, use the relevant commands below. A model download resumes its own `.part` file. Completed files are checked and never replaced. If verification fails, inspect the indicated file and move it aside before retrying. Running the model script without `--download` verifies local files only.

```sh
# Native control and the matching llama.cpp reference
python3 scripts/models.py control --download
sh scripts/native.sh
python3 -B scripts/reference.py control --fetch-tools

# Studio only, independent Qwen4 reference
python3 scripts/models.py qwen4 --download
python3 -B scripts/reference.py qwen4 --fetch-tools
```

## Repeat only the hybrid reference

From the Studio checkout with verified files and the cached b13368 archive, run the following commands. The runner rechecks both shard digests and the tool archive. The Python tests use mocks and require no models.

```sh
python3 -B scripts/test_reference.py
/usr/bin/caffeinate -i python3 -B -u scripts/reference.py qwen4
```

Compare the printed `target/llama-qwen4.*` results with the [original Studio handoff](https://kite.meddeb.me/kite/projects/81e11d4b-36c4-45f4-920f-755f18ffbdc9/pages/90241edc-331e-4236-945e-533744395114/). The original real-prompt medians were 22.646 and 22.852 seconds to first byte and 11.18 and 18.18 decode tokens/s at 56 and 1,068 input tokens. The highest reply RSS was 20.62 GiB. Synthetic medians were 119.19 and 162.18 prefill tokens/s at 512 and 3,968 input tokens and 28.73 decode tokens/s. Compare these separately. Each trial has a command record in `commands.jsonl`. Check `profile.json`, the swap and VM snapshots in `system.txt`, and the prompt counts, timings and hashes in `replies.csv`. Monitor pressure during the run, since the snapshots only capture the endpoints.

## Native shard probe

Run after the timed benchmark to keep the two workloads separate. On the Studio use the cached files and the existing Rust toolchain. The probe uses CPU and file I/O only.

```sh
cargo build --offline --locked --release --example qwen4_inspect
target/release/examples/qwen4_inspect models/qwen4 --headers-only
/usr/bin/time -l target/release/examples/qwen4_inspect models/qwen4
```

[The index](src/split.rs) reads little-endian GGUF v3 headers and skips flat tokenizer arrays. It checks split identifiers, total tensor count, names, supported block sizes, alignment, non-overlap and file bounds. Dimensions are in disk order, fastest first. The header-only command validates structure without authenticating payloads.

[The reader](src/qwen4.rs) opens the two files by pinned name and byte length. `Index::verify` streams both SHA-256 digests with a 1 MiB buffer **before** enabling weight reads. Verification reads all 36.24 GB once per handle. Reuse the returned `Weights` for many lookups. Keep the files immutable. `read_row` uses positional reads into a caller-sized buffer on the same descriptors. `embedding` decodes just one physical row of `per_layer_token_embd.weight` as Q4_0 or IQ4_NL. A physical row number is distinct from a tokenizer ID.

The full probe reports header and digest times separately, then prints SHA-256 for first, middle and last packed rows of both tables and the corresponding little-endian FP32 samples of the per-layer table. Compare these with independent reads on the Studio. The probe also rejects out-of-bounds lookups. These checks cover storage and row decoding only. For local tests without model files use `cargo test --locked --lib` on 64-bit Unix.

## Bring back the evidence

- **Native.** Keep the printed `target/native.*` directory. It contains system and revision details, source hashes, scores, fresh-process timings, a separate external first-byte timer, long-context results and a summary. The scratch log is in the printed `target/control.*` directory. The M4 baseline reached first text in 314 ms on 42 tokens and 682 ms on 1,054. The 715 decisions and all measured logits matched the prior FP16 build. Investigate a mismatch on the Studio before comparing speed.
- **Reference.** Each `target/llama-control.*` or `target/llama-qwen4.*` directory contains system and swap snapshots, sampled outputs, logs, `replies.csv` and `throughput.json`. The [runner](scripts/reference.py) uses FP16 K/V, greedy text generation, thinking off, no speculative decoding and a 4,096-token context for real prompts. It measures three fresh launches per prompt. First byte includes launch and the CLI wrapper. Review the actual text and the first trial separately. The CLI can append an end marker. Hash equality checks repeatability within a model. The tokenizer and token counts can differ across models.
- **Throughput.** Report medians from three synthetic llama-bench samples for 512 and 3,968 prompt tokens and 128 decode tokens. These are separate tests, independent of first-byte latency. Random token inputs can exercise different experts and disk pages than natural text. Check the logs for Metal and the lazy embedding configuration. Peak RSS, footprint and swap describe different aspects of memory use.
- **Kite.** Record the commit, chip, OS, available memory, model and backend, first-byte and prompt times, decode rate, memory observations and output checks. Capture the last successful stage and any errors. Report the native and reference runs separately. Leave model data, downloaded executables and raw logs in the ignored local directories. Review paths and content before sharing selected measurements.
