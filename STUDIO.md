# Mac Studio handoff

## Hybrid results on 18 December 2026

The 36 GiB M5 Max Studio (macOS 27.2.1, 18 CPU cores, 32 GPU cores) ran the verified Qwen4-35B-A3B UD-Q4_K_XL pair twice using llama.cpp b13368. Both runs used the Studio’s local hybrid script with the runner from `cdb79b6` and identical settings. The branch packages those settings in [reference.py](scripts/reference.py) for subsequent runs. The native Qwen4 reader was outside these timings. The separate [M4 results](STARTUP.md) used Qwen2.5-Coder-0.5B.

| Metric | Initial | Repeat |
| --- | ---: | ---: |
| Short prompt, first byte (56 tokens) | 22.646 s | 20.507 s |
| Longer prompt, first byte (1,068 tokens) | 22.852 s | 24.094 s |
| Highest reply RSS across six trials | 20.62 GiB | 19.87 GiB |
| Synthetic prefill, 512 tokens | 119.19 tok/s | 109.06 tok/s |
| Synthetic prefill, 3,968 tokens | 162.18 tok/s | 160.58 tok/s |
| Synthetic decode, 128 tokens | 28.73 tok/s | 27.08 tok/s |
| Synthetic peak RSS | 20.49 GiB | 19.61 GiB |
| Additional system swap-outs | 0 MiB | 0 MiB |

First-byte times and throughputs are medians of three trials per case. Decode was 5.7% lower on repeat, within the spread of the initial samples. No code or placement change was under test. Memory pressure stayed normal and swap in use fell from 7,961.94 to 7,897.94 MiB during the repeat. [Sample measurements](benchmarks/qwen4/hybrid.csv) include rounded synthetic samples and median reply measurements from both runs.

All six replies matched their earlier SHA-256 hashes. The short reply included a correct addition function with extra prose. The longer reply used the 96-token budget for planning and omitted the requested tree implementation. Reproducibility alone does not establish answer quality.

## Run on the Studio

Use a native Apple silicon shell, macOS with Xcode Command Line Tools, Rust 1.98 or newer, Cargo and Python 3.9 or newer. Use the local SSD with around 50 GB free for model files, builds, logs and paging. Start with an idle GPU. Check memory pressure in Activity Monitor during the large run and stop if the machine starts swapping heavily.

```sh
gh repo clone bmeddeb/Medusa-Engine ~/Medusa-Engine -- --branch qwen4-hybrid-loader
cd ~/Medusa-Engine
sh scripts/studio.sh --download
```

For an existing checkout, use the branch containing the hybrid runner before starting the script. The script checks for a Mac Studio with at least 32 GiB. It records the actual chip and OS. It runs one model at a time. The approved Qwen4 download is for the Studio only. It has not been performed on the Air.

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
python3 -B scripts/watch_hybrid.py
```

## Repeat only the hybrid reference

From the Studio checkout with verified files and the cached b13368 archive, run the following commands. The runner rechecks both shard digests and the tool archive. The Python tests use mocks and require no models.

```sh
python3 -B -m unittest discover -s scripts
/usr/bin/caffeinate -i python3 -B scripts/watch_hybrid.py
```

The [monitor](scripts/watch_hybrid.py) records system pressure, swap usage and cumulative swap-outs every two seconds in `target/hybrid-memory.*.csv`. It stops its benchmark process group if new system swap-outs reach 1 GiB. As an extra precaution, it skips launch under critical pressure and stops after three consecutive critical readings. Other processes can affect those system-wide counters.

Compare the printed `target/llama-qwen4.*` results with the [original Studio handoff](https://kite.meddeb.me/kite/projects/81e11d4b-36c4-45f4-920f-755f18ffbdc9/pages/90241edc-331e-4236-945e-533744395114/). Compare real prompts and synthetic throughput separately. The runner records command arguments in `commands.jsonl`, settings in `profile.json`, swap and VM snapshots in `system.txt`, and prompt counts, timings and hashes in `replies.csv`.

## Native shard probe

Run after the timed benchmark to keep the two workloads separate. On the Studio use the cached files and the existing Rust toolchain. The probe uses CPU and file I/O only.

```sh
cargo build --offline --locked --release --example qwen4_inspect
target/release/examples/qwen4_inspect models/qwen4 --headers-only
/usr/bin/time -l target/release/examples/qwen4_inspect models/qwen4
```

[The index](src/split.rs) reads little-endian GGUF v3 headers and skips flat tokenizer arrays. It checks split identifiers, total tensor count, names, supported block sizes, alignment, non-overlap and file bounds. Dimensions are in disk order, fastest first. The header-only command validates structure without authenticating payloads.

[The reader](src/qwen4.rs) opens the two files by pinned name and byte length. `Index::verify` checks both full SHA-256 digests **before** enabling weight reads. Verification reads all 36.24 GB once per handle. Reuse the returned `Weights` for many lookups. Keep the files immutable. `read_row` uses positional reads into a caller-sized buffer on the same descriptors. `embedding` decodes just one physical row of `per_layer_token_embd.weight` as Q4_0 or IQ4_NL. A physical row number is distinct from a tokenizer ID.

The full probe reports header and digest times separately, then prints SHA-256 for first, middle and last packed rows of both tables and the corresponding little-endian FP32 samples of the per-layer table. The probe also rejects out-of-bounds lookups. These checks cover storage and row decoding only. For local tests without model files use `cargo test --locked --lib` on 64-bit Unix.

## Paired SHA-256 benchmark

**Use `qwen4-fast-verify` for Studio reader experiments.** It cut median wall time by 52.81 s (83.9%) on the two real Qwen4 shards. The probe ends after indexing, full verification and sample row reads. It measures neither token generation nor first-token latency.

On 18 December 2026 the 36 GiB M5 Max Studio ran [three alternating pairs](benchmarks/qwen4/verification.csv) at `7414bfe` with Rust 1.98.0 on macOS 27.2.1 (26B131). Each process opened 36,239,364,384 bytes of existing data. Networking and shard writes were denied. The OS cache was left intact. The Studio confirmed the native Cargo output path for both builds.

| Median of three launches per build | Serial | Accelerated |
| --- | ---: | ---: |
| Wall time through sampled row reads | 62.93 s | 10.12 s |
| Full SHA-256 verification | 62.825 s | 10.073 s |
| Header indexing | 6.898 ms | 6.920 ms |
| Peak process RSS | 3.59 MiB | 3.14 MiB |
| Peak process footprint | 2.81 MiB | 2.33 MiB |

Median paired speedups were 6.334× for wall time and 6.335× for hashing. Each is the median of three serial-to-accelerated ratios. Dividing the two wall-time medians gives 6.22×. Accelerated wall times ranged from 9.92 to 10.25 s. Pressure stayed normal with zero additional swap-outs. These memory figures cover the reader process only.

[MEDUSA-1](https://kite.meddeb.me/kite/browse/MEDUSA-1/) reports six successful launches. Every launch indexed 912 tensors, verified both pinned file hashes and matched all six packed and three decoded row hashes. Independent parsing and IQ4_NL decoding on the Studio confirmed those nine row hashes. The earlier single observation at `c586844` is excluded from this comparison.

Keep the feature opt-in while [MEDUSA-5](https://kite.meddeb.me/kite/browse/MEDUSA-5/) separates storage effects from hashing and concurrency. Medusa 0.4 can proceed with the existing text-only Qwen2.5 CPU path. [History support](https://kite.meddeb.me/kite/browse/MEDUSA-2/) and [cancellation during prefill](https://kite.meddeb.me/kite/browse/MEDUSA-3/) are the next engine priorities for integration.

### Reproduce the comparison

The default verifier uses `sha2` to read one file at a time in 1 MiB chunks. The opt-in `qwen4-fast-verify` build uses `ring` with one SHA-256 context per file. The calling thread reads the large file while a scoped worker reads the embedding file. Two 256 KiB buffers use 512 KiB in total. Thread stacks, code and OS file caching have separate memory costs. Neither build needs Metal.

Both paths read every byte in order from each indexed file descriptor. Both require the exact pinned length, EOF and SHA-256 digest for **each** shard. A short read, extra data, digest failure or detected change prevents access to weights. The worker joins and both files pass a second metadata check before the reader returns. There is no digest cache. Metadata checks guard against ordinary edits during verification and row reads. Keep files immutable while open.

Run a single accelerated probe with the Studio’s cached models.

```sh
cargo run --offline --locked --release --features qwen4-fast-verify --example qwen4_inspect -- models/qwen4
```

Run the paired comparison from the repository root with the offline Cargo cache available.

```sh
python3 -B scripts/verify_qwen4.py models/qwen4
```

The [runner](scripts/verify_qwen4.py) builds both releases offline, checks the feature flags on Cargo’s reported executables and runs three pairs of fresh processes in alternating order. It never downloads models, starts llama.cpp or flushes OS caches. Use `--pairs 4` for equal numbers of launches in each order.

Each trial must verify both shards, report the expected architecture and 912 tensors, and match the [six packed and three decoded row digests](benchmarks/qwen4/rows.csv) independently checked on the Studio. The runner stops on the first failure. Logs and `trials.csv` stay under the printed `target/verify-qwen4.*` directory. Compare the median of paired baseline / fast timings, inspect the first launch separately, and check both peak RSS and peak footprint in bytes. Record swap activity and cache conditions alongside the measurements.

### M4 Air verification check

On 18 December 2026, a standalone release harness exercised `Index::verify` from `7414bfe` on two **synthetic sparse files** with the same byte counts as the real shards. Each file had a small GGUF header, three fixture rows and a distinct end marker. Python’s `hashlib` independently supplied the expected digests. The Air allocated only 60 KiB on disk for both files, so this tests hashing at full length with minimal storage traffic.

| Median of three runs | Serial | Accelerated |
| --- | ---: | ---: |
| Verification | 66.202 s | 9.555 s |
| Peak RSS | 2.86 MiB | 2.53 MiB |
| Peak footprint | 2.17 MiB | 1.70 MiB |

The [six Air trials](benchmarks/qwen4/air-sparse.csv) passed both full digest checks and the fixture row checks. Median paired SHA-256 speedup was 6.96×. Each process ran separately under `/usr/bin/time -l`. After the first serial trial the harness was restarted with identical fixture digests to correct its timing parser. These measurements exclude real model I/O, the 912-tensor index and generation.

## Bring back the evidence

- **Native.** Keep the printed `target/native.*` directory. It contains system and revision details, source hashes, scores, fresh-process timings, a separate external first-byte timer, long-context results and a summary. The scratch log is in the printed `target/control.*` directory. The M4 baseline reached first text in 314 ms on 42 tokens and 682 ms on 1,054. The 715 decisions and all measured logits matched the prior FP16 build. Investigate a mismatch on the Studio before comparing speed.
- **Reference.** Each `target/llama-control.*` or `target/llama-qwen4.*` directory contains system and swap snapshots, sampled outputs, logs, `replies.csv` and `throughput.json`. The [runner](scripts/reference.py) uses FP16 K/V, greedy text generation, thinking off, no speculative decoding and a 4,096-token context for real prompts. It measures three fresh launches per prompt. First byte includes launch and the CLI wrapper. Review the actual text and the first trial separately. The CLI can append an end marker. Hash equality checks repeatability within a model. The tokenizer and token counts can differ across models.
- **Throughput.** Report medians from three synthetic llama-bench samples for 512 and 3,968 prompt tokens and 128 decode tokens. These are separate tests, independent of first-byte latency. Random token inputs can exercise different experts and disk pages than natural text. Check the logs for Metal and the lazy embedding configuration. Peak RSS, footprint and swap describe different aspects of memory use.
- **Kite.** Record the commit, chip, OS, available memory, model and backend, first-byte and prompt times, decode rate, memory observations and output checks. Capture the last successful stage and any errors. Report the native and reference runs separately. Leave model data, downloaded executables and raw logs in the ignored local directories. Review paths and content before sharing selected measurements.
