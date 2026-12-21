# MEDUSA-3: cancellation and recovery

Engine `181d579d58127a316c6da18b82e8b6fd629c45e0` fixes a cancellation gap in the
final prefill/decode forward pass. Previously, a signal received during that
pass could still produce text and, at a one-token output limit, return `Limit`.
The engine now polls after sampling, before text delivery and stop/limit
handling. A sampled but suppressed token still counts in usage. The existing
pre-forward checks, consumer `Break`, error propagation and KV cleanup remain.

The regression was first observed on the previous runtime in
[`before-cpu.log`](before-cpu.log): cancellation during the 42-token final
prefill produced one late chunk and returned `Limit`. The corrected test returns
`Cancelled`, counts the one sampled token, and emits no chunk.

## Measured cancellation

Three observations per stage per device passed on Apple M5 Max, macOS 27.2.1,
Rust 1.98.0, using the existing verified Qwen2.5-Coder-0.5B Q4_K_M pair. These
24 trials are recorded in [`cancellation.jsonl`](cancellation.jsonl). Times are
milliseconds from the flag signal; they are observations, not latency limits.

| Stage | CPU return median / max | Metal return median / max | Metal GPU-fenced median |
| --- | ---: | ---: | ---: |
| Before prefill | 0.412 / 0.419 | 0.397 / 0.487 | 0.451 |
| During second 128-token prefill block | 1160.212 / 1160.295 | 0.237 / 0.865 | 28.362 |
| During final prefill, one-token output limit | 393.853 / 394.113 | 8.609 / 8.618 | 8.662 |
| During decoding | 11.288 / 11.438 | 1.342 / 1.405 | 1.443 |

Every trial asserts that the signal occurred inside the selected forward call,
that no new forward began or chunk was delivered after that signal, that the
finish reason is `Cancelled`, and that sampled-token counts match the observed
forward results. Every trial then regenerates the original addition answer on
the same loaded engine and matches the clean text, 42 input / 30 output usage,
and `Stop` reason.

Cancellation remains cooperative. The CPU must finish the current forward
call; the observed 128-token block took about 1.16 seconds. Metal can return
before already queued GPU work finishes. The timing test fences **after** return
to report that tail separately. The second-block trial had submitted 256 input
tokens at signal time, with 128 in the interrupted host call. This is an upper
bound on input work already submitted, not a GPU kernel or completed-token
count. First-sample/decode cancellation can finish sampling one token after the
signal; that token is counted and suppressed. There is no promise of zero work
after arbitrary signal timing or interruption of loading/tokenization.
Cancellation takes effect when a poll observes it; these measurements do not
establish an atomic cutoff between an external signal and callback delivery.

Instrumentation is confined to `cfg(test)` and measures host forward-call
boundaries. A separate thread sets the flag about 100 microseconds after a
forward-entry notification. The generation thread does not wait for that
signal. The test rejects runs where scheduling missed the selected forward.
Production binaries contain neither the observer nor the post-return fence.

## Recovery and silent output

On both CPU and optimized `metal-startup`, the second qualification test passes:

- Immediate reuse after mid-prefill cancellation, **without** an intervening
  explicit GPU fence or weight reload.
- Cancellation on sampled ID 9284, independently checked to emit no text from
  the streaming decoder because its UTF-8 sequence is incomplete. The fixed
  real-model prompt is ``Print `🫠` exactly.``.
- Poll error and consumer error retain their original `io::Error` types;
  no later output callback occurs.
- Legacy callback `Break` and output-limit exits retain their usage and finish
  semantics.
- A clean generation matches exactly after **each** of those exits.

The first proposed silent fixture instead generated a complete party emoji;
its assumption failed on both devices. Those diagnostic runs and the fixture
probes are retained (`cpu-cancellation.log`, `metal-cancellation.log`,
`silent-probe*.log`). They are not counted as passing qualification. The final
`cpu-final.log` and `metal-final.log` pass both tests with the incomplete-token
fixture. These tests do not establish general model correctness.

Broader regressions passed: 19 CPU unit + 4 CPU generation tests, and 39 Metal
unit + 4 Metal generation tests, excluding the two separately run qualification
tests and standalone timing/quality experiments. MEDUSA-2's independent token
fixtures, full context boundary and original output all still pass. Formatting
and Clippy (including test targets) pass.

## Medusa integration

Medusa source `2d19867ad6a1effcf39bb048796a1d05c2784167` pins the exact fixed
Engine revision. Its workspace checks pass (145 tests; 3 pre-existing optional
tests ignored). The legacy embedded suite passes 10 tests in a CPU-only build
and 10 in a Metal-enabled build. **That legacy suite selects CPU by default in
both builds.** Explicit Metal terminal coverage is recorded separately by
`tests/qualify_cancel.py`, which asserts the active device rather than inferring
it from build features. The runner is recorded at Medusa
`9d745f525a5905d4c48c9be3cda3185e78ea664e`.

The first explicit terminal run stopped at an outdated harness assertion that
required zero sampled tokens during pre-output cancellation. The fix can
correctly suppress a token sampled by final prefill while reporting one output
token. The harness now requires empty visible text and accepts zero or one
sampled token; it still rejects any missed pre-output interruption. The initial
log and partial result are retained as `terminal.log` and
`terminal-initial.jsonl`.

All 16 final PTY trials pass: two repetitions per backend, regular/fullscreen
mode, and pre-output/decode stage. Each asserts the requested device is active,
an aborted transcript, no PTY bytes during the 50 ms observation after the editor
is ready, restored terminal settings, and exact clean-run text/usage on retry.
[`terminal-final.jsonl`](terminal-final.jsonl) retains all trials.

| Terminal stage | CPU ready median / max (ms) | Metal ready median / max (ms) |
| --- | ---: | ---: |
| Before visible output, 1,842-token prompt | 1137.031 / 1161.294 | 185.850 / 186.180 |
| After first visible code fence | 5.689 / 11.499 | 1.648 / 1.653 |

The pre-output cases recorded zero visible text: CPU counted zero sampled
tokens; Metal counted one suppressed token. During decoding, bytes after the
trigger fence ranged from 1 on CPU to 1–13 on Metal, including already buffered
output. Those byte counts are not a measure of post-signal model work. The
external PTY trigger cannot identify an internal prefill block; use the native
instrumented trials for that distinction.

The evidence manifest records exact source and executable hashes. Compilation
emitted the existing `rust-objcopy` missing-`libLLVM.dylib` stripping warning;
builds and execution succeeded. No archive/signing claim is made.

## Reproduce

Use cached dependencies and the pinned local model pair. These commands do not
download models:

```sh
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --offline --locked --release --lib cancellation:: -- --ignored --nocapture --test-threads=1
cargo test --offline --locked --release --features metal-startup --lib cancellation:: -- --ignored --nocapture --test-threads=1
cargo test --offline --locked --release --lib --test generation -- --include-ignored --nocapture --test-threads=1 --skip cancellation::
cargo test --offline --locked --release --features metal-startup --lib --test generation -- --include-ignored --nocapture --test-threads=1 --skip cancellation:: --skip paired_ --skip _quality
cargo fmt --all --check
cargo clippy --offline --locked --release --lib --tests --features metal-startup -- -D warnings
```

In the companion Medusa checkout:

```sh
cargo test --offline --locked --release --workspace
cargo build --offline --locked --release
MEDUSA_BIN=/path/to/medusa MEDUSA_MODEL_DIR=/path/to/qwen-coder python3 tests/embedded.py
python3 tests/qualify_cancel.py --candidate /path/to/metal-enabled-medusa --model-dir /path/to/qwen-coder --output /new/path/terminal.jsonl --repeats 2
```
