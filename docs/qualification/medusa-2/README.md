# MEDUSA-2: role history and token budgets

All acceptance checks passed on Apple M5 Max, macOS 27.2.1. The runtime is
unchanged from Engine `8854f88f681ea09ad81322fba0e639ecce3108cf`, already pinned by
Medusa main `b02db9b925cc4250ca139be083cec3c49b92b1ca`. This change supplies the
missing independent input-token fixtures and repeatable regression tests.

| Acceptance criterion | Evidence |
| --- | --- |
| Ordered role boundaries; literal markers stay text | Six exact-ID fixtures and existing marker tests pass on CPU and `metal-startup`. |
| Unsupported roles/content rejected; automatic tools disabled | Two existing Medusa provider tests pass against merged main; unsupported tool results, tool calls and images fail before model loading, and tools are absent from the text payload. |
| Single-turn, follow-up, resumed, Unicode, literal-marker fixtures | 361 IDs match the independent reference, including 42 for the original addition request and 100 for its follow-up. The sixth fixture covers empty text and newlines. |
| Original addition output unchanged | Both devices produce the exact `tests/add.txt` answer at 42 input / 30 output tokens. The fresh Medusa CPU build also passes plain/JSON streaming and output-limit checks. |
| Full context and one-token overflow | Both devices generate 64 output tokens from 4,032 input tokens. A 4,033-token request with the same output budget fails before even the first prefill cancellation poll or output callback. |
| Preserve history and clear KV state after rejection | The same loaded engine produces identical follow-up text, input/output counts and finish reason before and after the full-context turn and rejected overflow. Actual Medusa disk-session resume and failed-turn recovery also pass. |

## Independent reference

[`chat_cases.json`](../../../tests/fixtures/chat_cases.json) contains separately
written complete ChatML references and source messages. The generator never
imports Medusa or calls `chat_prompt`. Installed llama.cpp `llama-tokenize`
(build 12359, commit `b1b770d90`) reads the pinned GGUF vocabulary without
inference, BOS insertion, escape processing or network access. Ordinary cases
parse the reference's structural control tokens. For the literal-marker case,
the reference explicitly supplies trusted control IDs and tokenizes all text
spans with special parsing disabled.

The pinned `tokenizer.json` specifies NFC normalization. The first raw
llama.cpp comparison did not apply it and failed on decomposed `café`:
[`chat-tokens.log`](chat-tokens.log) retains that failure. The reference now
applies the specification with Python `unicodedata.normalize("NFC", ...)`
before BPE. The engine already obeyed the specification and needed no fix.
The corrected Unicode case has 60 tokens, and
[`chat-tokens-nfc.log`](chat-tokens-nfc.log) retains all passing comparisons.
Expected IDs were not copied from the native engine.

The generator checks the exact model/tokenizer hashes and the NFC configuration.
[`chat_tokens.provenance.json`](../../../tests/fixtures/chat_tokens.provenance.json)
records the reference executable, libraries, Unicode version, model, tokenizer,
official template source, and frozen-file hashes. Normal runs check the frozen
IDs; replacing them requires explicit `--write`.

## Reproduce

Supply the existing pinned 0.5B model/tokenizer pair in `models/qwen-coder` and
an installed `llama-tokenize`. These commands download nothing:

```sh
python3 scripts/chat_fixtures.py
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cargo test --offline --locked --release --lib -- --include-ignored --nocapture --test-threads=1
cargo test --offline --locked --release --test generation -- --include-ignored --nocapture --test-threads=1
cargo test --offline --locked --release --features metal-startup --lib tests:: -- --include-ignored --nocapture --test-threads=1
cargo test --offline --locked --release --features metal-startup --test generation -- --include-ignored --nocapture --test-threads=1
cargo fmt --all --check
cargo clippy --offline --locked --release --lib --test generation --features metal-startup -- -D warnings
```

Results: 19 CPU unit tests, 4 CPU generation tests, 36 Metal unit tests and
4 Metal generation tests passed. The Metal unit filter excludes standalone
quality/timing experiments. Fixture regeneration, formatting and Clippy passed.

In a clean Medusa checkout at the main commit above:

```sh
cargo build --offline --locked --release --no-default-features --bin medusa
cargo test --offline --locked --release --no-default-features --bin medusa provider::embedded::tests -- --nocapture --test-threads=1
MEDUSA_BIN=/absolute/path/to/built/medusa MEDUSA_MODEL_DIR=/absolute/path/to/qwen-coder \
  python3 tests/embedded.py Embedded.test_plain_stream_once Embedded.test_json_stream_and_limit Embedded.test_session_resume Embedded.test_over_budget_recovery
```

Both provider tests and all four integration tests passed. The integration
harness denies network access and process creation in each Medusa subprocess.
It checks actual saved/resumed sessions, terminal rendering and virtual routing
as part of session resume. This is separate from the engine fixture's borrowed
versus owned history comparison.

[`manifest.json`](manifest.json) records the exact source hashes, executable
hashes, toolchain and raw-log hashes. Builds emitted an existing `rust-objcopy`
warning about a missing `libLLVM.dylib` while stripping; compilation and tests
succeeded. These results make no archive, signing, large-model or general model
correctness claim. No production source, model files or dependency pins changed.
