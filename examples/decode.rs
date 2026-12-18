//! Loaded Metal decoding. One warmup per prompt, then three timed replies.
use anyhow::{Context, Result, ensure};
use medusa_engine::{Engine, Finish, SYSTEM};
use sha2::{Digest, Sha256};
use std::{ops::ControlFlow, time::Instant};

const ADD: &str = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.";
const TREE: &str = "Write a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests.";

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/qwen-coder".into());
    let long = format!("{}\n{TREE}", " context".repeat(1010));
    let cases = [
        ("short", ADD, 42, 64, 30, Finish::Stop),
        ("code", TREE, 43, 128, 128, Finish::Limit),
        ("context", &long, 1054, 96, 96, Finish::Limit),
    ];
    let mut engine = Engine::load(model, medusa_engine::metal_device()?)?;
    for (name, prompt, input_len, limit, output_len, finish) in cases {
        // Validate the timer boundary before measuring. A multibyte fragment
        // buffered by the tokenizer would otherwise inflate the reported rate.
        let first = engine.generate(SYSTEM, prompt, limit, |_| Ok(ControlFlow::Break(())))?;
        ensure!(
            first.finish == Finish::Cancelled && first.generated_tokens == 1,
            "{name} did not emit text on its first token"
        );
        for trial in 0..=3 {
            let mut text = String::new();
            let mut first = None;
            let usage = engine.generate(SYSTEM, prompt, limit, |part| {
                first.get_or_insert_with(Instant::now);
                text.push_str(part);
                Ok(ControlFlow::Continue(()))
            })?;
            let elapsed = first.context("empty reply")?.elapsed();
            ensure!(
                usage.prompt_tokens == input_len
                    && usage.generated_tokens == output_len
                    && usage.finish == finish,
                "{name} trial {trial} changed token counts or stop reason: {usage:?}"
            );
            if name == "short" {
                ensure!(
                    text == include_str!("../tests/add.txt").trim_end(),
                    "wrong add response"
                );
            }
            // All fixtures emit text on their first sampled token. The last
            // step includes the stop token for 'short' and KV teardown for all.
            let steps = usage.generated_tokens - 1;
            println!(
                "{name},{trial},{input_len},{steps},{},{:.2},{:x}",
                elapsed.as_micros(),
                steps as f64 / elapsed.as_secs_f64(),
                Sha256::digest(text.as_bytes())
            );
        }
    }
    Ok(())
}
