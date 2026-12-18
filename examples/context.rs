//! Three increasing context lengths on one freshly loaded Metal model.
use anyhow::{Result, ensure};
use medusa_engine::{Engine, Finish, SYSTEM};
use sha2::{Digest, Sha256};
use std::{ops::ControlFlow, time::Instant};

const TREE: &str = "Write a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests.";
const LIMIT: usize = 96;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args.next().unwrap_or_else(|| "models/qwen-coder".into());
    let compare_kv = args.next().as_deref() == Some("--kv16");
    let load = Instant::now();
    let device = medusa_engine::metal_device()?;
    let mut engine = Engine::load(model, device.clone())?;
    let md = device.as_metal_device()?;
    let initial = compare_kv.then(|| md.device().current_allocated_size());
    let load_us = load.elapsed().as_micros();
    for n in [1054, 2080, 3968] {
        let prompt = format!("{}\n{TREE}", " context".repeat(n - 44));
        let mut text = String::new();
        let mut first = None;
        let mut chunks = 0;
        let mut live = None;
        let start = Instant::now();
        let usage = engine.generate(SYSTEM, &prompt, LIMIT, |part| {
            if !part.is_empty() {
                first.get_or_insert_with(Instant::now);
                if compare_kv {
                    live.get_or_insert_with(|| md.device().current_allocated_size());
                }
                chunks += 1;
                text.push_str(part);
            }
            Ok(ControlFlow::Continue(()))
        })?;
        let end = Instant::now();
        let generated = usage.generated_tokens;
        let stopped = usage.finish == Finish::Stop;
        ensure!(
            usage.prompt_tokens == n
                && ((usage.finish == Finish::Limit && generated == LIMIT)
                    || (compare_kv && stopped && (1..=LIMIT).contains(&generated))),
            "unexpected usage for {n} input tokens: {usage:?}"
        );
        // At most one callback per non-stop token. Leave decode timings blank
        // when we cannot verify that text arrived on the first token.
        let timed = first.filter(|_| chunks + usize::from(stopped) == generated);
        ensure!(
            compare_kv || timed.is_some(),
            "buffered text at {n} input tokens"
        );
        let steps = generated - 1;
        let first_us = first
            .map(|t| t.duration_since(start).as_micros().to_string())
            .unwrap_or_default();
        let (decode_us, rate) = timed
            .map(|t| {
                let elapsed = end.duration_since(t);
                (
                    elapsed.as_micros().to_string(),
                    format!("{:.2}", steps as f64 / elapsed.as_secs_f64()),
                )
            })
            .unwrap_or_default();
        let extra = if let Some(initial) = initial {
            let live = live.map(|b| b.to_string()).unwrap_or_default();
            format!(",{:?},{initial},{live}", usage.finish)
        } else {
            String::new()
        };
        println!(
            "{n},{generated},{steps},{load_us},{first_us},{decode_us},{},{rate},{:x}{extra}",
            end.duration_since(start).as_micros(),
            Sha256::digest(text.as_bytes())
        );
    }
    Ok(())
}
