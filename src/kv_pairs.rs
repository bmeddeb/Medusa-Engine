//! Compare FP32 and FP16 KV caches on the same device. Both models stay loaded.
use super::*;
use crate::gemv_pairs::{ADD, TREE};
use std::{collections::BTreeMap, fmt::Write, time::Instant};

pub(super) type Case = (&'static str, String, usize, usize);

#[test]
#[ignore = "benchmark with two loaded models, requires Metal and local weights"]
fn paired_kv_decode() -> Result<()> {
    measure(standard_cases(), "target/kv16-pairs.csv")
}

pub(super) fn standard_cases() -> [Case; 5] {
    let context = |n: usize| format!("{}\n{TREE}", " context".repeat(n - 44));
    [
        ("short", ADD.to_owned(), 42, 64),
        ("code", TREE.to_owned(), 43, 128),
        ("context", context(1054), 1054, 96),
        ("2k", context(2080), 2080, 96),
        ("4k", context(3968), 3968, 96),
    ]
}

#[test]
#[ignore = "benchmark with two loaded models, requires Metal and local weights"]
fn paired_kv_decode_source() -> Result<()> {
    measure(source_cases()?, "target/kv16-source.csv")
}

pub(super) fn source_cases() -> Result<[Case; 2]> {
    let tok = tokenizer(Path::new("models/qwen-coder"))?;
    let case = |name, text: String| -> Result<_> {
        let n = prompt(&tok, SYSTEM, &text)?.len();
        check_budget(n, 96)?;
        Ok((name, text, n, 96))
    };
    let shader = format!(
        "Read the Metal shader below. How does it avoid invalid reads and handle missing keys in a partial tile?\n\n{}",
        include_str!("attention.metal")
    );
    let api = format!(
        "Read the Rust library below. Write a valid usage example for a consumer that aborts after two text chunks. Explain any lifetime constraints.\n\n{}",
        include_str!("lib.rs")
    );
    Ok([case("metal", shader)?, case("api", api)?])
}

fn measure(cases: impl IntoIterator<Item = Case>, path: &str) -> Result<()> {
    measure_pairs(
        cases,
        path,
        [
            ("attention", qwen2::Variant::Attention),
            ("kv16", qwen2::Variant::Kv16),
        ],
        6,
        None,
    )
}

pub(super) fn measure_pairs(
    cases: impl IntoIterator<Item = Case>,
    path: &str,
    variants: [(&str, qwen2::Variant); 2],
    pairs: usize,
    fixed_tokens: Option<usize>,
) -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = crate::metal_device()?;
    let load = |variant| -> Result<Engine> {
        let (file, mut reader) = weights(dir)?;
        Ok(Engine {
            model: Model::load(file, &mut reader, &device, variant)?,
            tokenizer: tokenizer(dir)?,
            device: device.clone(),
        })
    };
    let [(control, a), (candidate, b)] = variants;
    let mut engines = [(control, load(a)?), (candidate, load(b)?)];
    let mut replies = BTreeMap::new();
    let mut csv = String::from(
        "case,pair,order,variant,prompt_tokens,steps,elapsed_us,tokens_per_s,sha256,first_us,generated_tokens,finish,total_us\n",
    );
    for (case, prompt, input, limit) in cases {
        let limit = fixed_tokens.unwrap_or(limit);
        // Pair zero warms both models. Alternate which variant goes first.
        for pair in 0..=pairs {
            for order in [1, 2] {
                let (name, engine) = &mut engines[(pair + order) % 2];
                let mut text = String::new();
                let mut first = None;
                let mut chunks = 0;
                let start = Instant::now();
                let usage = engine.generate(SYSTEM, &prompt, limit, |part| {
                    if !part.is_empty() {
                        first.get_or_insert_with(Instant::now);
                        chunks += 1;
                        text.push_str(part);
                    }
                    Ok(ControlFlow::Continue(()))
                })?;
                let end = Instant::now();
                let generated = usage.generated_tokens;
                let stopped = usage.finish == Finish::Stop;
                ensure!(
                    usage.prompt_tokens == input
                        && ((stopped && (1..=limit).contains(&generated))
                            || (usage.finish == Finish::Limit && generated == limit)),
                    "unexpected {name} usage on {case} pair {pair}: {usage:?}"
                );
                if fixed_tokens.is_some() {
                    ensure!(
                        usage.finish == Finish::Limit && chunks == limit,
                        "{name} {case} pair {pair} did not emit one text chunk per token"
                    );
                }
                if pair == 0 {
                    continue;
                }
                let steps = generated - 1;
                let first_us = first
                    .map(|t| t.duration_since(start).as_micros().to_string())
                    .unwrap_or_default();
                // A stop token takes a step but emits no text. Only report a
                // decode rate if every other token emitted its own chunk.
                let (elapsed_us, rate) = first
                    .filter(|_| chunks + usize::from(stopped) == generated)
                    .map(|t| {
                        let elapsed = end.duration_since(t);
                        (
                            elapsed.as_micros().to_string(),
                            format!("{:.2}", steps as f64 / elapsed.as_secs_f64()),
                        )
                    })
                    .unwrap_or_default();
                let hash = format!("{:x}", Sha256::digest(text.as_bytes()));
                writeln!(
                    csv,
                    "{case},{pair},{order},{name},{input},{steps},{elapsed_us},{rate},{hash},{first_us},{generated},{:?},{}",
                    usage.finish,
                    end.duration_since(start).as_micros()
                )?;
                replies.insert(format!("{case}-{name}-{hash}.txt"), text);
            }
        }
        eprintln!("{case} completed {pairs} pairs");
    }
    // Preserve each distinct reply for inspection without timing file I/O.
    let out = Path::new("target").join(format!("{candidate}-examples"));
    std::fs::create_dir_all(&out)?;
    for (name, text) in replies {
        std::fs::write(out.join(name), text)?;
    }
    std::fs::write(path, csv)?;
    Ok(())
}
