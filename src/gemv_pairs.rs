//! Timing only. Use separate processes for memory comparisons.
use super::*;
use std::{fmt::Write, time::Instant};

pub(super) const ADD: &str = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.";
pub(super) const TREE: &str = "Write a Rust implementation of a binary search tree with insert, remove and find methods. Include detailed comments and unit tests.";

#[test]
#[ignore = "benchmark with two loaded models, requires Metal and local weights"]
fn paired_metal_decode() -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = Device::new_metal(0)?;
    let (file, mut reader) = weights(dir)?;
    let (before, after, path, variant) = if cfg!(feature = "metal-attention") {
        (
            "vocab",
            "attention",
            "target/attention-pairs.csv",
            qwen2::Variant::Vocab,
        )
    } else if cfg!(feature = "metal-vocab") {
        (
            "blocks",
            "vocab",
            "target/vocab-pairs.csv",
            qwen2::Variant::Blocks,
        )
    } else if cfg!(feature = "metal-blocks") {
        (
            "kquants",
            "blocks",
            "target/block-pairs.csv",
            qwen2::Variant::KQuants,
        )
    } else if cfg!(feature = "metal-kquants") {
        (
            "gemv",
            "kquants",
            "target/kquants-pairs.csv",
            qwen2::Variant::Gemv,
        )
    } else {
        (
            "packed",
            "gemv",
            "target/gemv-pairs.csv",
            qwen2::Variant::Packed,
        )
    };
    let mut control = Engine {
        model: Model::load(file, &mut reader, &device, variant)?,
        tokenizer: tokenizer(dir)?,
        device: device.clone(),
    };
    #[cfg(not(feature = "metal-kv16"))]
    let mut candidate = Engine::load(dir, device)?;
    #[cfg(feature = "metal-kv16")]
    let mut candidate = {
        // Keep the older benchmark specific to the FP32 attention path.
        let (file, mut reader) = weights(dir)?;
        Engine {
            model: Model::load(file, &mut reader, &device, qwen2::Variant::Attention)?,
            tokenizer: tokenizer(dir)?,
            device,
        }
    };
    let long = format!("{}\n{TREE}", " context".repeat(1010));
    #[cfg(feature = "metal-attention")]
    let medium = format!("{}\n{TREE}", " context".repeat(2080 - 44));
    #[cfg(feature = "metal-attention")]
    let full = format!("{}\n{TREE}", " context".repeat(3968 - 44));
    let cases = [
        ("short", ADD, 42, 64, 30, Finish::Stop, 8),
        ("code", TREE, 43, 128, 128, Finish::Limit, 16),
        ("context", &long, 1054, 96, 96, Finish::Limit, 8),
        #[cfg(feature = "metal-attention")]
        ("2k", &medium, 2080, 96, 96, Finish::Limit, 6),
        #[cfg(feature = "metal-attention")]
        ("4k", &full, 3968, 96, 96, Finish::Limit, 6),
    ];
    let timing = cfg!(feature = "metal-vocab");
    let mut csv =
        String::from("case,pair,order,variant,prompt_tokens,steps,elapsed_us,tokens_per_s,sha256");
    if timing {
        csv.push_str(",first_us");
    }
    csv.push('\n');
    for (case, prompt, input, limit, tokens, finish, pairs) in cases {
        let mut expected = None;
        for engine in [&mut control, &mut candidate] {
            let first = engine.generate(SYSTEM, prompt, limit, |_| Ok(ControlFlow::Break(())))?;
            ensure!(first.finish == Finish::Cancelled && first.generated_tokens == 1);
        }
        for pair in 0..=pairs {
            for order in [1, 2] {
                let (name, engine) = if (pair % 2 == 1) == (order == 1) {
                    (before, &mut control)
                } else {
                    (after, &mut candidate)
                };
                let mut text = String::new();
                let mut first = None;
                let start = Instant::now();
                let usage = engine.generate(SYSTEM, prompt, limit, |part| {
                    first.get_or_insert_with(Instant::now);
                    text.push_str(part);
                    Ok(ControlFlow::Continue(()))
                })?;
                let first = first.context("empty reply")?;
                let elapsed = first.elapsed();
                ensure!(
                    usage.prompt_tokens == input
                        && usage.generated_tokens == tokens
                        && usage.finish == finish
                );
                let hash = format!("{:x}", Sha256::digest(text.as_bytes()));
                ensure!(
                    *expected.get_or_insert_with(|| hash.clone()) == hash,
                    "output changed on {case} pair {pair}"
                );
                if pair != 0 {
                    let steps = tokens - 1;
                    write!(
                        csv,
                        "{case},{pair},{order},{name},{input},{steps},{},{:.2},{hash}",
                        elapsed.as_micros(),
                        steps as f64 / elapsed.as_secs_f64()
                    )?;
                    if timing {
                        write!(csv, ",{}", first.duration_since(start).as_micros())?;
                    }
                    csv.push('\n');
                }
            }
        }
        eprintln!("{case} completed {pairs} pairs");
    }
    std::fs::create_dir_all("target")?;
    std::fs::write(path, csv)?;
    Ok(())
}

#[cfg(feature = "metal-blocks")]
#[test]
#[ignore = "requires Metal and local weights"]
fn block_cache_matches_kquants_at_boundaries() -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = Device::new_metal(0)?;
    let load = |variant| -> Result<_> {
        let (file, mut reader) = weights(dir)?;
        Ok(Model::load(file, &mut reader, &device, variant)?)
    };
    let mut control = load(qwen2::Variant::KQuants)?;
    let mut fused = load(qwen2::Variant::Blocks)?;
    // Switch both ways between prefill and direct KV writes, including
    // single-token growth at 257 and 1025 and two-pass attention at 1024.
    for lengths in [
        &[1, 127, 127, 1, 1, 128, 128, 128, 128, 128, 126, 1, 1, 1][..],
        &[1, 1][..],
    ] {
        let mut offset = 0;
        for &n in lengths {
            let tokens = (offset..offset + n)
                .map(|i| ((i * 7919 + 42) % VOCAB as usize) as u32)
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(tokens, (1, n), &device)?;
            let a = control.forward(&ids, offset)?;
            let b = fused.forward(&ids, offset)?;
            offset += n;
            let delta = (&a - &b)?.abs()?.max_all()?.to_scalar::<f32>()?;
            eprintln!("at {offset} tokens, block delta {delta}");
            ensure!(delta < 0.001);
            assert_eq!(
                a.argmax(1)?.to_vec1::<u32>()?,
                b.argmax(1)?.to_vec1::<u32>()?
            );
        }
        control.clear_kv_cache();
        fused.clear_kv_cache();
    }
    Ok(())
}

#[cfg(feature = "metal-vocab")]
#[test]
#[ignore = "requires Metal and local weights"]
fn vocab_samples_only_the_last_prefill_chunk() -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = Device::new_metal(0)?;
    let (file, mut reader) = weights(dir)?;
    let mut control = Model::load(file, &mut reader, &device, qwen2::Variant::Blocks)?;
    let mut candidate = Engine::load(dir, device.clone())?;
    for n in [
        PREFILL - 1,
        PREFILL,
        PREFILL + 1,
        2 * PREFILL,
        2 * PREFILL + 1,
    ] {
        let user = format!("{}\n{TREE}", " context".repeat(n - 44));
        let ids = prompt(&candidate.tokenizer, SYSTEM, &user)?;
        assert_eq!(ids.len(), n);
        let mut expected = None;
        for (i, chunk) in ids.chunks(PREFILL).enumerate() {
            let input = Tensor::new(chunk, &device)?.unsqueeze(0)?;
            let scores = control.forward(&input, i * PREFILL)?;
            expected = Some(scores.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?);
        }
        control.clear_kv_cache();
        let mut text = String::new();
        let usage = candidate.generate(SYSTEM, &user, 1, |part| {
            text.push_str(part);
            Ok(ControlFlow::Continue(()))
        })?;
        assert_eq!(usage.finish, Finish::Limit);
        assert_eq!(usage.generated_tokens, 1);
        assert!(!text.is_empty());
        assert_eq!(
            text,
            candidate
                .tokenizer
                .decode(&[expected.unwrap()], false)
                .map_err(anyhow::Error::msg)?,
            "first text at {n} tokens"
        );
    }
    Ok(())
}

#[cfg(feature = "metal-attention")]
#[test]
#[ignore = "requires Metal and local weights"]
fn attention_matches_vocab_through_context_limit() -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = Device::new_metal(0)?;
    let load = |variant| -> Result<_> {
        let (file, mut reader) = weights(dir)?;
        Ok(Model::load(file, &mut reader, &device, variant)?)
    };
    let mut control = load(qwen2::Variant::Vocab)?;
    let mut candidate = load(qwen2::Variant::Attention)?;
    let source = (0..300)
        .map(|i| format!("fn add_{i}(x: i32) -> i32 {{ x + {i} }}\n"))
        .collect::<String>();
    let ids = prompt(&tokenizer(dir)?, SYSTEM, &source)?;
    assert!(ids.len() >= CONTEXT);
    let mut csv = String::from("keys,chunk,control_id,attention_id,max_error\n");
    // Include offset 257 with an unaligned multi-query chunk, then resume
    // aligned prompt processing. Single vectors cross both cache and SDPA boundaries.
    let mut pos = 0;
    for target in [
        128, 255, 256, 257, 288, 1023, 1024, 1025, 1056, 2047, 2048, 2049, 2080, 4095, 4096,
    ] {
        while pos < target {
            let end = (pos + PREFILL).min(target);
            let x = Tensor::new(&ids[pos..end], &device)?.unsqueeze(0)?;
            let a = control.forward(&x, pos)?;
            let b = candidate.forward(&x, pos)?;
            let delta = (&a - &b)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let id = |x: &Tensor| x.squeeze(0)?.argmax(0)?.to_scalar::<u32>();
            let (old, new) = (id(&a)?, id(&b)?);
            writeln!(csv, "{end},{},{old},{new},{delta}", end - pos)?;
            assert!(delta < 0.001, "at {end} tokens, delta {delta}");
            assert_eq!(old, new, "at {end} tokens");
            pos = end;
        }
    }
    std::fs::create_dir_all("target")?;
    std::fs::write("target/attention-parity.csv", csv)?;
    Ok(())
}
