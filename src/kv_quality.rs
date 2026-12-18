//! Score both variants on the control's greedy history. After a disagreement, the
//! candidate's next choice is still conditional on the reference continuation.
use super::*;
use crate::gemv_pairs::{ADD, TREE};
use crate::qwen2::Variant;
use std::fmt::Write;

// Scan in ascending order to give equal maxima to the lowest token ID.
fn top_two(scores: &[f32]) -> Result<(u32, f64)> {
    ensure!(scores.len() == VOCAB as usize, "wrong vocabulary size");
    let (mut id, mut best, mut next) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &s) in scores.iter().enumerate() {
        ensure!(s.is_finite(), "nonfinite logit at token {i}");
        if s > best {
            (id, best, next) = (i as u32, s, best);
        } else if s > next {
            next = s;
        }
    }
    Ok((id, f64::from(best) - f64::from(next)))
}

// Temperature 1, all vocabulary rows. Center before exponentiation and
// accumulate in f64 so a small probability never requires taking log(0).
fn errors(a: &[f32], b: &[f32], a_id: u32, b_id: u32) -> Result<(f64, f64, f64)> {
    let a_max = f64::from(a[a_id as usize]);
    let b_max = f64::from(b[b_id as usize]);
    let (mut za, mut zb, mut weighted) = (0., 0., 0.);
    let (mut absolute, mut largest) = (0., 0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        let diff = (x - y).abs();
        absolute += diff;
        largest = largest.max(diff);
        let (u, v) = (x - a_max, y - b_max);
        let w = u.exp();
        za += w;
        zb += v.exp();
        weighted += w * (u - v);
    }
    let kl = weighted / za + (zb / za).ln();
    ensure!(kl.is_finite(), "invalid KL divergence");
    // Roundoff can put identical distributions just below zero.
    Ok((kl.max(0.), absolute / a.len() as f64, largest))
}

#[test]
#[ignore = "compares FP32 and FP16 KV caches on Metal with the verified local model"]
fn kv16_quality() -> Result<()> {
    compare(
        (Variant::Attention, "FP32"),
        (Variant::Kv16, "FP16"),
        "kv16",
    )
}

#[cfg(feature = "metal-startup")]
#[test]
#[ignore = "compares the verified startup path with prefill on Metal"]
fn startup_quality() -> Result<()> {
    compare(
        (Variant::Prefill, "prefill"),
        (Variant::Startup, "startup"),
        "startup",
    )
}

pub(super) fn compare(
    (control, control_name): (Variant, &str),
    (trial, trial_name): (Variant, &str),
    label: &str,
) -> Result<()> {
    let dir = Path::new("models/qwen-coder");
    let device = Device::new_metal(0)?;
    let tok = tokenizer(dir)?;
    let load = |variant| -> Result<_> {
        let (file, mut reader) = weights(dir)?;
        Ok(Model::load(file, &mut reader, &device, variant)?)
    };
    let mut reference = load(control)?;
    let (mut candidate, trial_tokenizer) = if trial == Variant::Startup {
        let engine = Engine::load(dir, device.clone())?;
        (engine.model, Some(engine.tokenizer))
    } else {
        (load(trial)?, None)
    };
    let context = |n: usize| format!("{}\n{TREE}", " context".repeat(n - 44));
    let (long, medium, full) = (context(1054), context(2080), context(3968));
    let rust = format!(
        "Review this Rust library.\n```rust\n{}\n```\nHow does Engine::generate handle cancellation and cleanup after a callback error?",
        include_str!("lib.rs")
    );
    // The optional expectations check the established control benchmark fixtures.
    // Candidate differences, including early or missing stops, are measurements.
    let cases = [
        ("short", ADD, 64, Some((42, 30, true))),
        ("code", TREE, 128, Some((43, 128, false))),
        ("context", &long, 96, Some((1054, 96, false))),
        ("2k", &medium, 96, Some((2080, 96, false))),
        ("4k", &full, 96, Some((3968, 96, false))),
        (
            "python",
            "Write a Python function that merges overlapping intervals. Handle unsorted inputs and give an example.",
            48,
            None,
        ),
        (
            "sql",
            "Given events(user_id, ts), write SQL to return the two most recent events per user with a window function.",
            48,
            None,
        ),
        (
            "text",
            "Explain how a library lending system works to a child using a short story about two friends.",
            40,
            None,
        ),
        (
            "multilingual",
            "Explain why clouds look white, en français. 你好",
            64,
            None,
        ),
        (
            "math",
            "Find the smallest positive integer with remainder 2 modulo 7 and remainder 3 modulo 11. Show the steps.",
            48,
            None,
        ),
        ("rust", &rust, 64, None),
    ];
    let mut csv = format!(
        "case,prompt_tokens,step,keys,reference_id,{label}_id,agree,reference_stop,{label}_stop,reference_margin,{label}_margin,reference_gap_to_{label},kl_nats,mean_abs_error,max_abs_error\n",
    );
    let (mut total, mut matches, mut stop_diffs) = (0_usize, 0_usize, 0_usize);
    let (mut sum_kl, mut sum_error, mut max_error) = (0., 0., 0_f64);
    for (name, user, limit, expected) in cases {
        let ids = prompt(&tok, SYSTEM, user)?;
        if let Some(other) = &trial_tokenizer {
            assert_eq!(ids, prompt(other, SYSTEM, user)?, "prompt IDs for {name}");
        }
        let n = ids.len();
        check_budget(n, limit)?;
        ensure!(
            ids.iter().all(|&id| id < VOCAB),
            "invalid prompt ID in {name}"
        );
        if name == "rust" {
            ensure!(n >= 2048, "Rust fixture no longer covers a long context");
        }
        let mut pieces = ids.chunks(PREFILL);
        let last = pieces.next_back().context("empty prompt")?;
        for model in [&mut reference, &mut candidate] {
            model.clear_kv_cache();
            model.reserve_prompt(&device, n)?;
        }
        let mut offset = 0;
        for chunk in pieces {
            let x = Tensor::new(chunk, &device)?.unsqueeze(0)?;
            for model in [&mut reference, &mut candidate] {
                ensure!(model.vocab_step(&x, offset, false)?.is_none());
            }
            offset += chunk.len();
        }
        let mut input = Tensor::new(last, &device)?.unsqueeze(0)?;
        let (mut count, mut correct, mut ended) = (0, 0, false);
        for step in 1..=limit {
            // In tests the vocabulary head also checks its fast greedy ID
            // against the full projection's argmax for each call to forward.
            let logits = |m: &mut Model| m.forward(&input, offset)?.squeeze(0)?.to_vec1::<f32>();
            let a = logits(&mut reference)?;
            let b = logits(&mut candidate)?;
            offset += input.dim(1)?;
            let (r, rm) =
                top_two(&a).with_context(|| format!("{name} step {step} {control_name}"))?;
            let (k, km) =
                top_two(&b).with_context(|| format!("{name} step {step} {trial_name}"))?;
            let gap = f64::from(a[r as usize]) - f64::from(a[k as usize]);
            let (kl, mae, peak) = errors(&a, &b, r, k)?;
            ended = matches!(r, END_TEXT | IM_END);
            let stop = matches!(k, END_TEXT | IM_END);
            let agree = usize::from(r == k);
            writeln!(
                csv,
                "{name},{n},{step},{offset},{r},{k},{agree},{},{},{rm},{km},{gap},{kl},{mae},{peak}",
                u8::from(ended),
                u8::from(stop)
            )?;
            if r != k {
                eprintln!(
                    "{name} step {step} {control_name} {r} margin {rm}, {trial_name} {k} margin {km}, reference gap {gap}"
                );
            }
            count = step;
            correct += agree;
            stop_diffs += usize::from(ended != stop);
            sum_kl += kl;
            sum_error += mae;
            max_error = max_error.max(peak);
            if ended || step == limit {
                break;
            }
            input = Tensor::new(&[r], &device)?.unsqueeze(0)?;
        }
        if let Some(fixture) = expected {
            assert_eq!((n, count, ended), fixture, "{control_name} fixture {name}");
        }
        total += count;
        matches += correct;
        eprintln!("{name} ({n} tokens) top-1 {correct}/{count}, reference stop {ended}");
    }
    std::fs::create_dir_all("target")?;
    std::fs::write(format!("target/{label}-quality.csv"), csv)?;
    eprintln!(
        "Top-1 {matches}/{total}, stop mismatches {stop_diffs}, mean KL {} nats, mean absolute logit error {}, max {max_error}",
        sum_kl / total as f64,
        sum_error / total as f64
    );
    // Prefill and startup must each preserve their FP16 control at every step.
    #[cfg(feature = "metal-prefill")]
    if matches!(trial, Variant::Prefill | Variant::Startup) {
        ensure!(
            max_error == 0. && matches == total && stop_diffs == 0,
            "{label} changed the FP16 control"
        );
    }
    Ok(())
}
