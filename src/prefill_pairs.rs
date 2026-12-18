//! Warm time to first text, with an identical 16-token budget in each run.
//! first_us includes prompt encoding, prefill and the first emitted token.
use super::*;
use crate::kv_pairs::{measure_pairs, source_cases, standard_cases};
use crate::qwen2::Variant;

#[test]
#[ignore = "paired prefill benchmark with two loaded models, requires Metal and local weights"]
fn paired_prefill() -> Result<()> {
    let cases = standard_cases().into_iter().chain(source_cases()?);
    measure_pairs(
        cases,
        "target/prefill-pairs.csv",
        [("kv16", Variant::Kv16), ("prefill", Variant::Prefill)],
        4,
        Some(16),
    )
}
