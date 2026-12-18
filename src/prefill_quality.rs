//! Keep the KV quality fixtures and metrics, forcing both models along
//! Kv16's greedy history so differences in prefill are measured in isolation.
use super::*;
use crate::qwen2::Variant;

#[test]
#[ignore = "compares Kv16 and optimized prefill on Metal with the verified local model"]
fn prefill_quality() -> Result<()> {
    kv_quality::compare(
        (Variant::Kv16, "kv16"),
        (Variant::Prefill, "prefill"),
        "prefill",
    )
}
