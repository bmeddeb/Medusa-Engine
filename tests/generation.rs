//! Opt-in tests use the two local model files and never fetch data.
use anyhow::{Result, bail};
use medusa_engine::{Device, Engine, Finish, SYSTEM};
use std::ops::ControlFlow::{Break, Continue};

const CODE: &str = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.";

#[test]
#[ignore = "needs the pinned GGUF and tokenizer in models/qwen-coder"]
fn generation_recovers_after_cancel_error_and_limit() -> Result<()> {
    #[cfg(feature = "metal")]
    let device = Device::new_metal(0)?;
    #[cfg(not(feature = "metal"))]
    let device = Device::Cpu;
    let mut engine = Engine::load("models/qwen-coder", device)?;

    let cancelled = engine.generate(SYSTEM, CODE, 64, |_| Ok(Break(())))?;
    assert_eq!(cancelled.finish, Finish::Cancelled);
    assert_eq!(cancelled.generated_tokens, 1);

    let err = engine
        .generate(SYSTEM, CODE, 64, |_| bail!("consumer disconnected"))
        .unwrap_err();
    assert_eq!(err.to_string(), "consumer disconnected");

    let long = format!("{}\n{CODE}", " context".repeat(270));
    let capped = engine.generate(SYSTEM, &long, 2, |_| Ok(Continue(())))?;
    assert!(capped.prompt_tokens > 256);
    assert_eq!(capped.generated_tokens, 2);
    assert_eq!(capped.finish, Finish::Limit);

    let mut text = String::new();
    let full = engine.generate(SYSTEM, CODE, 64, |s| {
        text.push_str(s);
        Ok(Continue(()))
    })?;
    assert_eq!(full.prompt_tokens, 42);
    assert_eq!(full.generated_tokens, 30);
    assert_eq!(full.finish, Finish::Stop);
    assert_eq!(text, include_str!("add.txt").trim_end());
    Ok(())
}
