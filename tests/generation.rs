//! Opt-in tests use the two local model files and never fetch data.
use anyhow::{Result, bail};
use medusa_engine::{Device, Engine, Finish, MetalInitError, SYSTEM};
use std::ops::ControlFlow::{Break, Continue};

const CODE: &str = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.";

#[test]
#[ignore = "needs the pinned GGUF and tokenizer in models/qwen-coder"]
fn verified_load_preserves_setup_errors_without_retrying() {
    let probe = Err(anyhow::anyhow!("injected setup failure").context(MetalInitError::Pipeline));
    let err = Engine::load_checked("models/qwen-coder", probe)
        .err()
        .unwrap();
    assert_eq!(err.downcast_ref(), Some(&MetalInitError::Pipeline));

    let allocation = std::io::Error::from(std::io::ErrorKind::OutOfMemory);
    let err = Engine::load_checked("models/qwen-coder", Err(allocation.into()))
        .err()
        .unwrap();
    assert!(!err.is::<MetalInitError>());
    assert_eq!(
        err.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::OutOfMemory
    );
}

#[test]
#[ignore = "needs the pinned GGUF and tokenizer in models/qwen-coder"]
fn generation_recovers_after_cancel_error_and_limit() -> Result<()> {
    #[cfg(feature = "metal")]
    let mut engine = Engine::load_metal("models/qwen-coder")?;
    #[cfg(not(feature = "metal"))]
    let mut engine = Engine::load("models/qwen-coder", Device::Cpu)?;

    let invalid = engine
        .generate_chat(SYSTEM, &[], 64, || Ok(false), |_| Ok(Continue(())))
        .unwrap_err();
    assert!(!invalid.is::<MetalInitError>());

    let cancelled = engine.generate(SYSTEM, CODE, 64, |_| Ok(Break(())))?;
    assert_eq!(cancelled.finish, Finish::Cancelled);
    assert_eq!(cancelled.generated_tokens, 1);

    let err = engine
        .generate(SYSTEM, CODE, 64, |_| bail!("consumer disconnected"))
        .unwrap_err();
    assert_eq!(err.to_string(), "consumer disconnected");
    assert!(!err.is::<MetalInitError>());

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

#[test]
#[ignore = "needs the pinned GGUF and tokenizer in models/qwen-coder"]
fn cpu_chat_polls_prefill_and_decode_and_recovers() -> Result<()> {
    use medusa_engine::{
        CONTEXT,
        Message::{Assistant, User},
    };
    let mut engine = Engine::load("models/qwen-coder", Device::Cpu)?;
    let long = " context".repeat(270);
    let history = [User(&long), Assistant("OK"), User(CODE)];
    for stop_at in [1, 2] {
        let mut polls = 0;
        let usage = engine.generate_chat(
            SYSTEM,
            &history,
            8,
            || {
                polls += 1;
                Ok(polls == stop_at)
            },
            |_| panic!("unexpected text during prefill"),
        )?;
        assert_eq!(polls, stop_at);
        assert!(usage.prompt_tokens > 256);
        assert_eq!(usage.generated_tokens, 0);
        assert_eq!(usage.finish, Finish::Cancelled);
    }

    let history = [
        User("What language should I use?"),
        Assistant("Rust."),
        User(CODE),
    ];
    let mut polls = 0;
    let mut partial = String::new();
    let cancelled = engine.generate_chat(
        SYSTEM,
        &history,
        8,
        || {
            polls += 1;
            Ok(polls == 2)
        },
        |s| {
            partial.push_str(s);
            Ok(Continue(()))
        },
    )?;
    assert_eq!(cancelled.finish, Finish::Cancelled);
    assert_eq!(cancelled.generated_tokens, 1);
    assert!(cancelled.prompt_tokens > 42);
    let too_many = CONTEXT - cancelled.prompt_tokens + 1;
    let err = engine
        .generate_chat(
            SYSTEM,
            &history,
            too_many,
            || Ok(false),
            |_| Ok(Continue(())),
        )
        .unwrap_err();
    assert!(err.to_string().contains("exceeds"));

    let mut polls = 0;
    let err = engine
        .generate_chat(
            SYSTEM,
            &history,
            8,
            || {
                polls += 1;
                if polls == 2 {
                    bail!("poll failed")
                }
                Ok(false)
            },
            |_| Ok(Continue(())),
        )
        .unwrap_err();
    assert_eq!(err.to_string(), "poll failed");

    let mut text = String::new();
    let mut polls = 0;
    let full = engine.generate_chat(
        SYSTEM,
        &history,
        8,
        || {
            polls += 1;
            Ok(false)
        },
        |s| {
            text.push_str(s);
            Ok(Continue(()))
        },
    )?;
    assert_eq!(full.prompt_tokens, cancelled.prompt_tokens);
    assert_eq!(full.generated_tokens, polls);
    assert!(!text.is_empty() && text.starts_with(&partial));
    assert_ne!(full.finish, Finish::Cancelled);
    Ok(())
}
