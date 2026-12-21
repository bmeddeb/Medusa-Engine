//! Qualification instrumentation is compiled only into unit-test binaries.
use super::*;
use std::{
    cell::RefCell,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const CODE: &str = "Write a Rust function named add that takes two i32 arguments and returns their sum. Return only the code.";

struct Step {
    offset: usize,
    tokens: usize,
    start: Instant,
    end: Option<Instant>,
    sampled: Option<u32>,
}

#[derive(Default)]
struct Trace {
    steps: Vec<Step>,
    trigger: Option<(usize, mpsc::Sender<()>)>,
}

thread_local! { static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) }; }

pub(super) fn forward_started(offset: usize, tokens: usize) {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace {
            trace.steps.push(Step {
                offset,
                tokens,
                start: Instant::now(),
                end: None,
                sampled: None,
            });
            if trace.trigger.as_ref().is_some_and(|(at, _)| *at == offset) {
                trace.trigger.take().unwrap().1.send(()).unwrap();
            }
        }
    });
}

pub(super) fn forward_finished(sampled: Option<u32>) {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace {
            let step = trace.steps.last_mut().unwrap();
            step.end = Some(Instant::now());
            step.sampled = sampled;
        }
    });
}

struct Capture;
impl Capture {
    fn new(trigger: Option<(usize, mpsc::Sender<()>)>) -> Self {
        TRACE.with_borrow_mut(|trace| {
            assert!(trace.is_none());
            *trace = Some(Trace {
                trigger,
                ..Trace::default()
            });
        });
        Self
    }
    fn take(&self) -> Trace {
        TRACE.with_borrow_mut(|trace| trace.take().unwrap())
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        TRACE.with_borrow_mut(|trace| *trace = None);
    }
}

fn load() -> Result<Engine> {
    #[cfg(feature = "metal")]
    return Engine::load_metal("models/qwen-coder");
    #[cfg(not(feature = "metal"))]
    Engine::load("models/qwen-coder", Device::Cpu)
}

fn clean(engine: &mut Engine) -> Result<(String, Usage)> {
    let mut text = String::new();
    let usage = engine.generate(SYSTEM, CODE, 64, |s| {
        text.push_str(s);
        Ok(ControlFlow::Continue(()))
    })?;
    assert_eq!(text, include_str!("../tests/add.txt").trim_end());
    assert_eq!(
        (usage.prompt_tokens, usage.generated_tokens, usage.finish),
        (42, 30, Finish::Stop)
    );
    Ok((text, usage))
}

fn recovery(engine: &mut Engine, reference: &(String, Usage)) -> Result<()> {
    let (text, usage) = clean(engine)?;
    assert_eq!(&text, &reference.0);
    assert_eq!(
        (usage.prompt_tokens, usage.generated_tokens, usage.finish),
        (
            reference.1.prompt_tokens,
            reference.1.generated_tokens,
            reference.1.finish
        )
    );
    Ok(())
}

#[test]
#[ignore = "requires the pinned 0.5B pair; measures real asynchronous cancellation and reuse"]
fn asynchronous_cancellation_and_recovery() -> Result<()> {
    let mut engine = load()?;
    let reference = clean(&mut engine)?;
    let long = format!("{}\n{CODE}", " context".repeat(768));
    for trial in 1..=3 {
        for (stage, prompt, at, limit) in [
            ("before_prefill", long.as_str(), None, 64),
            ("mid_prefill", long.as_str(), Some(128), 64),
            ("first_sample", CODE, Some(0), 1),
            ("decode", CODE, Some(42), 64),
        ] {
            let prompt_tokens =
                chat_prompt(&engine.tokenizer, SYSTEM, &[Message::User(prompt)])?.len();
            let flag = Arc::new(AtomicBool::new(at.is_none()));
            let sent = Arc::new(Mutex::new(if at.is_none() {
                Some(Instant::now())
            } else {
                None
            }));
            let (tx, rx) = mpsc::channel();
            let capture = Capture::new(at.map(|offset| (offset, tx)));
            let mut observed = None;
            let mut chunks = Vec::new();
            let (usage, returned, settled) = std::thread::scope(|scope| -> Result<_> {
                let worker = at.map(|_| {
                    let flag = Arc::clone(&flag);
                    let sent = Arc::clone(&sent);
                    scope.spawn(move || {
                        rx.recv_timeout(Duration::from_secs(10))
                            .expect("forward trigger missing");
                        std::thread::sleep(Duration::from_micros(100));
                        *sent.lock().unwrap() = Some(Instant::now());
                        flag.store(true, Ordering::Release);
                    })
                });
                let usage = engine.generate_chat(
                    SYSTEM,
                    &[Message::User(prompt)],
                    limit,
                    || {
                        let stop = flag.load(Ordering::Acquire);
                        if stop {
                            observed.get_or_insert_with(Instant::now);
                        }
                        Ok(stop)
                    },
                    |text| {
                        chunks.push((Instant::now(), text.to_owned()));
                        Ok(ControlFlow::Continue(()))
                    },
                )?;
                let returned = Instant::now();
                // Separately measure queued GPU completion; do not insert a
                // fence into the production generation loop or each block.
                engine.device.synchronize()?;
                let settled = Instant::now();
                if let Some(worker) = worker {
                    worker.join().unwrap();
                }
                Ok((usage, returned, settled))
            })?;
            let trace = capture.take();
            let signal = sent.lock().unwrap().unwrap();
            if let Some(offset) = at {
                let interrupted = trace
                    .steps
                    .iter()
                    .find(|step| step.offset == offset)
                    .unwrap();
                assert!(
                    interrupted.start < signal && signal < interrupted.end.unwrap(),
                    "{stage}: signal missed the in-flight forward pass"
                );
            }
            let late_chunks = chunks.iter().filter(|(time, _)| *time >= signal).count();
            let sampled = trace
                .steps
                .iter()
                .filter(|step| step.sampled.is_some())
                .count();
            let started_after = trace
                .steps
                .iter()
                .filter(|step| step.start >= signal)
                .count();
            let interrupted_tokens: usize = trace
                .steps
                .iter()
                .filter(|step| step.start < signal && step.end.unwrap() > signal)
                .map(|step| step.tokens)
                .sum();
            let submitted_tokens: usize = trace
                .steps
                .iter()
                .filter(|s| s.start < signal)
                .map(|s| s.tokens)
                .sum();
            let sampled_after = trace
                .steps
                .iter()
                .filter(|s| s.sampled.is_some() && s.end.unwrap() > signal)
                .count();
            eprintln!(
                "{{\"stage\":\"{stage}\",\"trial\":{trial},\"device\":\"{}\",\"delayMs\":{:.3},\"settledMs\":{:.3},\"promptTokens\":{},\"generatedTokens\":{},\"interruptedForwardInputTokens\":{interrupted_tokens},\"submittedInputTokensAtSignal\":{submitted_tokens},\"sampledAfterSignal\":{sampled_after},\"forwardsStartedAfterSignal\":{started_after},\"chunksAfterSignal\":{late_chunks}}}",
                if engine.device.is_metal() {
                    "metal-startup"
                } else {
                    "cpu"
                },
                returned.duration_since(signal).as_secs_f64() * 1000.0,
                settled.duration_since(signal).as_secs_f64() * 1000.0,
                usage.prompt_tokens,
                usage.generated_tokens
            );
            assert_eq!(usage.finish, Finish::Cancelled, "{stage}");
            assert_eq!(usage.prompt_tokens, prompt_tokens);
            assert_eq!(
                usage.generated_tokens, sampled,
                "count sampled but suppressed tokens"
            );
            assert_eq!(started_after, 0, "no new forward after signal");
            assert_eq!(late_chunks, 0, "{stage}: cancellation emitted a late chunk");
            assert!(chunks.iter().all(|(at, _)| *at < observed.unwrap()));
            recovery(&mut engine, &reference)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned 0.5B pair; verifies silent tokens and recovery after each exit"]
fn silent_token_and_error_recovery() -> Result<()> {
    let mut engine = load()?;
    let reference = clean(&mut engine)?;
    let long = format!("{}\n{CODE}", " context".repeat(768));
    let mut polls = 0;
    let cancelled = engine.generate_chat(
        SYSTEM,
        &[Message::User(&long)],
        64,
        || {
            polls += 1;
            Ok(polls == 2)
        },
        |_| panic!("mid-prefill cancellation emitted text"),
    )?;
    assert_eq!(
        (cancelled.generated_tokens, cancelled.finish),
        (0, Finish::Cancelled)
    );
    // No explicit GPU fence before reuse: exercise production queue ordering.
    recovery(&mut engine, &reference)?;
    let capture = Capture::new(None);
    let emoji = "Print `🫠` exactly.";
    let usage = engine.generate_chat(
        SYSTEM,
        &[Message::User(emoji)],
        16,
        || {
            Ok(TRACE.with_borrow(|trace| {
                trace
                    .as_ref()
                    .unwrap()
                    .steps
                    .iter()
                    .any(|s| s.sampled.is_some())
            }))
        },
        |_| panic!("cancelled silent token emitted text"),
    )?;
    let trace = capture.take();
    assert_eq!(trace.steps.len(), 1);
    let token = trace.steps[0].sampled.unwrap();
    assert_eq!(token, 9284, "pinned incomplete UTF-8 fixture");
    let mut decoder = engine.tokenizer.decode_stream(false);
    let visible = decoder.step(token).map_err(anyhow::Error::msg)?;
    eprintln!("silent-token fixture: id={token}, visible={visible:?}");
    assert!(
        visible.is_none(),
        "fixture must sample an incomplete UTF-8 token"
    );
    assert_eq!(
        (usage.generated_tokens, usage.finish),
        (1, Finish::Cancelled)
    );
    recovery(&mut engine, &reference)?;

    let capture = Capture::new(None);
    let error = engine
        .generate_chat(
            SYSTEM,
            &[Message::User(CODE)],
            64,
            || {
                if TRACE.with_borrow(|trace| !trace.as_ref().unwrap().steps.is_empty()) {
                    return Err(
                        io::Error::new(io::ErrorKind::Interrupted, "poll error fixture").into(),
                    );
                }
                Ok(false)
            },
            |_| panic!("poll error emitted text"),
        )
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::Interrupted
    );
    let trace = capture.take();
    assert_eq!(trace.steps.len(), 1);
    recovery(&mut engine, &reference)?;

    let mut callbacks = 0;
    let error = engine
        .generate(SYSTEM, CODE, 64, |_| {
            callbacks += 1;
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "consumer error fixture").into())
        })
        .unwrap_err();
    assert_eq!(callbacks, 1);
    assert_eq!(
        error.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::BrokenPipe
    );
    recovery(&mut engine, &reference)?;

    let mut callbacks = 0;
    let cancelled = engine.generate(SYSTEM, CODE, 64, |_| {
        callbacks += 1;
        Ok(ControlFlow::Break(()))
    })?;
    assert_eq!(callbacks, 1);
    assert_eq!(
        (cancelled.generated_tokens, cancelled.finish),
        (1, Finish::Cancelled)
    );
    recovery(&mut engine, &reference)?;

    let mut partial = String::new();
    let limited = engine.generate(SYSTEM, CODE, 4, |text| {
        partial.push_str(text);
        Ok(ControlFlow::Continue(()))
    })?;
    assert_eq!(
        (
            limited.prompt_tokens,
            limited.generated_tokens,
            limited.finish
        ),
        (42, 4, Finish::Limit)
    );
    assert!(!partial.is_empty() && reference.0.starts_with(&partial));
    recovery(&mut engine, &reference)?;
    eprintln!(
        "immediate mid-prefill reuse, silent cancellation, poll error, emit error, callback break, and output limit: exact same-engine recovery after each exit"
    );
    Ok(())
}
