use anyhow::{Context, Result, ensure};
use medusa_engine::{Engine, SYSTEM};
use std::{
    env,
    io::{self, Write},
    ops::ControlFlow,
    time::Instant,
};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        (2..=3).contains(&args.len()),
        "usage: medusa-engine MODEL_DIR PROMPT [MAX_TOKENS]"
    );
    let limit = args
        .get(2)
        .map(|v| v.parse::<usize>())
        .transpose()
        .context("expected a positive token limit")?
        .unwrap_or(128);
    ensure!(limit > 0, "max tokens must be positive");
    let start = Instant::now();
    #[cfg(feature = "metal")]
    let device = medusa_engine::metal_device();
    #[cfg(not(feature = "metal"))]
    let device = Ok(medusa_engine::Device::Cpu);
    let device_ms = start.elapsed().as_millis();
    let mut engine = Engine::load_checked(&args[0], device)?;
    let load_ms = start.elapsed().as_millis();
    let mut stdout = io::stdout().lock();
    let mut first = None;
    let usage = engine.generate(SYSTEM, &args[1], limit, |text| {
        first.get_or_insert_with(|| start.elapsed());
        stdout.write_all(text.as_bytes())?;
        stdout.flush()?;
        Ok(ControlFlow::Continue(()))
    })?;
    writeln!(stdout)?;
    eprintln!(
        "device={} model={} input={} generated={} finish={:?} first_ms={} total_ms={} device_ms={device_ms} load_ms={load_ms}",
        if cfg!(feature = "metal") {
            "metal"
        } else {
            "cpu"
        },
        if cfg!(feature = "reference") {
            "reference"
        } else if cfg!(feature = "metal-startup") {
            "startup"
        } else if cfg!(feature = "metal-prefill") {
            "prefill"
        } else if cfg!(feature = "metal-kv16") {
            "kv16"
        } else if cfg!(feature = "metal-attention") {
            "attention"
        } else if cfg!(feature = "metal-vocab") {
            "vocab"
        } else if cfg!(feature = "metal-blocks") {
            "blocks"
        } else if cfg!(feature = "metal-kquants") {
            "kquants"
        } else if cfg!(feature = "metal-gemv") {
            "gemv"
        } else {
            "packed"
        },
        usage.prompt_tokens,
        usage.generated_tokens,
        usage.finish,
        first.map_or_else(|| "none".into(), |d| d.as_millis().to_string()),
        start.elapsed().as_millis()
    );
    Ok(())
}
