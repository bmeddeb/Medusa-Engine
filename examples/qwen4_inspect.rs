//! Inspect the pinned Qwen4 shards without building a graph or creating a GPU device.
#[cfg(all(unix, target_pointer_width = "64"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use medusa_engine::qwen4::{EMBEDDING, Index, TOKEN_EMBEDDING};
    use sha2::{Digest, Sha256};
    use std::{collections::BTreeMap, time::Instant};

    let mut args = std::env::args_os().skip(1);
    let dir = args
        .next()
        .context("usage: qwen4_inspect MODEL_DIR [--headers-only]")?;
    let flag = args.next();
    ensure!(
        flag.as_ref().is_none_or(|s| s == "--headers-only") && args.next().is_none(),
        "usage: qwen4_inspect MODEL_DIR [--headers-only]"
    );
    let start = Instant::now();
    let index = Index::open(dir)?;
    let elapsed = start.elapsed();
    let mut counts = BTreeMap::new();
    for info in index.tensors().values() {
        *counts.entry((info.shard, info.kind)).or_insert(0usize) += 1;
    }
    println!(
        "architecture={:?} tensors={} index_ms={:.3} counts_by_shard_and_type={counts:?}",
        index.architecture(),
        index.tensors().len(),
        elapsed.as_secs_f64() * 1000.
    );
    for name in [TOKEN_EMBEDDING, EMBEDDING] {
        println!("{name} {:?}", index.tensors()[name]);
    }
    if flag.is_some() {
        println!("Header check only. Payload digests have not been verified.");
        return Ok(());
    }
    let start = Instant::now();
    let weights = index.verify()?;
    println!(
        "verified_shards=2 sha256_seconds={:.3}",
        start.elapsed().as_secs_f64()
    );
    for name in [TOKEN_EMBEDDING, EMBEDDING] {
        let info = &weights.index().tensors()[name];
        let rows = info.dims[1];
        let mut raw = vec![0; info.row_bytes];
        for row in [0, rows / 2, rows - 1] {
            weights.read_row(name, row, &mut raw)?;
            println!("{name} row={row} packed_sha256={:x}", Sha256::digest(&raw));
            if name == EMBEDDING {
                let values = weights.embedding(row)?;
                ensure!(
                    values.len() == info.dims[0] && values.iter().all(|x| x.is_finite()),
                    "invalid embedding row {row}"
                );
                let mut hash = Sha256::new();
                for x in values {
                    hash.update(x.to_le_bytes());
                }
                println!("row={row} f32_le_sha256={:x}", hash.finalize());
            }
        }
        ensure!(
            weights.read_row(name, rows, &mut raw).is_err(),
            "out-of-range read succeeded"
        );
    }
    Ok(())
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn main() {
    eprintln!("This probe requires 64-bit Unix");
    std::process::exit(1);
}
