//! The pinned split GGUF uses storage types outside Candle's GGML enum.
//! Index on-disk rows in GGUF dimension order, without decoding tokenizer
//! metadata or allocating buffers based on tensor byte counts.
use anyhow::{Context, Result, bail, ensure};
use byteorder::{LittleEndian as Le, ReadBytesExt};
use std::{
    collections::HashSet,
    io::{BufRead, Read},
};

const MAX_HEADER: u64 = 128 << 20;
const MAX_ENTRIES: u64 = 100_000;

#[derive(Debug)]
pub struct TensorInfo {
    /// Zero-based split number.
    pub shard: usize,
    /// Absolute byte offset in the shard.
    pub offset: u64,
    pub bytes: u64,
    /// Fastest axis first, as stored in GGUF.
    pub dims: Vec<usize>,
    /// GGML type number.
    pub kind: u32,
    pub row_bytes: usize,
}

pub(super) struct Header {
    pub total: usize,
    pub architecture: Option<String>,
    pub tensors: Vec<(String, TensorInfo)>,
}

fn name(r: &mut impl Read) -> Result<String> {
    let len = r.read_u64::<Le>()?;
    ensure!((1..=256).contains(&len), "invalid GGUF name length {len}");
    let mut bytes = vec![0; len as usize];
    r.read_exact(&mut bytes)?;
    Ok(String::from_utf8(bytes)?)
}

fn skip(r: &mut impl BufRead, mut n: u64) -> Result<()> {
    while n > 0 {
        let step = n.min(r.fill_buf()?.len() as u64);
        ensure!(step != 0, "truncated GGUF metadata");
        r.consume(step as usize);
        n -= step;
    }
    Ok(())
}

// Skip flat arrays in place. In particular, never collect the BPE vocabulary.
fn skip_values(r: &mut impl BufRead, ty: u32, n: u64) -> Result<()> {
    let width = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..n {
                let len = r.read_u64::<Le>()?;
                skip(r, len)?;
            }
            return Ok(());
        }
        _ => bail!("unsupported GGUF metadata type {ty}"),
    };
    skip(r, n.checked_mul(width).context("array size overflow")?)
}

// (elements, bytes) per block. Never infer a tensor's size from its
// neighbour: alignment padding is not part of a quantized row.
fn row_size(kind: u32, width: usize) -> Result<usize> {
    let (block, size) = match kind {
        0 | 26 => (1, 4),      // F32, I32
        1 | 25 | 30 => (1, 2), // F16, I16, BF16
        2 | 20 => (32, 18),    // Q4_0, IQ4_NL
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34), // Q8_0
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144), // Q4_K
        13 => (256, 176),
        14 => (256, 210), // Q6_K
        18 => (256, 98),  // IQ3_XXS
        21 => (256, 110), // IQ3_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),
        27 | 28 => (1, 8),
        _ => bail!("unsupported GGML type {kind}"),
    };
    ensure!(width.is_multiple_of(block), "incomplete quantization block");
    (width / block)
        .checked_mul(size)
        .context("row size overflow")
}

pub(super) fn parse(
    reader: impl BufRead,
    file_len: u64,
    shard: usize,
    count: usize,
) -> Result<Header> {
    let limit = MAX_HEADER.min(file_len);
    let mut r = reader.take(limit);
    ensure!(
        r.read_u32::<Le>()? == u32::from_le_bytes(*b"GGUF"),
        "bad GGUF magic"
    );
    ensure!(r.read_u32::<Le>()? == 3, "expected little-endian GGUF v3");
    let n = r.read_u64::<Le>()?;
    let kv = r.read_u64::<Le>()?;
    ensure!(
        (1..=MAX_ENTRIES).contains(&n) && kv <= MAX_ENTRIES,
        "invalid header counts"
    );
    let mut keys = HashSet::new();
    let (mut no, mut parts, mut total, mut architecture) = (None, None, None, None);
    let mut alignment = 32u64;
    for _ in 0..kv {
        let key = name(&mut r)?;
        let ty = r.read_u32::<Le>()?;
        match (key.as_str(), ty) {
            ("split.no", 2) => no = Some(r.read_u16::<Le>()? as usize),
            ("split.count", 2) => parts = Some(r.read_u16::<Le>()? as usize),
            ("split.tensors.count", 5) => total = Some(u64::try_from(r.read_i32::<Le>()?)?),
            ("split.tensors.count", 4) => total = Some(u64::from(r.read_u32::<Le>()?)),
            ("general.architecture", 8) => architecture = Some(name(&mut r)?),
            ("general.alignment", 4) => alignment = u64::from(r.read_u32::<Le>()?),
            ("general.architecture" | "general.alignment", _) => bail!("invalid {key} type"),
            (_, 9) => {
                let item = r.read_u32::<Le>()?;
                let len = r.read_u64::<Le>()?;
                skip_values(&mut r, item, len)?;
            }
            _ => skip_values(&mut r, ty, 1)?,
        }
        ensure!(keys.insert(key), "duplicate metadata key");
    }
    ensure!(
        parts == Some(count) && no == Some(shard) && shard < count,
        "wrong split number or count"
    );
    let total = total.context("missing split.tensors.count")?;
    ensure!(
        (n..=MAX_ENTRIES).contains(&total),
        "invalid total tensor count"
    );
    ensure!(
        alignment.is_power_of_two() && (8..=65536).contains(&alignment),
        "invalid alignment"
    );
    let mut tensors = Vec::new();
    let mut names = HashSet::new();
    for _ in 0..n {
        let key = name(&mut r)?;
        ensure!(names.insert(key.clone()), "duplicate tensor {key}");
        let rank = r.read_u32::<Le>()?;
        ensure!((1..=4).contains(&rank), "bad rank for {key}");
        let mut dims = Vec::new();
        for _ in 0..rank {
            let dim = usize::try_from(r.read_u64::<Le>()?)?;
            ensure!(dim > 0, "empty dimension in {key}");
            dims.push(dim);
        }
        let kind = r.read_u32::<Le>()?;
        let offset = r.read_u64::<Le>()?;
        ensure!(offset.is_multiple_of(alignment), "unaligned {key}");
        let row_bytes = row_size(kind, dims[0]).with_context(|| format!("layout of {key}"))?;
        let bytes = dims[1..]
            .iter()
            .try_fold(row_bytes as u64, |size, &dim| size.checked_mul(dim as u64))
            .context("tensor size overflow")?;
        tensors.push((
            key,
            TensorInfo {
                shard,
                offset,
                bytes,
                dims,
                kind,
                row_bytes,
            },
        ));
    }
    let base = (limit - r.limit()).next_multiple_of(alignment);
    tensors.sort_unstable_by_key(|(_, t)| t.offset);
    let mut end = base;
    for (key, t) in &mut tensors {
        t.offset = base
            .checked_add(t.offset)
            .context("tensor offset overflow")?;
        ensure!(t.offset >= end, "overlapping tensor {key}");
        end = t
            .offset
            .checked_add(t.bytes)
            .context("tensor end overflow")?;
        ensure!(end <= file_len, "truncated tensor {key}");
    }
    Ok(Header {
        total: total as usize,
        architecture,
        tensors,
    })
}

#[cfg(test)]
#[path = "split_tests.rs"]
mod tests;
