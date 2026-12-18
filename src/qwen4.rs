//! Disk-backed access to the two pinned Qwen4-35B-A3B UD-Q4_K_XL shards.
//! Indexing, integrity verification and row reads are separate operations.
//! This module does not implement Qwen4 inference.
pub use crate::split::TensorInfo;
use crate::{Artifact, split};
use anyhow::{Context, Result, ensure};
use half::f16;
#[cfg(not(feature = "qwen4-fast-verify"))]
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek},
    os::unix::fs::{FileExt, MetadataExt},
    path::Path,
};

pub const EMBEDDING: &str = "per_layer_token_embd.weight";
pub const TOKEN_EMBEDDING: &str = "token_embd.weight";

const PARTS: [Artifact; 2] = [
    Artifact {
        name: "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        size: 24_719_106_144,
        sha256: "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    },
    Artifact {
        name: "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        size: 11_520_258_240,
        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    },
];

// Keep descriptors open across all three stages. Detect ordinary in-place
// writes and truncations, including while streaming the checksum.
type Stamp = (u64, i64, i64, i64, i64);
fn stamp(file: &File) -> Result<Stamp> {
    let m = file.metadata()?;
    Ok((
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ))
}

struct Shard {
    file: File,
    stamp: Stamp,
    artifact: &'static Artifact,
}

// Keep the original 1 MiB serial verifier as the comparison. Two concurrent
// readers each get 256 KiB, leaving headroom for a worker stack and code.
#[cfg(not(feature = "qwen4-fast-verify"))]
const VERIFY_CHUNK: usize = 1024 * 1024;
#[cfg(feature = "qwen4-fast-verify")]
const VERIFY_CHUNK: usize = 256 * 1024;

fn verify_bytes(reader: &mut impl Read, size: usize, expected: &str) -> Result<()> {
    use std::fmt::Write;

    #[cfg(not(feature = "qwen4-fast-verify"))]
    let mut hash = Sha256::new();
    #[cfg(feature = "qwen4-fast-verify")]
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);

    let mut buf = vec![0; VERIFY_CHUNK.min(size)];
    let mut remaining = size;
    while remaining > 0 {
        let n = remaining.min(buf.len());
        reader.read_exact(&mut buf[..n])?;
        hash.update(&buf[..n]);
        remaining -= n;
    }
    ensure!(reader.read(&mut [0])? == 0, "unexpected trailing data");

    #[cfg(not(feature = "qwen4-fast-verify"))]
    let digest = hash.finalize();
    #[cfg(feature = "qwen4-fast-verify")]
    let digest = hash.finish();
    let mut actual = String::with_capacity(64);
    let bytes: &[u8] = digest.as_ref();
    for byte in bytes {
        write!(actual, "{byte:02x}")?;
    }
    ensure!(actual == expected, "SHA-256 mismatch");
    Ok(())
}

impl Shard {
    fn verify(&mut self) -> Result<()> {
        self.file.rewind()?;
        verify_bytes(&mut self.file, self.artifact.size, self.artifact.sha256)
            .with_context(|| format!("verifying {}", self.artifact.name))
    }

    fn unchanged(&self) -> Result<()> {
        ensure!(
            stamp(&self.file)? == self.stamp,
            "{} changed",
            self.artifact.name
        );
        Ok(())
    }
}

/// Structural information only. Reading weights requires successful verification.
pub struct Index {
    shards: Vec<Shard>,
    tensors: BTreeMap<String, TensorInfo>,
    architecture: String,
}

impl Index {
    /// Scan the headers of both local shards. No tensor is loaded or mapped.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_parts(dir.as_ref(), &PARTS)
    }

    fn from_parts(dir: &Path, parts: &'static [Artifact]) -> Result<Self> {
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        let mut architecture = String::new();
        let mut total = 0;
        for (i, part) in parts.iter().enumerate() {
            let file = part.open(dir)?;
            let before = stamp(&file)?;
            ensure!(
                before.0 == part.size as u64,
                "size changed for {}",
                part.name
            );
            let h = split::parse(BufReader::new(&file), before.0, i, parts.len())
                .with_context(|| format!("invalid header in {}", part.name))?;
            if i == 0 {
                architecture = h.architecture.context("missing general.architecture")?;
                total = h.total;
            } else {
                ensure!(h.total == total, "inconsistent split.tensors.count");
                if let Some(other) = h.architecture {
                    ensure!(architecture == other, "inconsistent architectures");
                }
            }
            for (name, info) in h.tensors {
                ensure!(
                    tensors.insert(name, info).is_none(),
                    "duplicate tensor across shards"
                );
            }
            shards.push(Shard {
                file,
                stamp: before,
                artifact: part,
            });
        }
        ensure!(
            tensors.len() == total,
            "expected {total} tensors, found {}",
            tensors.len()
        );
        for (name, shard) in [(TOKEN_EMBEDDING, 0), (EMBEDDING, 1)] {
            let t = tensors
                .get(name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                t.shard == shard && t.dims.len() == 2,
                "unexpected layout of {name}"
            );
        }
        let table = &tensors[EMBEDDING];
        ensure!(
            matches!(table.kind, 2 | 20),
            "unsupported embedding layout {table:?}"
        );
        Ok(Self {
            shards,
            tensors,
            architecture,
        })
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// Stream each pinned SHA-256 once. This touches all file bytes for
    /// integrity, but retains neither the weight data nor a decoded table.
    pub fn verify(mut self) -> Result<Weights> {
        for shard in &self.shards {
            shard.unchanged()?;
        }
        #[cfg(not(feature = "qwen4-fast-verify"))]
        for shard in &mut self.shards {
            shard.verify()?;
        }
        #[cfg(feature = "qwen4-fast-verify")]
        {
            // Hash only independent files concurrently. Each SHA-256 state
            // sees its entire shard in order, through the indexed descriptor.
            let [main, table] = self.shards.as_mut_slice() else {
                anyhow::bail!("expected two Qwen4 shards");
            };
            std::thread::scope(|scope| -> Result<()> {
                let worker = std::thread::Builder::new()
                    .name("qwen4-embedding-sha256".into())
                    .spawn_scoped(scope, || table.verify())?;
                let main_result = main.verify();
                let table_result = worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("embedding verifier panicked"))?;
                main_result?;
                table_result
            })?;
        }
        // In particular, catch writes to the shorter shard while the longer
        // one was still being verified. Neither descriptor can escape early.
        for shard in &self.shards {
            shard.unchanged()?;
        }
        Ok(Weights(self))
    }
}

/// Immutable handle to checked files. Prefer reusing this across requests.
pub struct Weights(Index);

impl Weights {
    pub fn index(&self) -> &Index {
        &self.0
    }

    /// Read one packed row, flattening the axes after the first in disk order.
    /// Positional I/O allows concurrent requests without a shared seek cursor.
    pub fn read_row(&self, name: &str, row: usize, dst: &mut [u8]) -> Result<()> {
        let t = self
            .0
            .tensors
            .get(name)
            .with_context(|| format!("unknown tensor {name}"))?;
        ensure!(
            dst.len() == t.row_bytes,
            "wrong row buffer length for {name}"
        );
        ensure!(
            (row as u64) < t.bytes / t.row_bytes as u64,
            "row {row} out of bounds for {name}"
        );
        // The checked tensor extent and row bound guarantee this fits in u64.
        let offset = t.offset + row as u64 * t.row_bytes as u64;
        let shard = &self.0.shards[t.shard];
        shard.unchanged()?;
        shard.file.read_exact_at(dst, offset)?;
        shard.unchanged()
    }

    /// Look up one physical n-gram row. The caller supplies a table row ID,
    /// not a tokenizer ID. Values exclude any separate model-level scaling.
    pub fn embedding(&self, row: usize) -> Result<Vec<f32>> {
        let info = &self.0.tensors[EMBEDDING];
        let mut packed = vec![0; info.row_bytes];
        self.read_row(EMBEDDING, row, &mut packed)?;
        decode_row(info.kind, &packed)
    }
}

// GGML Q4_0 and IQ4_NL share a half scale and 16 packed low/high pairs.
// The two nibbles address lanes 16 apart, not adjacent elements.
fn decode_row(kind: u32, packed: &[u8]) -> Result<Vec<f32>> {
    const IQ4: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    ensure!(
        matches!(kind, 2 | 20),
        "unsupported embedding GGML type {kind}"
    );
    ensure!(
        !packed.is_empty() && packed.len().is_multiple_of(18),
        "invalid embedding row"
    );
    let mut out = vec![0f32; packed.len() / 18 * 32];
    for (block, dst) in packed
        .as_chunks::<18>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let value = |n: u8| {
            let q = if kind == 20 {
                IQ4[n as usize]
            } else {
                n as i8 - 8
            };
            scale * f32::from(q)
        };
        for (i, &byte) in block[2..].iter().enumerate() {
            dst[i] = value(byte & 15);
            dst[i + 16] = value(byte >> 4);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "qwen4_tests.rs"]
mod tests;
