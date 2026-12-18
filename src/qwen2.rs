//! Adapted from Candle's quantized_qwen2 (0.11.1) under Apache-2.0.
//! <https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/quantized_qwen2.rs>
//! Changes: specialize to the verified batch-one checkpoint, gather packed rows,
//! pair compatible quantized projections, group queries without repeating K/V,
//! use Metal SDPA and optional custom Metal GEMV and fused decode kernels.
use candle_core::{
    DType, Device, IndexOp, Module, Result, Tensor,
    quantized::{QMatMul, QTensor, ggml_file::qtensor_from_ggml, gguf_file::Content},
};
use candle_nn::{RmsNorm, kv_cache::KvCache, ops, rotary_emb::rope};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
};

// These dimensions apply only to the SHA-256-pinned Qwen2.5-Coder-0.5B below.
const HEADS: usize = 14;
const KV_HEADS: usize = 2;
const DIM: usize = 64;
const WIDTH: usize = HEADS * DIM;
#[cfg(feature = "metal-kquants")]
const FFN: usize = 4864;
const LAYERS: usize = 24;

#[cfg(feature = "metal-blocks")]
#[path = "blocks.rs"]
mod blocks;
#[cfg(feature = "metal-startup")]
#[path = "startup.rs"]
pub(super) mod startup;
#[cfg(feature = "metal-vocab")]
#[path = "vocab.rs"]
mod vocab;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Variant {
    Packed,
    Gemv,
    KQuants,
    Blocks,
    Vocab,
    Attention,
    Kv16,
    Prefill,
    Startup,
}

impl Variant {
    // FP16 storage and prefill build on the same attention and decoder kernels.
    fn decoder(self) -> Self {
        match self {
            Self::Kv16 | Self::Prefill | Self::Startup => Self::Attention,
            other => other,
        }
    }
}

pub(crate) struct Model {
    #[cfg(feature = "metal-blocks")]
    decoder: Option<blocks::Decoder>,
    embeddings: QTensor,
    blocks: Vec<Block>,
    norm: RmsNorm,
    output: Matrix,
    cos: Tensor,
    sin: Tensor,
}

struct Projection {
    weight: Matrix,
    bias: Tensor,
}

impl Projection {
    fn project(&self, x: &Tensor, heads: usize) -> Result<Tensor> {
        let n = x.dim(1)?;
        self.weight
            .forward(x)?
            .broadcast_add(&self.bias)?
            .reshape((1, n, heads, DIM))?
            .transpose(1, 2)?
            .contiguous()
    }
}

struct Block {
    #[cfg(feature = "metal-prefill")]
    prompt: Option<blocks::Prompt>,
    qk: Projection,
    v: Projection,
    attention: Matrix,
    attention_norm: RmsNorm,
    gate_up: Matrix,
    down: Matrix,
    ffn_norm: RmsNorm,
    cache: LayerCache,
}

enum LayerCache {
    Candle(KvCache),
    #[cfg(feature = "metal-blocks")]
    Direct(blocks::Cache),
}

impl LayerCache {
    fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Candle(c) => c.append(k, v),
            #[cfg(feature = "metal-blocks")]
            Self::Direct(c) => c.append(k, v),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Candle(c) => c.current_seq_len(),
            #[cfg(feature = "metal-blocks")]
            Self::Direct(c) => c.len(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Candle(c) => c.reset(),
            #[cfg(feature = "metal-blocks")]
            Self::Direct(c) => c.reset(),
        }
    }
}

impl Block {
    fn prepare(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let h = self.attention_norm.forward(x)?;
        #[cfg(feature = "metal-prefill")]
        if let Some(p) = &self.prompt
            && let LayerCache::Direct(cache) = &mut self.cache
        {
            let qk = self.qk.weight.forward(&h)?;
            let v = self.v.weight.forward(&h)?;
            return blocks::prompt_qkv::prepare(
                cache,
                &p.qkv,
                &qk,
                &v,
                &self.qk.bias,
                &self.v.bias,
                cos,
                sin,
            );
        }
        let qk = rope(&self.qk.project(&h, HEADS + KV_HEADS)?, cos, sin)?;
        let q = qk.narrow(1, 0, HEADS)?;
        let k = qk.narrow(1, HEADS, KV_HEADS)?;
        let v = self.v.project(&h, KV_HEADS)?;
        let (k, v) = self.cache.append(&k, &v)?;
        Ok((q, k, v))
    }

    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let n = x.dim(1)?;
        let (q, k, v) = self.prepare(x, cos, sin)?;
        let context = if n == 1 && x.device().is_metal() {
            metal_decode(&q, &k, &v)?
        } else if mask.is_none() && x.device().is_metal() {
            // The causal kernel consumes the strided cache slices directly.
            ops::sdpa(&q, &k, &v, None, true, 0.125, 1.)?
        } else {
            grouped_attention(&q, &k, &v, mask)?
        }
        .transpose(1, 2)?
        .reshape((1, n, WIDTH))?;
        let residual = (x + self.attention.forward(&context)?)?;
        let h = self.ffn_norm.forward(&residual)?;
        let default_product = || ops::swiglu(&self.gate_up.forward(&h)?);
        #[cfg(feature = "metal-prefill")]
        let product = if let Some(p) = &self.prompt {
            p.swiglu(&self.gate_up, &h)?
        } else {
            default_product()?
        };
        #[cfg(not(feature = "metal-prefill"))]
        let product = default_product()?;
        // Complete the residual connection in the same dispatch for decoding.
        #[cfg(feature = "metal-kquants")]
        if n == 1
            && let Matrix::Metal(down) = &self.down
            && product.layout().start_offset().is_multiple_of(4)
        {
            return product.apply_op2_no_bwd(&residual, down.as_ref());
        }
        residual + self.down.forward(&product)?
    }
}

// A single query sees the entire prefix. Metal SDPA uses the cache's
// padded head strides directly and maps each group of seven queries to
// its own KV head. No per-step cache copies or explicit score tensor.
fn metal_decode(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    ops::sdpa(q, k, v, None, false, (DIM as f32).sqrt().recip(), 1.0)
}

fn grouped_attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let n = q.dim(2)?;
    let total = k.dim(2)?;
    // Each KV head serves seven adjacent query heads. Fold those queries
    // into the row dimension so the keys and values need no replication.
    let rows = HEADS / KV_HEADS * n;
    let grouped = (1, KV_HEADS, rows, DIM);
    let q = q.reshape(grouped)?;
    let scores = (q.matmul(&k.contiguous()?.t()?)? / (DIM as f64).sqrt())?;
    let scores = match mask {
        None => scores,
        Some(m) => scores
            .reshape((1, HEADS, n, total))?
            .broadcast_add(m)?
            .reshape((1, KV_HEADS, rows, total))?,
    };
    let weights = ops::softmax_last_dim(&scores)?;
    weights
        .matmul(&v.contiguous()?)?
        .reshape((1, HEADS, n, DIM))
}

fn causal_mask(n: usize, offset: usize, device: &Device) -> Result<Option<Tensor>> {
    if n == 1 {
        return Ok(None);
    }
    let total = offset + n;
    let mut values = vec![0f32; n * total];
    for (i, row) in values.chunks_exact_mut(total).enumerate() {
        row[offset + i + 1..].fill(f32::NEG_INFINITY);
    }
    Tensor::from_vec(values, (n, total), device).map(Some)
}

#[cfg(feature = "metal-gemv")]
#[path = "gemv.rs"]
mod gemv;

enum Matrix {
    #[cfg(feature = "metal-vocab")]
    Vocabulary(Box<vocab::Head>),
    Candle(QMatMul),
    #[cfg(feature = "metal-gemv")]
    Metal(Box<gemv::MatVec>),
}

impl Module for Matrix {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            #[cfg(feature = "metal-vocab")]
            Self::Vocabulary(head) => head.forward(x),
            Self::Candle(m) => m.forward(x),
            #[cfg(feature = "metal-gemv")]
            Self::Metal(m) => m.forward(x),
        }
    }
}

// Both paths read the same rows, including block scales. Stack Q/K and
// gate/up directly in the load buffer without keeping individual copies.
struct Loader<'a> {
    file: &'a Content,
    device: &'a Device,
    #[cfg(feature = "metal-gemv")]
    kernels: Option<gemv::Kernels>,
}

impl Loader<'_> {
    fn heads(
        &self,
        reader: &mut (impl Read + Seek),
        variant: Variant,
    ) -> Result<(QTensor, Matrix)> {
        let embeddings = self.file.tensor(reader, "token_embd.weight", self.device)?;
        let output = match (variant.decoder(), self.device) {
            #[cfg(feature = "metal-vocab")]
            (Variant::Vocab | Variant::Attention, Device::Metal(md)) => {
                Matrix::Vocabulary(Box::new(vocab::Head::load(
                    self.file,
                    reader,
                    md,
                    &self.kernels.as_ref().unwrap().vocab,
                    variant == Variant::Startup,
                )?))
            }
            _ => self.matrix(reader, ["output.weight"])?,
        };
        Ok((embeddings, output))
    }

    fn layers(
        &self,
        reader: &mut (impl Read + Seek),
        variant: Variant,
        eps: f64,
    ) -> Result<(RmsNorm, Vec<Block>)> {
        let file = self.file;
        let device = self.device;
        // These small tensors are already F32. Converting a Metal QTensor
        // to dense storage would synchronize once for each of them.
        let small = if variant == Variant::Startup {
            &Device::Cpu
        } else {
            device
        };
        #[cfg(feature = "metal-prefill")]
        let prefill = matches!(variant, Variant::Prefill | Variant::Startup);
        #[cfg(feature = "metal-kv16")]
        let half = matches!(variant, Variant::Kv16 | Variant::Prefill | Variant::Startup);
        let variant = variant.decoder();
        let norm = RmsNorm::new(
            file.tensor(reader, "output_norm.weight", small)?
                .dequantize(device)?,
            eps,
        );
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let weight = |name: &str| format!("blk.{i}.{name}.weight");
            let gate_up = self.matrix(reader, [&weight("ffn_gate"), &weight("ffn_up")])?;
            let qk = self.matrix(reader, [&weight("attn_q"), &weight("attn_k")])?;
            let value = self.matrix(reader, [&weight("attn_v")])?;
            let attention = self.matrix(reader, [&weight("attn_output")])?;
            let down = if matches!(
                variant,
                Variant::KQuants | Variant::Blocks | Variant::Vocab | Variant::Attention
            ) && device.is_metal()
            {
                self.matrix(reader, [&weight("ffn_down")])?
            } else {
                Matrix::Candle(QMatMul::from_qtensor(file.tensor(
                    reader,
                    &weight("ffn_down"),
                    device,
                )?)?)
            };
            let mut get = |name: &str| file.tensor(reader, &format!("blk.{i}.{name}"), small);
            let q_bias = get("attn_q.bias")?.dequantize(small)?;
            let k_bias = get("attn_k.bias")?.dequantize(small)?;
            blocks.push(Block {
                #[cfg(feature = "metal-prefill")]
                prompt: self
                    .kernels
                    .as_ref()
                    .filter(|_| prefill)
                    .map(|k| k.pipelines.prompt.clone()),
                qk: Projection {
                    weight: qk,
                    bias: Tensor::cat(&[q_bias, k_bias], 0)?.to_device(device)?,
                },
                v: Projection {
                    weight: value,
                    bias: get("attn_v.bias")?.dequantize(device)?,
                },
                attention,
                attention_norm: RmsNorm::new(get("attn_norm.weight")?.dequantize(device)?, eps),
                gate_up,
                down,
                ffn_norm: RmsNorm::new(get("ffn_norm.weight")?.dequantize(device)?, eps),
                // Grow in blocks. The hard context limit is checked before append.
                cache: match (variant, device) {
                    #[cfg(feature = "metal-kv16")]
                    (Variant::Attention, Device::Metal(_)) if half => LayerCache::Direct(
                        blocks::Cache::compressed(&self.kernels.as_ref().unwrap().pipelines),
                    ),
                    #[cfg(feature = "metal-attention")]
                    (Variant::Attention, Device::Metal(_)) => LayerCache::Direct(
                        blocks::Cache::optimized(&self.kernels.as_ref().unwrap().pipelines),
                    ),
                    #[cfg(feature = "metal-blocks")]
                    (Variant::Blocks | Variant::Vocab, Device::Metal(_)) => {
                        LayerCache::Direct(blocks::Cache::default())
                    }
                    _ => LayerCache::Candle(KvCache::new(2, 256)),
                },
            });
        }
        Ok((norm, blocks))
    }

    fn matrix<const N: usize>(
        &self,
        reader: &mut (impl Read + Seek),
        names: [&str; N],
    ) -> Result<Matrix> {
        let file = self.file;
        let first = &file.tensor_infos[names[0]];
        let dtype = first.ggml_dtype;
        let cols = first.shape.dims2()?.1;
        let stride = cols / dtype.block_size() * dtype.type_size();
        let mut rows = 0;
        for name in names {
            let t = &file.tensor_infos[name];
            let (n, width) = t.shape.dims2()?;
            if width != cols || t.ggml_dtype != dtype || !width.is_multiple_of(dtype.block_size()) {
                candle_core::bail!("incompatible projection {name}")
            }
            rows += n;
        }
        let mut data = vec![0; rows * stride];
        let mut rest = data.as_mut_slice();
        for name in names {
            let t = &file.tensor_infos[name];
            let (dst, next) = rest.split_at_mut(t.shape.dims()[0] * stride);
            reader.seek(SeekFrom::Start(file.tensor_data_offset + t.offset))?;
            reader.read_exact(dst)?;
            rest = next;
        }
        #[cfg(feature = "metal-gemv")]
        if let Some(k) = &self.kernels {
            return Ok(Matrix::Metal(Box::new(k.matrix(
                self.device,
                dtype,
                rows,
                cols,
                &data,
            )?)));
        }
        let qt = qtensor_from_ggml(dtype, &data, vec![rows, cols], self.device)?;
        Ok(Matrix::Candle(QMatMul::from_qtensor(qt)?))
    }
}

impl Model {
    pub(crate) fn from_gguf(
        file: Content,
        reader: &mut BufReader<File>,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let variant = if cfg!(feature = "metal-prefill") {
            Variant::Prefill
        } else if cfg!(feature = "metal-kv16") {
            Variant::Kv16
        } else if cfg!(feature = "metal-attention") {
            Variant::Attention
        } else if cfg!(feature = "metal-vocab") {
            Variant::Vocab
        } else if cfg!(feature = "metal-blocks") {
            Variant::Blocks
        } else if cfg!(feature = "metal-kquants") {
            Variant::KQuants
        } else if cfg!(feature = "metal-gemv") {
            Variant::Gemv
        } else {
            Variant::Packed
        };
        Self::load(file, reader, device, variant)
    }

    // The paired benchmark disables only the kernels being compared.
    pub(super) fn load(
        file: Content,
        reader: &mut BufReader<File>,
        device: &Device,
        variant: Variant,
    ) -> anyhow::Result<Self> {
        let loader = Loader {
            file: &file,
            device,
            #[cfg(feature = "metal-gemv")]
            kernels: match device {
                Device::Metal(md) if variant != Variant::Packed => Some(gemv::Kernels::new(md)?),
                _ => None,
            },
        };
        Ok(Self::assemble(loader, reader, variant)?)
    }

    fn assemble(
        loader: Loader<'_>,
        reader: &mut BufReader<File>,
        variant: Variant,
    ) -> Result<Self> {
        let file = loader.file;
        let device = loader.device;
        let eps = file.metadata["qwen2.attention.layer_norm_rms_epsilon"].to_f32()? as f64;
        let base = file.metadata["qwen2.rope.freq_base"].to_f32()?;
        let theta = (0..DIM)
            .step_by(2)
            .map(|i| 1. / base.powf(i as f32 / DIM as f32))
            .collect::<Vec<_>>();
        let positions = Tensor::arange(0, super::CONTEXT as u32, device)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        let angles = positions.matmul(&Tensor::new(theta.as_slice(), device)?.unsqueeze(0)?)?;

        #[cfg(feature = "metal-blocks")]
        let decoder = match (device, &loader.kernels, variant.decoder()) {
            (Device::Metal(md), Some(k), Variant::Blocks | Variant::Vocab | Variant::Attention) => {
                Some(blocks::Decoder::new(md, &k.pipelines, eps as f32)?)
            }
            _ => None,
        };
        let ((embeddings, output), (norm, blocks)) = match variant {
            #[cfg(feature = "metal-startup")]
            Variant::Startup => {
                let mut parallel = startup::independent(reader.get_ref())?;
                std::thread::scope(|scope| -> Result<_> {
                    // The worker allocates and fills new buffers only. Command
                    // encoding and synchronization stay on the calling thread.
                    let worker = std::thread::Builder::new()
                        .name("embeddings".into())
                        .spawn_scoped(scope, || loader.heads(&mut parallel, variant))?;
                    let layers = loader.layers(reader, variant, eps);
                    let heads = worker.join().map_err(|_| {
                        candle_core::Error::Msg("embedding worker panicked".into())
                    })??;
                    Ok((heads, layers?))
                })?
            }
            _ => (
                loader.heads(reader, variant)?,
                loader.layers(reader, variant, eps)?,
            ),
        };
        Ok(Self {
            #[cfg(feature = "metal-blocks")]
            decoder,
            embeddings,
            blocks,
            norm,
            output,
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    // Reserve only the known prompt. Large output limits and early cancellation
    // must not force the entire context into memory.
    #[cfg(all(feature = "metal-attention", not(feature = "reference")))]
    pub(crate) fn reserve_prompt(&mut self, device: &Device, count: usize) -> Result<()> {
        for block in &mut self.blocks {
            if let LayerCache::Direct(cache) = &mut block.cache
                && cache.grouped_attention()
            {
                cache.reserve(device.as_metal_device()?, count)?;
            }
        }
        Ok(())
    }

    pub(crate) fn clear_kv_cache(&mut self) {
        for block in &mut self.blocks {
            block.cache.reset();
        }
    }

    pub(crate) fn forward(&mut self, ids: &Tensor, offset: usize) -> Result<Tensor> {
        let hidden = self.hidden(ids, offset)?;
        self.output.forward(&self.normalized(&hidden)?)
    }

    #[cfg(all(feature = "metal-vocab", not(feature = "reference")))]
    pub(crate) fn vocab_step(
        &mut self,
        ids: &Tensor,
        offset: usize,
        sample: bool,
    ) -> Result<Option<u32>> {
        if !matches!(self.output, Matrix::Vocabulary(_)) {
            let logits = self.forward(ids, offset)?;
            return sample
                .then(|| logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>())
                .transpose();
        }
        // Earlier prompt chunks only populate the KV cache.
        let Some(hidden) = self.hidden_for_step(ids, offset, sample)? else {
            return Ok(None);
        };
        let Matrix::Vocabulary(head) = &self.output else {
            unreachable!()
        };
        head.greedy(&self.normalized(&hidden)?).map(Some)
    }

    fn hidden(&mut self, ids: &Tensor, offset: usize) -> Result<Tensor> {
        self.hidden_for_step(ids, offset, true)?
            .ok_or_else(|| candle_core::Error::Msg("missing final hidden state".into()))
    }

    fn hidden_for_step(
        &mut self,
        ids: &Tensor,
        offset: usize,
        sample: bool,
    ) -> Result<Option<Tensor>> {
        let (batch, n) = ids.dims2()?;
        if batch != 1
            || n == 0
            || n > super::PREFILL
            || offset > super::CONTEXT - n
            || self.blocks[0].cache.len() != offset
        {
            candle_core::bail!("invalid batch size, sequence length or cache position")
        }
        // Candle's causal Metal tiles start on 32-token boundaries.
        // For irregular cache offsets retain the explicit right-aligned mask.
        #[cfg(feature = "metal-attention")]
        let fused = matches!(&self.blocks[0].cache, LayerCache::Direct(cache) if cache.grouped_attention())
            && offset.is_multiple_of(32);
        #[cfg(not(feature = "metal-attention"))]
        let fused = false;
        let mask = if fused {
            None
        } else {
            causal_mask(n, offset, ids.device())?
        };
        let cos = self.cos.narrow(0, offset, n)?;
        let sin = self.sin.narrow(0, offset, n)?;
        let mut x = self.embeddings.embedding(ids)?;
        #[cfg(feature = "metal-blocks")]
        if n == 1
            && let Some(decoder) = &mut self.decoder
        {
            let hidden = decoder.run(&mut self.blocks, &x, &cos, &sin, offset)?;
            return Ok(sample.then_some(hidden));
        }
        #[cfg(feature = "metal-prefill")]
        let cache_only = !sample && self.blocks[0].prompt.is_some();
        #[cfg(not(feature = "metal-prefill"))]
        let cache_only = false;
        for (index, block) in self.blocks.iter_mut().enumerate() {
            // On earlier chunks the last layer only needs to populate its
            // own cache. No other layer consumes its output.
            if cache_only && index == LAYERS - 1 {
                block.prepare(&x, &cos, &sin)?;
                return Ok(None);
            }
            x = block.forward(&x, &cos, &sin, mask.as_ref())?;
        }
        Ok(sample.then_some(x))
    }

    fn normalized(&self, x: &Tensor) -> Result<Tensor> {
        let n = x.dim(1)?;
        let last = x.i((.., n - 1, ..))?.contiguous()?;
        self.norm.forward(&last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_decode_matches_grouped_attention() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        // Distinct values across both heads make an incorrect head stride visible.
        let tensor = |heads: usize, len: usize, factor: usize| {
            let values = (0..heads * len * DIM)
                .map(|i| ((i * factor % 1009) as f32 - 504.) / 512.)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (1, heads, len, DIM), &device)
        };
        let q = tensor(HEADS, 1, 173)?;
        let keys = tensor(KV_HEADS, crate::CONTEXT, 61)?;
        let values = tensor(KV_HEADS, crate::CONTEXT, 337)?;
        // Include partial and full buffers, KV growth, and Candle's switch
        // from one to two Metal passes at 1024 keys.
        for len in [1, 255, 256, 257, 1023, 1024, 1025, 4095, 4096] {
            let k = keys.narrow(2, 0, len)?;
            let v = values.narrow(2, 0, len)?;
            let expected = grouped_attention(&q, &k, &v, None)?;
            let actual = metal_decode(&q, &k, &v)?;
            let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(error < 1e-4, "length {len}, max attention error {error}");
        }
        Ok(())
    }

    #[test]
    fn mask_respects_cached_prefix() -> Result<()> {
        let mask = causal_mask(3, 2, &Device::Cpu)?.unwrap().to_vec2::<f32>()?;
        let neg = f32::NEG_INFINITY;
        assert_eq!(
            mask,
            [[0., 0., 0., neg, neg], [0., 0., 0., 0., neg], [0.; 5]]
        );
        assert!(causal_mask(1, 200, &Device::Cpu)?.is_none());
        Ok(())
    }
}
