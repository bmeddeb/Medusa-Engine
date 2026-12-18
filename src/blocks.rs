//! Encode a full batch-one token through all layers on Candle's Metal queue.
use super::{Block, DIM, FFN, HEADS, KV_HEADS, LayerCache, Matrix, WIDTH, gemv::MatVec};
use candle_core::{
    DType, MetalDevice, MetalStorage, Result, Storage, Tensor,
    op::BackpropOp,
    quantized::GgmlDType::{Q4K, Q5_0, Q6K, Q8_0},
};
use candle_metal_kernels::{
    self as metal,
    metal::{Buffer, ComputeCommandEncoder as Encoder, ComputePipeline},
};
use objc2_metal::MTLSize;
use std::sync::Arc;

#[cfg(feature = "metal-prefill")]
#[path = "prefill.rs"]
mod prefill;
#[cfg(feature = "metal-prefill")]
#[path = "prompt_qkv.rs"]
pub(super) mod prompt_qkv;
#[cfg(feature = "metal-prefill")]
pub(super) use prefill::Prompt;

const KV: usize = KV_HEADS * DIM;
const CHUNK: usize = 256;
// One SIMD group per shard and KV head. FP32 uses the vector path for
// short histories. The FP16 path also handles empty and partial shards.
#[cfg(feature = "metal-attention")]
const SPLITS: usize = 32;
#[cfg(feature = "metal-attention")]
const _: () =
    assert!(HEADS == 14 && KV_HEADS == 2 && DIM == 64 && SPLITS == metal::SDPA_2PASS_BLOCKS);

fn tensor(md: &MetalDevice, data: Arc<Buffer>, shape: impl Into<candle_core::Shape>) -> Tensor {
    let shape = shape.into();
    let storage = MetalStorage::new(data, md.clone(), shape.elem_count(), DType::F32);
    Tensor::from_storage(Storage::Metal(storage), shape, BackpropOp::none(), false)
}

// One packed [K0, K1, V0, V1] allocation per layer. Prefill and decode see
// the same head pitch. Only the initialized prefix is exposed to attention.
#[derive(Default)]
pub(super) struct Cache {
    data: Option<Arc<Buffer>>,
    len: usize,
    capacity: usize,
    #[cfg(feature = "metal-attention")]
    write: Option<ComputePipeline>,
    #[cfg(feature = "metal-kv16")]
    half: bool,
}

impl Cache {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[cfg(feature = "metal-attention")]
    pub(super) fn optimized(p: &Pipelines) -> Self {
        Self {
            write: Some(p.write.clone()),
            ..Self::default()
        }
    }

    #[cfg(feature = "metal-attention")]
    pub(super) fn grouped_attention(&self) -> bool {
        self.write.is_some()
    }

    #[cfg(feature = "metal-kv16")]
    pub(super) fn compressed(p: &Pipelines) -> Self {
        Self {
            write: Some(p.prefill16.clone()),
            half: true,
            ..Self::default()
        }
    }

    fn dtype(&self) -> DType {
        #[cfg(feature = "metal-kv16")]
        if self.half {
            return DType::F16;
        }
        DType::F32
    }

    pub(super) fn reset(&mut self) {
        self.len = 0;
        self.capacity = 0;
        self.data = None;
    }

    pub(super) fn reserve(&mut self, md: &MetalDevice, count: usize) -> Result<Arc<Buffer>> {
        let required = self.len + count;
        if count == 0 || required > crate::CONTEXT {
            candle_core::bail!("block cache exceeds context")
        }
        if required > self.capacity {
            let cap = required.next_multiple_of(CHUNK);
            #[cfg(feature = "metal-attention")]
            // Candle's pool already rounds buffer sizes to a power of two.
            // Use that entire pitch before reallocating and copying the prefix.
            let cap = if self.grouped_attention() {
                cap.next_power_of_two().min(crate::CONTEXT)
            } else {
                cap
            };
            let data = md.new_buffer(cap * 2 * KV, self.dtype(), "medusa-kv")?;
            if let Some(old) = &self.data {
                let cmd = md.command_encoder()?;
                metal::call_copy2d(
                    md.device(),
                    &cmd,
                    md.kernels(),
                    if self.dtype() == DType::F16 {
                        metal::copy2d::HALF
                    } else {
                        metal::copy2d::FLOAT
                    },
                    old,
                    &data,
                    2 * KV_HEADS,
                    self.len * DIM,
                    self.capacity * DIM,
                    cap * DIM,
                    0,
                    0,
                )
                .map_err(candle_core::Error::wrap)?;
            }
            self.data = Some(data);
            self.capacity = cap;
        }
        Ok(self.data.as_ref().unwrap().clone())
    }

    pub(super) fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let md = k.device().as_metal_device()?;
        let n = k.dim(2)?;
        if k.dims() != [1, KV_HEADS, n, DIM]
            || v.dims() != k.dims()
            || v.device().as_metal_device()?.id() != md.id()
        {
            candle_core::bail!("invalid block KV append")
        }
        let data = self.reserve(md, n)?;
        #[cfg(feature = "metal-kv16")]
        if self.half {
            let total = self.len + n;
            let view = md.new_buffer(total * 2 * KV, DType::F32, "medusa-prompt-kv")?;
            {
                let cmd = md.command_encoder()?;
                let enc = cmd.as_ref();
                enc.set_compute_pipeline_state(self.write.as_ref().unwrap());
                bind(enc, 0, k, n * KV)?;
                bind(enc, 1, v, n * KV)?;
                enc.set_output_buffer(2, Some(&data), 0);
                enc.set_output_buffer(3, Some(&view), 0);
                enc.set_bytes(4, &[self.capacity as u32, self.len as u32, n as u32, 0]);
                enc.dispatch_thread_groups(size(total), size(64));
            }
            self.len = total;
            let view = tensor(md, view, (2, KV_HEADS, total, DIM));
            return Ok((view.narrow(0, 0, 1)?, view.narrow(0, 1, 1)?));
        }
        let all = tensor(md, data, 2 * KV * self.capacity);
        let view = |i| {
            all.narrow(0, i * KV * self.capacity, KV * self.capacity)?
                .reshape((1, KV_HEADS, self.capacity, DIM))
        };
        let (keys, values) = (view(0)?, view(1)?);
        let copy = || -> Result<()> {
            keys.slice_set(k, 2, self.len)?;
            values.slice_set(v, 2, self.len)
        };
        #[cfg(feature = "metal-attention")]
        if let Some(write) = &self.write {
            let cmd = md.command_encoder()?;
            let enc = cmd.as_ref();
            enc.set_compute_pipeline_state(write);
            bind(enc, 0, k, KV * n)?;
            bind(enc, 1, v, KV * n)?;
            enc.set_output_buffer(2, self.data.as_deref(), 0);
            enc.set_bytes(3, &[self.capacity as u32, self.len as u32, n as u32, 0]);
            enc.dispatch_thread_groups(size(n), size(64));
        } else {
            copy()?;
        }
        #[cfg(not(feature = "metal-attention"))]
        copy()?;
        self.len += n;
        Ok((keys.narrow(2, 0, self.len)?, values.narrow(2, 0, self.len)?))
    }
}

#[derive(Clone)]
pub(super) struct Pipelines {
    #[cfg(feature = "metal-prefill")]
    pub(super) prompt: Prompt,
    qkv: ComputePipeline,
    norm: ComputePipeline,
    gate: ComputePipeline,
    #[cfg(feature = "metal-attention")]
    write: ComputePipeline,
    #[cfg(feature = "metal-attention")]
    part: ComputePipeline,
    #[cfg(feature = "metal-attention")]
    merge: ComputePipeline,
    #[cfg(feature = "metal-kv16")]
    prefill16: ComputePipeline,
    #[cfg(feature = "metal-kv16")]
    qkv16: ComputePipeline,
    #[cfg(feature = "metal-kv16")]
    part16: ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(
        compile: impl Fn(&'static str) -> anyhow::Result<ComputePipeline>,
    ) -> anyhow::Result<Self> {
        let norm = compile("medusa_norm")?;
        if norm.max_total_threads_per_threadgroup() < WIDTH / 4 {
            return Err(
                anyhow::anyhow!("insufficient Metal threads for block RMSNorm")
                    .context(crate::MetalInitError::UnsupportedDevice),
            );
        }
        Ok(Self {
            #[cfg(feature = "metal-prefill")]
            prompt: Prompt::new(&compile)?,
            norm,
            qkv: compile("medusa_qkv")?,
            gate: compile("medusa_gate")?,
            #[cfg(feature = "metal-attention")]
            write: compile("medusa_write_kv")?,
            #[cfg(feature = "metal-attention")]
            part: compile("medusa_part")?,
            #[cfg(feature = "metal-attention")]
            merge: compile("medusa_merge")?,
            #[cfg(feature = "metal-kv16")]
            prefill16: compile("medusa_prefill16")?,
            #[cfg(feature = "metal-kv16")]
            qkv16: compile("medusa_qkv16")?,
            #[cfg(feature = "metal-kv16")]
            part16: compile("medusa_part16")?,
        })
    }
}

pub(super) struct Decoder {
    pipelines: Pipelines,
    eps: f32,
    norm: Arc<Buffer>,
    query: Arc<Buffer>,
    context: Arc<Buffer>,
    attention: Arc<Buffer>,
    residual: Arc<Buffer>,
    product: Arc<Buffer>,
    partial: Arc<Buffer>,
    sums: Arc<Buffer>,
    maxs: Arc<Buffer>,
}

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

fn bind(enc: &Encoder, index: usize, t: &Tensor, count: usize) -> Result<()> {
    let (s, l) = t.storage_and_layout();
    let Storage::Metal(m) = &*s else {
        candle_core::bail!("expected Metal block input")
    };
    if t.dtype() != DType::F32
        || t.elem_count() != count
        || !l.is_contiguous()
        || !l.start_offset().is_multiple_of(4)
    {
        candle_core::bail!("unexpected block input layout")
    }
    enc.set_input_buffer(index, Some(m.buffer()), l.start_offset() * 4);
    Ok(())
}

fn projection(m: &Matrix) -> Result<&MatVec> {
    let Matrix::Metal(m) = m else {
        candle_core::bail!("expected Metal projection")
    };
    Ok(m)
}

impl Decoder {
    pub(super) fn new(md: &MetalDevice, pipelines: &Pipelines, eps: f32) -> Result<Self> {
        let alloc = |n| md.new_buffer(n, DType::F32, "medusa-scratch");
        let tiles = HEADS * metal::SDPA_2PASS_BLOCKS;
        // The same buffer holds either Candle's numerators or the custom
        // packed records (64 numerators, peak and softmax denominator).
        let stride = if cfg!(feature = "metal-attention") {
            DIM + 2
        } else {
            DIM
        };
        Ok(Self {
            pipelines: pipelines.clone(),
            eps,
            norm: alloc(WIDTH)?,
            query: alloc(WIDTH)?,
            context: alloc(WIDTH)?,
            attention: alloc(WIDTH)?,
            residual: alloc(WIDTH)?,
            product: alloc(FFN)?,
            partial: alloc(tiles * stride)?,
            sums: alloc(tiles)?,
            maxs: alloc(tiles)?,
        })
    }

    fn normalize(&self, md: &MetalDevice, x: &Buffer, weight: &Tensor, add: bool) -> Result<()> {
        let cmd = md.command_encoder()?;
        let enc = cmd.as_ref();
        enc.set_compute_pipeline_state(&self.pipelines.norm);
        enc.set_input_buffer(0, Some(x), 0);
        bind(enc, 1, weight, WIDTH)?;
        enc.set_output_buffer(2, Some(&self.norm), 0);
        enc.set_input_buffer(3, add.then_some(&self.attention), 0);
        enc.set_output_buffer(4, add.then_some(&self.residual), 0);
        enc.set_bytes(5, &self.eps);
        enc.dispatch_thread_groups(size(1), size(WIDTH / 4));
        Ok(())
    }

    fn attend(&self, md: &MetalDevice, kv: &Buffer, cap: usize, n: usize) -> Result<()> {
        let cmd = md.command_encoder()?;
        let enc = cmd.as_ref();
        let q = [1, HEADS, 1, DIM];
        let k = [1, KV_HEADS, n, DIM];
        let stride = [cap * KV, cap * DIM, DIM, 1];
        let v_offset = cap * KV * 4;
        let scale = (DIM as f32).sqrt().recip();
        let dtype = metal::SdpaDType::F32;
        if n >= 1024 {
            metal::call_sdpa_vector_2pass(
                md.device(),
                enc,
                md.kernels(),
                0,
                &q,
                &self.query,
                0,
                &k,
                &stride,
                kv,
                v_offset,
                &stride,
                kv,
                &self.context,
                &self.partial,
                &self.sums,
                &self.maxs,
                scale,
                1.,
                dtype,
            )
        } else {
            metal::call_sdpa_vector(
                md.device(),
                enc,
                md.kernels(),
                0,
                &q,
                &self.query,
                0,
                &k,
                &stride,
                kv,
                v_offset,
                &stride,
                kv,
                &self.context,
                scale,
                1.,
                dtype,
            )
        }
        .map_err(candle_core::Error::wrap)
    }

    #[cfg(feature = "metal-attention")]
    fn grouped(&self, md: &MetalDevice, cache: &Cache, n: usize) -> Result<()> {
        let kv = cache
            .data
            .as_deref()
            .ok_or_else(|| candle_core::Error::Msg("empty KV cache".into()))?;
        let cap = cache.capacity;
        let (part, groups) = (&self.pipelines.part, 4);
        #[cfg(feature = "metal-kv16")]
        let (part, groups) = if cache.half {
            (&self.pipelines.part16, 2)
        } else {
            (part, groups)
        };
        let cmd = md.command_encoder()?;
        let enc = cmd.as_ref();
        enc.set_compute_pipeline_state(part);
        enc.set_input_buffer(0, Some(&self.query), 0);
        enc.set_input_buffer(1, Some(kv), 0);
        enc.set_output_buffer(2, Some(&self.partial), 0);
        enc.set_bytes(3, &[cap as u32, n as u32]);
        enc.dispatch_thread_groups(size(KV_HEADS * SPLITS / groups), size(groups * 32));
        enc.set_compute_pipeline_state(&self.pipelines.merge);
        enc.set_input_buffer(0, Some(&self.partial), 0);
        enc.set_output_buffer(1, Some(&self.context), 0);
        enc.dispatch_thread_groups(size(WIDTH / 2 / 4), size(128));
        Ok(())
    }

    // Acquire one guard per stage so Candle can submit the first buffer
    // while later layers are still being encoded. A guard holds the queue
    // lock, so always release it before calling another stage.
    pub(super) fn run(
        &mut self,
        blocks: &mut [Block],
        input: &Tensor,
        co: &Tensor,
        si: &Tensor,
        pos: usize,
    ) -> Result<Tensor> {
        let md = input.device().as_metal_device()?;
        let (s, l) = input.storage_and_layout();
        let Storage::Metal(first) = &*s else {
            candle_core::bail!("expected Metal embedding")
        };
        if input.dtype() != DType::F32
            || input.dims() != [1, 1, WIDTH]
            || !l.is_contiguous()
            || l.start_offset() != 0
        {
            candle_core::bail!("unexpected embedding layout")
        }
        let output = md.new_buffer(WIDTH, DType::F32, "medusa-block-output")?;
        for (i, b) in blocks.iter_mut().enumerate() {
            let x = if i == 0 { first.buffer() } else { &output };
            let LayerCache::Direct(cache) = &mut b.cache else {
                candle_core::bail!("expected direct Metal cache")
            };
            if pos != cache.len {
                candle_core::bail!("incorrect block cache offset")
            }
            let kv = cache.reserve(md, 1)?;
            let qk = projection(&b.qk.weight)?.packed(WIDTH + KV, WIDTH, &[Q5_0])?;
            let v = projection(&b.v.weight)?.packed(KV, WIDTH, &[Q5_0, Q8_0])?;
            let is_q8 = v.dtype() == Q8_0;
            let att = projection(&b.attention)?;
            att.packed(WIDTH, WIDTH, &[Q5_0])?;
            let gate = projection(&b.gate_up)?.packed(2 * FFN, WIDTH, &[Q5_0])?;
            let down = projection(&b.down)?;
            down.packed(WIDTH, FFN, &[Q4K, Q6K])?;

            self.normalize(md, x, b.attention_norm.weight(), false)?;
            let cmd = md.command_encoder()?;
            let enc = cmd.as_ref();
            let qkv = &self.pipelines.qkv;
            #[cfg(feature = "metal-kv16")]
            let qkv = if cache.half {
                &self.pipelines.qkv16
            } else {
                qkv
            };
            enc.set_compute_pipeline_state(qkv);
            enc.set_input_buffer(0, Some(qk.buffer()), 0);
            enc.set_input_buffer(1, Some(v.buffer()), 0);
            enc.set_input_buffer(2, Some(&self.norm), 0);
            bind(enc, 3, &b.qk.bias, WIDTH + KV)?;
            bind(enc, 4, &b.v.bias, KV)?;
            bind(enc, 5, co, DIM / 2)?;
            bind(enc, 6, si, DIM / 2)?;
            enc.set_output_buffer(7, Some(&self.query), 0);
            enc.set_output_buffer(8, Some(&kv), 0);
            enc.set_bytes(9, &[cache.capacity as u32, pos as u32, is_q8 as u32, 0]);
            let groups = (WIDTH + KV) / 2 + KV / if is_q8 { 4 } else { 2 };
            enc.dispatch_thread_groups(size(groups / 4), size(128));
            drop(cmd);

            #[cfg(feature = "metal-attention")]
            if cache.grouped_attention() && (pos + 1 >= SPLITS * 8 || cache.dtype() == DType::F16) {
                self.grouped(md, cache, pos + 1)?;
            } else {
                self.attend(md, &kv, cache.capacity, pos + 1)?;
            }
            #[cfg(not(feature = "metal-attention"))]
            self.attend(md, &kv, cache.capacity, pos + 1)?;
            att.encode((&self.context, 0), &self.attention, None)?;
            self.normalize(md, x, b.ffn_norm.weight(), true)?;

            let cmd = md.command_encoder()?;
            let enc = cmd.as_ref();
            enc.set_compute_pipeline_state(&self.pipelines.gate);
            enc.set_input_buffer(0, Some(gate.buffer()), 0);
            enc.set_input_buffer(1, Some(&self.norm), 0);
            enc.set_output_buffer(2, Some(&self.product), 0);
            enc.dispatch_thread_groups(size(FFN / 4), size(128));
            drop(cmd);
            // The residual holds the last use of x. Subsequent layers can
            // safely reuse output, ordered by Candle's tracked bindings.
            down.encode((&self.product, 0), &output, Some((&self.residual, 0)))?;
            cache.len += 1;
        }
        Ok(tensor(md, output, (1, 1, WIDTH)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn cache_keeps_both_heads_to_context_limit() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let mut cache = Cache::default();
        let n = crate::CONTEXT;
        let values = Tensor::arange(0u32, (2 * KV * n) as u32, &device)?
            .to_dtype(DType::F32)?
            .reshape((2, KV_HEADS, n, DIM))?;
        let k = values.narrow(0, 0, 1)?;
        let v = values.narrow(0, 1, 1)?;
        while cache.len() < n {
            let pos = cache.len();
            let count = (n - pos).min(117);
            let (keys, values) = cache.append(
                &k.narrow(2, pos, count)?.contiguous()?,
                &v.narrow(2, pos, count)?.contiguous()?,
            )?;
            if cache.len() == n {
                for (observed, expected) in [(keys, &k), (values, &v)] {
                    assert_eq!(
                        (observed - expected)?
                            .abs()?
                            .max_all()?
                            .to_scalar::<f32>()?,
                        0.
                    );
                }
            }
        }
        assert!(cache.reserve(device.as_metal_device()?, 1).is_err());
        assert_eq!(cache.len(), n);
        Ok(())
    }

    #[cfg(feature = "metal-attention")]
    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn grouped_attention_and_kv_growth() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let md = device.as_metal_device()?;
        let pipelines = super::super::gemv::Kernels::new(md)?.pipelines;
        let mut decoder = Decoder::new(md, &pipelines, 1e-6)?;
        let mut cache = Cache::optimized(&pipelines);
        let input = |count: usize, factor: usize| {
            (0..count)
                .map(|i| ((i * factor % 2039) as f32 - 1019.) / 333.)
                .collect::<Vec<_>>()
        };
        decoder.query = md.new_buffer_with_data(&input(WIDTH, 8191))?;
        let n = crate::CONTEXT;
        let keys = Tensor::from_vec(input(KV * n, 173), (1, KV_HEADS, n, DIM), &device)?;
        let values = Tensor::from_vec(input(KV * n, 337), (1, KV_HEADS, n, DIM), &device)?;
        // Exercise every partial tile length, growth with live data, then
        // reuse after a reset with an already reserved, mostly empty cache.
        for reserve in [false, true] {
            if reserve {
                cache.reserve(md, n)?;
            }
            for end in [
                255, 256, 257, 258, 259, 260, 261, 262, 263, 511, 512, 513, 1023, 1024, 1025, 1054,
                2048, 2049, 3968, 4095, 4096,
            ] {
                let len = end - cache.len();
                // Nonzero offsets in both input views, just as for sliced QK.
                let chunk = Tensor::cat(
                    &[
                        &keys.narrow(2, 0, len)?,
                        &keys.narrow(2, cache.len(), len)?,
                        &values.narrow(2, cache.len(), len)?,
                    ],
                    1,
                )?;
                let (k, v) = cache.append(&chunk.narrow(1, 2, 2)?, &chunk.narrow(1, 4, 2)?)?;
                assert_eq!(cache.len(), end);
                assert!(cache.capacity.is_power_of_two() && cache.capacity >= end);
                if end == n {
                    for (got, want) in [(k, &keys), (v, &values)] {
                        assert_eq!((got - want)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
                    }
                }
                if end < 256 {
                    continue;
                }
                let data = cache.data.as_ref().unwrap();
                let read = || tensor(md, decoder.context.clone(), WIDTH).to_vec1::<f32>();
                decoder.attend(md, data, cache.capacity, end)?;
                let a = read()?;
                decoder.grouped(md, &cache, end)?;
                let b = read()?;
                let mut error = 0f32;
                for (x, y) in a.iter().zip(b) {
                    assert!(x.is_finite() && y.is_finite());
                    error = error.max((x - y).abs());
                }
                eprintln!("at {end} keys, reserved={reserve}, attention delta {error}");
                assert!(error < 1e-4);
            }
            assert!(cache.reserve(md, 1).is_err());
            cache.reset();
            assert!(cache.grouped_attention() && cache.data.is_none());
            assert_eq!(cache.len(), 0);
        }
        Ok(())
    }

    #[cfg(feature = "metal-kv16")]
    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn compressed_cache_matches_rounded_reference() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let md = device.as_metal_device()?;
        let pipelines = super::super::gemv::Kernels::new(md)?.pipelines;
        let mut decoder = Decoder::new(md, &pipelines, 1e-6)?;
        let mut cache = Cache::compressed(&pipelines);
        let mut control = Cache::optimized(&pipelines);
        let input = |count: usize, seed: usize| {
            (0..count)
                .map(|i| (((i + seed) * 173 % 2039) as f32 - 1019.) / 333.)
                .collect::<Vec<_>>()
        };
        decoder.query = md.new_buffer_with_data(&input(WIDTH, 8191))?;
        let exact = |a: &Tensor, b: &Tensor| -> Result<()> {
            assert_eq!((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
            Ok(())
        };
        for reserve in [false, true] {
            if reserve {
                cache.reserve(md, crate::CONTEXT)?;
            }
            for end in [
                1, 2, 7, 8, 9, 31, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
                2048, 2049, 3968, 4095, 4096,
            ] {
                let start = cache.len();
                let len = end - start;
                let chunk =
                    Tensor::from_vec(input(6 * len * DIM, start), (1, 6, len, DIM), &device)?;
                let k = chunk.narrow(1, 2, 2)?;
                let v = chunk.narrow(1, 4, 2)?;
                let round = |x: &Tensor| x.to_dtype(DType::F16)?.to_dtype(DType::F32);
                let (ka, va) = cache.append(&k, &v)?;
                let (kb, vb) = control.append(&round(&k)?, &round(&v)?)?;
                assert_eq!(cache.len(), end);
                // Inspect both the persistent half data and the transient prompt view.
                let stored = MetalStorage::new(
                    cache.data.as_ref().unwrap().clone(),
                    md.clone(),
                    2 * KV * cache.capacity,
                    DType::F16,
                );
                let stored = Tensor::from_storage(
                    Storage::Metal(stored),
                    (2, KV_HEADS, cache.capacity, DIM),
                    BackpropOp::none(),
                    false,
                )
                .narrow(2, 0, end)?
                .contiguous()?
                .to_dtype(DType::F32)?;
                for (i, (view, reference, fresh)) in [(ka, kb, k), (va, vb, v)].iter().enumerate() {
                    exact(&stored.narrow(0, i, 1)?, reference)?;
                    exact(&view.narrow(2, start, len)?, fresh)?;
                    if start != 0 {
                        exact(&view.narrow(2, 0, start)?, &reference.narrow(2, 0, start)?)?;
                    }
                }
                let read = || tensor(md, decoder.context.clone(), WIDTH).to_vec1::<f32>();
                decoder.grouped(md, &cache, end)?;
                let a = read()?;
                decoder.attend(md, control.data.as_deref().unwrap(), control.capacity, end)?;
                let b = read()?;
                let mut error = 0f32;
                for (x, y) in a.iter().zip(b) {
                    assert!(x.is_finite() && y.is_finite());
                    error = error.max((x - y).abs());
                }
                eprintln!("at {end} keys, reserved={reserve}, FP16 attention delta {error}");
                assert!(error < 1e-4);
            }
            assert!(cache.reserve(md, 1).is_err());
            cache.reset();
            control.reset();
            assert!(cache.data.is_none() && cache.half && cache.grouped_attention());
            assert_eq!(cache.len(), 0);
        }
        Ok(())
    }
}
