//! Exact, batch-one greedy decoding for the pinned Q8_0 output matrix.
use super::WIDTH;
use crate::VOCAB;
use candle_core::{
    DType, MetalDevice, MetalStorage, Module, Result, Storage, Tensor,
    op::BackpropOp,
    quantized::{GgmlDType, gguf_file::Content},
};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::MTLSize;
use std::{
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

const ROWS: usize = VOCAB as usize;
const TILE: usize = 128;
const BLOCKS: usize = TILE * (WIDTH / 32);
const WINNERS: usize = ROWS / 64;
const _: () = assert!(ROWS == 151936 && ROWS.is_multiple_of(TILE) && WIDTH == 896);

#[derive(Clone)]
pub(super) struct Pipelines {
    bounds: ComputePipeline,
    cutoff: ComputePipeline,
    refine: ComputePipeline,
    select: ComputePipeline,
    logits: ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(
        compile: impl Fn(&'static str) -> anyhow::Result<ComputePipeline>,
    ) -> anyhow::Result<Self> {
        let bounds = compile("medusa_bounds")?;
        let cutoff = compile("medusa_cutoff")?;
        let refine = compile("medusa_refine")?;
        let select = compile("medusa_select")?;
        let logits = compile("medusa_logits")?;
        if cutoff.max_total_threads_per_threadgroup() < 512
            || select.max_total_threads_per_threadgroup() < 512
            || logits.max_total_threads_per_threadgroup() < 256
        {
            return Err(
                anyhow::anyhow!("insufficient threads for Metal vocabulary kernels")
                    .context(crate::MetalInitError::UnsupportedDevice),
            );
        }
        Ok(Self {
            bounds,
            cutoff,
            refine,
            select,
            logits,
        })
    }
}

pub(super) struct Head {
    md: MetalDevice,
    weights: Arc<Buffer>,
    pipes: Pipelines,
}

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

// Stream one tile at a time into the upload buffer. This rearranges bytes
// only. No second full matrix is kept in memory.
fn pack(reader: &mut impl Read, dst: &mut [u8]) -> Result<()> {
    if !dst.len().is_multiple_of(BLOCKS * 34) {
        candle_core::bail!("incomplete vocabulary tile")
    }
    let mut tile = vec![0u8; BLOCKS * 34];
    for out in dst.as_chunks_mut::<{ BLOCKS * 34 }>().0 {
        reader.read_exact(&mut tile)?;
        let (scales, data) = out.split_at_mut(BLOCKS * 2);
        let (high, low) = data.split_at_mut(BLOCKS * 16);
        for (i, block) in tile.as_chunks::<34>().0.iter().enumerate() {
            if block[1] & 0x7c == 0x7c {
                candle_core::bail!("nonfinite Q8_0 scale")
            }
            scales[2 * i..2 * i + 2].copy_from_slice(&block[..2]);
            for (j, q) in block[2..].as_chunks::<8>().0.iter().enumerate() {
                let a = u32::from_le_bytes(q[..4].try_into().unwrap());
                let b = u32::from_le_bytes(q[4..].try_into().unwrap());
                let offset = 16 * i + 4 * j;
                high[offset..offset + 4]
                    .copy_from_slice(&((a & 0xf0f0f0f0) | ((b >> 4) & 0x0f0f0f0f)).to_le_bytes());
                low[offset..offset + 4]
                    .copy_from_slice(&((a & 0x0f0f0f0f) | ((b << 4) & 0xf0f0f0f0)).to_le_bytes());
            }
        }
    }
    Ok(())
}

impl Head {
    pub(super) fn load(
        file: &Content,
        reader: &mut (impl Read + Seek),
        md: &MetalDevice,
        pipes: &Pipelines,
        direct: bool,
    ) -> Result<Self> {
        let info = &file.tensor_infos["output.weight"];
        if info.ggml_dtype != GgmlDType::Q8_0 || info.shape.dims() != [ROWS, WIDTH] {
            candle_core::bail!("unsupported vocabulary projection")
        }
        reader.seek(SeekFrom::Start(file.tensor_data_offset + info.offset))?;
        const LEN: usize = ROWS * (WIDTH / 32) * 34;
        let weights = if direct {
            let buffer = md
                .device()
                .new_buffer(LEN, objc2_metal::MTLResourceOptions::StorageModeShared)
                .map_err(candle_core::Error::wrap)?;
            let ptr = buffer.contents();
            if ptr.is_null() || buffer.length() < LEN {
                candle_core::bail!("invalid shared vocabulary buffer")
            }
            // SAFETY: exclusive, freshly allocated shared storage of at least
            // LEN bytes. No GPU can access it until we return the finished head.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(ptr.cast::<std::mem::MaybeUninit<u8>>(), LEN)
            };
            let mut scratch = vec![0; BLOCKS * 34 * 8];
            for chunk in dst.chunks_mut(scratch.len()) {
                let data = &mut scratch[..chunk.len()];
                pack(reader, data)?;
                chunk.write_copy_of_slice(data);
            }
            Arc::new(buffer)
        } else {
            let mut data = vec![0u8; LEN];
            pack(reader, &mut data)?;
            md.new_buffer_with_data(&data)?
        };
        Ok(Self {
            md: md.clone(),
            weights,
            pipes: pipes.clone(),
        })
    }

    fn project(&self, x: &Tensor, out: &Buffer, screen: Option<(&Buffer, &Buffer)>) -> Result<()> {
        let (s, l) = x.storage_and_layout();
        let Storage::Metal(input) = &*s else {
            candle_core::bail!("expected Metal vocabulary input")
        };
        if x.dtype() != DType::F32
            || x.device().as_metal_device()?.id() != self.md.id()
            || l.dims() != [1, WIDTH]
            || !l.is_contiguous()
            || !l.start_offset().is_multiple_of(4)
        {
            candle_core::bail!("invalid vocabulary input")
        }
        let bind = |e: &candle_metal_kernels::metal::ComputeCommandEncoder,
                    pipe: &ComputePipeline| {
            e.set_compute_pipeline_state(pipe);
            e.set_input_buffer(0, Some(&self.weights), 0);
            e.set_input_buffer(1, Some(input.buffer()), l.start_offset() * 4);
        };
        let cmd = self.md.command_encoder()?;
        let e = cmd.as_ref();
        let Some((bounds, cutoff)) = screen else {
            bind(e, &self.pipes.logits);
            e.set_output_buffer(2, Some(out), 0);
            e.dispatch_thread_groups(size(ROWS / 16), size(256));
            return Ok(());
        };
        bind(e, &self.pipes.bounds);
        e.set_output_buffer(2, Some(bounds), 0);
        e.dispatch_thread_groups(size(ROWS / 16), size(128));
        bind(e, &self.pipes.cutoff);
        e.set_input_buffer(2, Some(bounds), 0);
        e.set_output_buffer(3, Some(cutoff), 0);
        e.dispatch_thread_groups(size(1), size(512));
        bind(e, &self.pipes.refine);
        e.set_input_buffer(2, Some(bounds), 0);
        e.set_input_buffer(3, Some(cutoff), 0);
        e.set_output_buffer(4, Some(out), 0);
        e.dispatch_thread_groups(size(ROWS / 128), size(64));
        Ok(())
    }

    pub(super) fn greedy(&self, x: &Tensor) -> Result<u32> {
        let partial = self
            .md
            .new_buffer(2 * WINNERS, DType::U32, "vocab-candidates")?;
        let bounds = self.md.new_buffer(ROWS, DType::F32, "vocab-bounds")?;
        let cutoff = self.md.new_buffer(1, DType::F32, "vocab-cutoff")?;
        self.project(x, &partial, Some((&bounds, &cutoff)))?;
        let answer = self.md.allocate_buffer(size_of::<u32>())?;
        {
            let cmd = self.md.command_encoder()?;
            let e = cmd.as_ref();
            e.set_compute_pipeline_state(&self.pipes.select);
            e.set_input_buffer(0, Some(&partial), 0);
            e.set_output_buffer(1, Some(&answer), 0);
            e.set_bytes(2, &(WINNERS as u32));
            e.dispatch_thread_groups(size(1), size(512));
        }
        self.md.flush_and_wait_current()?;
        let ptr = answer.contents();
        if ptr.is_null() || answer.length() < size_of::<u32>() {
            candle_core::bail!("invalid shared result buffer")
        }
        // SAFETY: allocate_buffer returns shared storage. The command that
        // writes the sole u32 is complete. Holding its Arc prevents reuse.
        let id = unsafe { ptr.cast::<u32>().read_unaligned() };
        if id >= VOCAB {
            candle_core::bail!("invalid vocabulary score or token")
        }
        Ok(id)
    }
}

impl Module for Head {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let out = self.md.new_buffer(ROWS, DType::F32, "vocab-logits")?;
        self.project(x, &out, None)?;
        let scores = MetalStorage::new(out, self.md.clone(), ROWS, DType::F32);
        let scores =
            Tensor::from_storage(Storage::Metal(scores), (1, ROWS), BackpropOp::none(), false);
        #[cfg(test)]
        assert_eq!(
            self.greedy(x)?,
            scores.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?
        );
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    // Audit the actual selection path on each hidden vector against the original
    // Q8_0 head. Load that second projection only in this offline test.
    #[cfg(not(feature = "reference"))]
    #[test]
    #[ignore = "requires Metal and local weights"]
    fn vocab_matches_all_scores() -> anyhow::Result<()> {
        use super::super::{Matrix, Model, Variant};

        use std::{fmt::Write, time::Instant};
        let d = crate::metal_device()?;
        let dir = std::path::Path::new("models/qwen-coder");
        let toks = crate::tokenizer(dir)?;
        let (file, mut reader) = crate::weights(dir)?;
        let loader = super::super::Loader {
            file: &file,
            device: &d,
            kernels: Some(super::super::gemv::Kernels::new(d.as_metal_device()?)?),
        };
        let reference = loader.matrix(&mut reader, ["output.weight"])?;
        let mut model = Model::load(file, &mut reader, &d, Variant::Vocab)?;
        let mut csv =
            String::from("case,step,winner,threshold,max_logit,min_slack,refined_rows,max_error\n");
        let mut timing = String::from("case,step,order,variant,elapsed_ns,winner\n");
        use crate::gemv_pairs::{ADD, TREE};
        let long = format!("{}\n{TREE}", " context".repeat(1010));
        for (name, prompt, steps) in [
            ("short", ADD, 30),
            ("code", TREE, 128),
            ("context", &long, 96),
            (
                "other",
                "Explain why clouds look white, en français. 你好",
                64,
            ),
        ] {
            let ids = crate::prompt(&toks, crate::SYSTEM, prompt)?;
            let mut pieces = ids.chunks(128);
            let mut tokens = pieces.next_back().unwrap().to_vec();
            let mut offset = 0;
            for part in pieces {
                model.hidden(&Tensor::new(part, &d)?.unsqueeze(0)?, offset)?;
                offset += part.len();
            }
            for step in 0..steps {
                let h = model.hidden(&Tensor::new(tokens.as_slice(), &d)?.unsqueeze(0)?, offset)?;
                let x = model.normalized(&h)?;
                let Matrix::Vocabulary(head) = &model.output else {
                    unreachable!()
                };
                let scores = reference.forward(&x)?.squeeze(0)?;
                let y = head.forward(&x)?.squeeze(0)?;
                let max_err = (&y - &scores)?.abs()?.max_all()?.to_scalar::<f32>()?;
                let chosen = y.argmax(0)?.to_scalar::<u32>()?;
                assert_eq!(chosen, scores.argmax(0)?.to_scalar::<u32>()?);
                assert_eq!(max_err, 0.);
                let partial = head.md.new_buffer(2 * WINNERS, DType::U32, "trace")?;
                let bounds = head.md.new_buffer(ROWS, DType::F32, "audit-bounds")?;
                let cutoff = head.md.new_buffer(1, DType::F32, "audit-cutoff")?;
                head.project(&x, &partial, Some((&bounds, &cutoff)))?;
                let view = |b: Arc<Buffer>, n: usize| {
                    Tensor::from_storage(
                        Storage::Metal(MetalStorage::new(b, head.md.clone(), n, DType::F32)),
                        n,
                        BackpropOp::none(),
                        false,
                    )
                };
                let bounds = view(bounds, ROWS).to_vec1::<f32>()?;
                let cutoff = view(cutoff, 1).to_vec1::<f32>()?[0];
                let exact = y.to_vec1::<f32>()?;
                assert!(bounds.iter().all(|u| u.is_finite()));
                let min_slack = bounds
                    .iter()
                    .zip(&exact)
                    .map(|(a, b)| a - b)
                    .fold(f32::INFINITY, f32::min);
                let rows = 2 * bounds
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|p| p[0] >= cutoff || p[1] >= cutoff)
                    .count();
                assert!(min_slack >= 0. && cutoff <= exact[chosen as usize]);
                writeln!(
                    csv,
                    "{name},{step},{chosen},{cutoff},{},{min_slack},{rows},{max_err}",
                    exact[chosen as usize]
                )?;
                // The score checks above have synchronized the GPU. Time both
                // projection + selection paths on the very same hidden vector,
                // including the wait for the token. Alternate the order.
                for order in 1..=2 {
                    let old = (step % 2 == 0) == (order == 1);
                    let variant = if old { "blocks" } else { "vocab" };
                    let start = Instant::now();
                    let id = if old {
                        reference
                            .forward(&x)?
                            .squeeze(0)?
                            .argmax(0)?
                            .to_scalar::<u32>()?
                    } else {
                        head.greedy(&x)?
                    };
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(id, chosen);
                    writeln!(timing, "{name},{step},{order},{variant},{ns},{id}")?;
                }
                offset += tokens.len();
                tokens = vec![chosen];
                if chosen == crate::IM_END || chosen == crate::END_TEXT {
                    break;
                }
            }
            model.clear_kv_cache();
            eprintln!("done {name}");
        }
        std::fs::create_dir_all("target")?;
        std::fs::write("target/vocab-scores.csv", csv)?;
        std::fs::write("target/vocab-head.csv", timing)?;
        Ok(())
    }

    use super::*;

    #[test]
    fn roundtrip_q8_planes() -> Result<()> {
        let mut tile = vec![0u8; BLOCKS * 34];
        for (b, block) in tile.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&(0x3800u16 + (b % 1024) as u16).to_le_bytes());
            for (i, x) in block[2..].iter_mut().enumerate() {
                *x = (b * 53 + i * 131) as u8;
            }
        }
        let mut packed = vec![0u8; tile.len()];
        assert!(pack(&mut &tile[1..], &mut packed).is_err());
        pack(&mut tile.as_slice(), &mut packed)?;
        let (scales, data) = packed.split_at(BLOCKS * 2);
        let (high, low) = data.split_at(BLOCKS * 16);
        for (b, block) in tile.as_chunks::<34>().0.iter().enumerate() {
            assert_eq!(&block[..2], &scales[b * 2..b * 2 + 2]);
            for (i, &x) in block[2..].iter().enumerate() {
                let j = b * 16 + (i / 8) * 4 + i % 4;
                let value = if i % 8 < 4 {
                    high[j] & 0xf0 | low[j] & 15
                } else {
                    high[j] << 4 | low[j] >> 4
                };
                assert_eq!(x, value);
            }
        }
        tile[1] = 0x7c;
        assert!(pack(&mut tile.as_slice(), &mut packed).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal, no model files needed"]
    fn greedy_ties_and_tail() -> anyhow::Result<()> {
        let d = crate::metal_device()?;
        let md = d.as_metal_device()?;
        let mut tile = vec![0; BLOCKS * 34];
        let mut data = vec![0; ROWS * (WIDTH / 32) * 34];
        for (index, dst) in data
            .as_chunks_mut::<{ BLOCKS * 34 }>()
            .0
            .iter_mut()
            .enumerate()
        {
            for i in 0..TILE {
                let id = index * TILE + i;
                let row = &mut tile[i * 952..(i + 1) * 952];
                row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                row[2] = if [127, 128, ROWS - 1].contains(&id) {
                    (-1i8) as u8
                } else {
                    (-17i8) as u8
                };
                row[3] = u8::from(id == ROWS - 1);
                row[4] = if id == 0 { 128 } else { 127 };
            }
            pack(&mut tile.as_slice(), dst)?;
        }
        let head = Head {
            md: md.clone(),
            weights: md.new_buffer_with_data(&data)?,
            pipes: super::super::gemv::Kernels::new(md)?.vocab,
        };
        drop(data);
        let input = |a, b, c| {
            let mut xs = vec![0f32; WIDTH + 4];
            xs[4..7].copy_from_slice(&[a, b, c]);
            Tensor::from_vec(xs, WIDTH + 4, &d)?
                .narrow(0, 4, WIDTH)?
                .reshape((1, WIDTH))
        };
        for (x, expected) in [
            (input(0., -0., 0.)?, 0),
            (input(1., 0., 0.)?, 127),
            (input(1., f32::EPSILON, 0.)?, VOCAB - 1),
            (input(0., 0., -1.)?, 0),
        ] {
            assert_eq!(head.greedy(&x)?, expected);
            assert_eq!(head.forward(&x)?.argmax(1)?.to_vec1::<u32>()?, [expected]);
        }
        assert!(head.greedy(&input(f32::NAN, 0., 0.)?).is_err());
        assert!(head.greedy(&input(0., f32::INFINITY, 0.)?).is_err());
        assert!(
            head.greedy(&Tensor::zeros((1, WIDTH - 1), DType::F32, &d)?)
                .is_err()
        );
        Ok(())
    }
}
