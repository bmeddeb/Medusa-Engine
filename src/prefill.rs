//! Multi-token kernels for the packed, fixed-width Metal model.
use super::*;

const _: () = assert!(WIDTH == 896 && FFN == 4864 && DIM == 64 && crate::PREFILL == 128);

#[derive(Clone)]
pub(in crate::qwen2) struct Prompt {
    pub(in crate::qwen2) qkv: ComputePipeline,
    small: ComputePipeline,
    medium: ComputePipeline,
    full: ComputePipeline,
}

impl Prompt {
    pub(super) fn new(
        compile: impl Fn(&'static str) -> anyhow::Result<ComputePipeline>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            qkv: compile("medusa_prompt_qkv")?,
            small: compile("medusa_swiglu16")?,
            medium: compile("medusa_swiglu64")?,
            full: compile("medusa_swiglu128")?,
        })
    }

    pub(in crate::qwen2) fn swiglu(&self, gate_up: &Matrix, x: &Tensor) -> Result<Tensor> {
        let md = x.device().as_metal_device()?;
        let n = x.dim(1)?;
        let w = projection(gate_up)?.packed(2 * FFN, WIDTH, &[Q5_0])?;
        if x.dims() != [1, n, WIDTH]
            || !(2..=crate::PREFILL).contains(&n)
            || w.device().id() != md.id()
        {
            candle_core::bail!("invalid prompt gate input")
        }
        // Match the number of SIMD groups and tokens per tile in prefill.metal.
        let (pipe, tokens, threads) = match n {
            2..=48 | 65..=96 => (&self.small, 16, 32),
            49..=64 => (&self.medium, 64, 64),
            _ => (&self.full, 128, 128),
        };
        let product = md.new_buffer(n * FFN, DType::F32, "medusa-prompt-product")?;
        let cmd = md.command_encoder()?;
        let enc = cmd.as_ref();
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_buffer(0, Some(w.buffer()), 0);
        bind(enc, 1, x, n * WIDTH)?;
        enc.set_output_buffer(2, Some(&product), 0);
        enc.set_bytes(3, &[n as u32]);
        let grid = MTLSize {
            width: n.div_ceil(tokens),
            height: FFN / 16,
            depth: 1,
        };
        enc.dispatch_thread_groups(grid, size(threads));
        Ok(tensor(md, product, (1, n, FFN)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Module;
    use candle_nn::ops;

    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn prompt_swiglu_matches_candle_bits() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let kernels = super::super::super::gemv::Kernels::new(device.as_metal_device()?)?;
        // Different sign planes and low nibbles across adjacent channels.
        let mut bytes = vec![0u8; 2 * FFN * (WIDTH / 32) * 22];
        let mut seed = 173u32;
        for (i, block) in bytes.as_chunks_mut::<22>().0.iter_mut().enumerate() {
            let scale = [0x2200u16, 0x9a06, 0x1425, 0x1b6b][i % 4];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for value in &mut block[2..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *value = (seed >> 24) as u8;
            }
        }
        let matrix = Matrix::Metal(Box::new(kernels.matrix(
            &device,
            Q5_0,
            2 * FFN,
            WIDTH,
            &bytes,
        )?));
        for n in [
            2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 43, 48, 49, 63, 64, 65, 96, 97, 127, 128,
        ] {
            let data = (0..n * WIDTH + 4)
                .map(|i| ((i * 191 % 12347) as f32 - 6173.) / 5301.)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(data, n * WIDTH + 4, &device)?
                .narrow(0, 4, n * WIDTH)?
                .reshape((1, n, WIDTH))?;
            let baseline = ops::swiglu(&matrix.forward(&x)?)?;
            let fused = kernels.pipelines.prompt.swiglu(&matrix, &x)?;
            assert_eq!(fused.dims(), baseline.dims());
            let a = baseline.flatten_all()?.to_vec1::<f32>()?;
            let b = fused.flatten_all()?.to_vec1::<f32>()?;
            for (i, (v, w)) in a.iter().zip(b).enumerate() {
                assert!(v.is_finite());
                assert_eq!(
                    v.to_bits(),
                    w.to_bits(),
                    "{n} tokens, element {i}, {v} vs {w}"
                );
            }
        }
        Ok(())
    }
}
