//! Single-vector Metal kernels for the verified model's packed projections.
#[cfg(feature = "metal-kquants")]
use super::FFN;
use super::WIDTH;
use anyhow::Context;
use candle_core::{
    CpuStorage, CustomOp1, DType, Device, Layout, MetalDevice, MetalStorage, Module, Result, Shape,
    Tensor,
    backend::BackendStorage,
    quantized::{GgmlDType, QStorage, metal::QMetalStorage},
};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2::rc::Retained;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLComputePipelineState, MTLDevice, MTLLibrary, MTLLibraryError, MTLLibraryErrorDomain, MTLSize,
};

// Candle's shader wrappers stringify NSError, losing the domain and code.
// Preserve the native error and mark only known shader or capability failures.
fn shader_error(error: Retained<NSError>) -> anyhow::Error {
    let domain = error.domain();
    let code = error.code();
    let error = anyhow::Error::new(error);
    // SAFETY: Metal exports this immutable NSString for the process lifetime.
    if domain.isEqualToString(unsafe { MTLLibraryErrorDomain })
        && matches!(
            MTLLibraryError(code as usize),
            MTLLibraryError::Unsupported
                | MTLLibraryError::CompileFailure
                | MTLLibraryError::FunctionNotFound
        )
    {
        return error.context(crate::MetalInitError::Pipeline);
    }
    // MTLDeviceErrorNotSupported (MTLDevice.h, macOS 26.4). Avoid linking
    // the newer domain symbol on older systems. objc2-metal 0.3.2 omits it.
    if code == 1 && domain.isEqualToString(&NSString::from_str("MTLDeviceErrorDomain")) {
        return error.context(crate::MetalInitError::UnsupportedDevice);
    }
    error
}

pub(super) struct Kernels {
    q5: ComputePipeline,
    q8: ComputePipeline,
    #[cfg(feature = "metal-kquants")]
    q4k: ComputePipeline,
    #[cfg(feature = "metal-kquants")]
    q6k: ComputePipeline,
    #[cfg(feature = "metal-blocks")]
    pub(super) pipelines: super::blocks::Pipelines,
    #[cfg(feature = "metal-vocab")]
    pub(super) vocab: super::vocab::Pipelines,
}

impl Kernels {
    pub(super) fn new(md: &MetalDevice) -> anyhow::Result<Self> {
        #[cfg(feature = "metal-blocks")]
        let source = concat!(
            include_str!("gemv.metal"),
            "\n",
            include_str!("down.metal"),
            "\n",
            include_str!("blocks.metal")
        );
        #[cfg(all(feature = "metal-kquants", not(feature = "metal-blocks")))]
        let source = concat!(include_str!("gemv.metal"), "\n", include_str!("down.metal"));
        #[cfg(not(feature = "metal-kquants"))]
        let source = include_str!("gemv.metal");
        #[cfg(feature = "metal-vocab")]
        let source = &format!("{source}\n{}", include_str!("vocab.metal"));
        #[cfg(feature = "metal-attention")]
        let source = &format!("{source}\n{}", include_str!("attention.metal"));
        #[cfg(feature = "metal-kv16")]
        let source = &format!(
            "#define MEDUSA_KV16 1\n{source}\n{}",
            include_str!("kv16.metal")
        );
        #[cfg(feature = "metal-prefill")]
        let source = &format!(
            "{source}\n{}\n{}",
            include_str!("prefill.metal"),
            include_str!("prompt_qkv.metal")
        );
        Self::compile(md, source)
    }

    fn compile(md: &MetalDevice, source: &str) -> anyhow::Result<Self> {
        let device = md.device().as_ref();
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            .map_err(shader_error)?;
        let compile = |name: &'static str| -> anyhow::Result<ComputePipeline> {
            let f = library
                .newFunctionWithName(&NSString::from_str(name))
                .with_context(|| format!("missing Metal function {name}"))
                .context(crate::MetalInitError::Pipeline)?;
            let pipe = device
                .newComputePipelineStateWithFunction_error(&f)
                .map(ComputePipeline::new)
                .map_err(shader_error)
                .with_context(|| format!("creating Metal pipeline for {name}"))?;
            if pipe.as_ref().threadExecutionWidth() != 32
                || pipe.max_total_threads_per_threadgroup() < 128
            {
                return Err(anyhow::anyhow!(
                    "unsupported Metal thread limits for {name}"
                ))
                .context(crate::MetalInitError::UnsupportedDevice);
            }
            Ok(pipe)
        };
        Ok(Self {
            q5: compile("medusa_q5_0")?,
            q8: compile("medusa_q8_0")?,
            #[cfg(feature = "metal-kquants")]
            q4k: compile("medusa_q4k")?,
            #[cfg(feature = "metal-kquants")]
            q6k: compile("medusa_q6k")?,
            #[cfg(feature = "metal-blocks")]
            pipelines: super::blocks::Pipelines::new(compile)?,
            #[cfg(feature = "metal-vocab")]
            vocab: super::vocab::Pipelines::new(compile)?,
        })
    }

    pub(super) fn matrix(
        &self,
        device: &Device,
        dtype: GgmlDType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
    ) -> Result<MatVec> {
        // Each pipeline requires a full tile. No shader rounds up its row count.
        let (pipe, per_group, threads) = match (dtype, cols) {
            (GgmlDType::Q5_0, WIDTH) => (&self.q5, 8, 128),
            (GgmlDType::Q8_0, WIDTH) => (&self.q8, 16, 128),
            #[cfg(feature = "metal-kquants")]
            (GgmlDType::Q4K, FFN) if rows == WIDTH => (&self.q4k, 4, 64),
            #[cfg(feature = "metal-kquants")]
            (GgmlDType::Q6K, FFN) if rows == WIDTH => (&self.q6k, 2, 64),
            _ => candle_core::bail!("unsupported GEMV type {dtype:?}"),
        };
        if rows == 0
            || !rows.is_multiple_of(per_group)
            || bytes.len() != rows * (cols / dtype.block_size()) * dtype.type_size()
        {
            candle_core::bail!("invalid {dtype:?} GEMV matrix")
        }
        let QStorage::Metal(weights) = QStorage::from_data(bytes.into(), device, dtype)? else {
            candle_core::bail!("expected Metal storage")
        };
        Ok(MatVec {
            weights,
            pipe: pipe.clone(),
            rows,
            cols,
            threads,
            groups: rows / per_group,
        })
    }
}

pub(super) struct MatVec {
    weights: QMetalStorage,
    pipe: ComputePipeline,
    rows: usize,
    cols: usize,
    threads: usize,
    groups: usize,
}

impl Module for MatVec {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Candle 0.11.1 builds a zero-offset layout for its matrix-matrix
        // path. Materialize only sliced multi-token inputs before handing off.
        if x.elem_count() > self.cols && x.layout().start_offset() != 0 {
            return x.force_contiguous()?.apply_op1_no_bwd(self);
        }
        x.apply_op1_no_bwd(self)
    }
}

impl CustomOp1 for MatVec {
    fn name(&self) -> &'static str {
        "medusa-gemv"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal storage required")
    }

    fn metal_fwd(&self, x: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        self.dispatch(x, l, None)
    }
}

#[cfg(feature = "metal-kquants")]
impl candle_core::CustomOp2 for MatVec {
    fn name(&self) -> &'static str {
        "medusa-down-residual"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal storage required")
    }
    fn metal_fwd(
        &self,
        x: &MetalStorage,
        l: &Layout,
        r: &MetalStorage,
        rl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if self.cols != FFN
            || l.dims() != [1, 1, FFN]
            || !l.start_offset().is_multiple_of(4)
            || r.dtype() != DType::F32
            || r.device().id() != x.device().id()
            || !rl.is_contiguous()
            || rl.dims() != [1, 1, WIDTH]
        {
            candle_core::bail!("invalid down projection or residual")
        }
        self.dispatch(x, l, Some((r, rl)))
    }
}

impl MatVec {
    #[cfg(feature = "metal-blocks")]
    pub(super) fn packed(
        &self,
        rows: usize,
        cols: usize,
        dtypes: &[GgmlDType],
    ) -> Result<&QMetalStorage> {
        if self.rows != rows || self.cols != cols || !dtypes.contains(&self.weights.dtype()) {
            candle_core::bail!("invalid packed block projection")
        }
        Ok(&self.weights)
    }

    pub(super) fn encode(
        &self,
        x: (&Buffer, usize),
        out: &Buffer,
        residual: Option<(&Buffer, usize)>,
    ) -> Result<()> {
        let cmd = self.weights.device().command_encoder()?;
        let enc = cmd.as_ref();
        enc.set_compute_pipeline_state(&self.pipe);
        enc.set_input_buffer(0, Some(self.weights.buffer()), 0);
        enc.set_input_buffer(1, Some(x.0), x.1);
        enc.set_output_buffer(2, Some(out), 0);
        if let Some((r, offset)) = residual {
            enc.set_input_buffer(3, Some(r), offset);
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatch_thread_groups(size(self.groups), size(self.threads));
        Ok(())
    }

    fn dispatch(
        &self,
        x: &MetalStorage,
        l: &Layout,
        residual: Option<(&MetalStorage, &Layout)>,
    ) -> Result<(MetalStorage, Shape)> {
        let md = x.device();
        if x.dtype() != DType::F32
            || self.weights.device().id() != md.id()
            || !l.is_contiguous()
            || l.shape().elem_count() == 0
            || !matches!(l.dims(), [1, _] | [1, _, _])
            || l.dims().last() != Some(&self.cols)
        {
            candle_core::bail!("incompatible Metal GEMV input")
        }
        // Share one packed allocation with Candle's multi-token prefill kernel.
        if l.shape().elem_count() != self.cols
            || !l.start_offset().is_multiple_of(4)
            || (self.cols != WIDTH && residual.is_none())
        {
            return self.weights.fwd(&(self.rows, self.cols).into(), x, l);
        }
        let out = md.new_buffer(self.rows, DType::F32, "medusa-gemv")?;
        self.encode(
            (x.buffer(), 4 * l.start_offset()),
            &out,
            residual.map(|(r, rl)| (r.buffer(), 4 * rl.start_offset())),
        )?;
        let mut shape = l.dims().to_vec();
        *shape.last_mut().unwrap() = self.rows;
        Ok((
            MetalStorage::new(out, md.clone(), self.rows, DType::F32),
            shape.into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{QMatMul, ggml_file::qtensor_from_ggml};

    #[test]
    fn only_known_shader_errors_allow_fallback() {
        use crate::MetalInitError::{Pipeline, UnsupportedDevice};
        for (domain, code, expected) in [
            ("MTLLibraryErrorDomain", 1, Some(Pipeline)),
            ("MTLLibraryErrorDomain", 3, Some(Pipeline)),
            ("MTLLibraryErrorDomain", 5, Some(Pipeline)),
            ("MTLDeviceErrorDomain", 1, Some(UnsupportedDevice)),
            ("MTLLibraryErrorDomain", 2, None), // internal
            ("MTLLibraryErrorDomain", 4, None), // warning
            ("MTLLibraryErrorDomain", 6, None), // file missing
            ("MTLLibraryErrorDomain", -1, None),
            ("MTLDeviceErrorDomain", 3, None),
            ("NSPOSIXErrorDomain", 12, None), // ENOMEM
            ("MTLCommandBufferErrorDomain", 3, None),
        ] {
            let error = shader_error(NSError::new(code, &NSString::from_str(domain)));
            assert_eq!(error.downcast_ref(), expected.as_ref(), "{domain} {code}");
            assert!(error.is::<Retained<NSError>>());
        }
    }

    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn bad_shader_and_missing_symbol_are_pipeline_errors() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let md = device.as_metal_device()?;
        for (source, native) in [
            ("#error invalid shader fixture\n", true),
            (
                "kernel void unrelated(device float *x [[buffer(0)]]) { x[0] = 0; }",
                false,
            ),
        ] {
            let error = Kernels::compile(md, source)
                .err()
                .expect("invalid shader accepted");
            assert_eq!(
                error.downcast_ref(),
                Some(&crate::MetalInitError::Pipeline),
                "{error:#}"
            );
            assert_eq!(error.is::<Retained<NSError>>(), native, "{error:#}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn packed_blocks_match_candle() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let kernels = Kernels::new(device.as_metal_device()?)?;
        let input = Tensor::from_vec(
            (0..1796)
                .map(|i| ((i * 137 % 503) as f32 - 251.) / 256.)
                .collect(),
            1796,
            &device,
        )?;
        for dtype in [GgmlDType::Q5_0, GgmlDType::Q8_0] {
            // Supply changing sign bits, nibbles, scales and blocks across rows.
            let mut raw = vec![0; 128 * 28 * dtype.type_size()];
            for (i, block) in raw.chunks_exact_mut(dtype.type_size()).enumerate() {
                let scale = [0x2400u16, 0xa800, 0x2000, 0x0000][i % 4];
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (i * 73 + j * 131 + i * j) as u8;
                }
            }
            assert!(kernels.matrix(&device, dtype, 127, WIDTH, &raw).is_err());
            assert!(
                kernels
                    .matrix(&device, dtype, 128, WIDTH, &raw[1..])
                    .is_err()
            );
            let op = kernels.matrix(&device, dtype, 128, WIDTH, &raw)?;
            let stock =
                QMatMul::from_qtensor(qtensor_from_ggml(dtype, &raw, vec![128, 896], &device)?)?;
            // Aligned offsets take the vector kernel. Unaligned input and
            // multiple tokens exercise the stock path on the same buffer.
            for (offset, n) in [(0, 1), (4, 1), (1, 1), (0, 2), (4, 2)] {
                let x = input.narrow(0, offset, 896 * n)?.reshape((1, n, 896))?;
                let y = op.forward(&x)?;
                assert_eq!(y.dims(), &[1, n, 128]);
                let diff = (y - stock.forward(&x.force_contiguous()?)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                eprintln!("{dtype:?} offset {offset} length {n} max error {diff}");
                assert!(diff < 1e-4);
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal-kquants")]
    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn down_projections_match_candle() -> anyhow::Result<()> {
        let device = crate::metal_device()?;
        let kernels = Kernels::new(device.as_metal_device()?)?;
        let values = |n: usize| {
            Tensor::from_vec(
                (0..n)
                    .map(|i| ((i * 137 % 503) as f32 - 251.) / 256.)
                    .collect(),
                n,
                &device,
            )
        };
        let residual = values(WIDTH + 1)?
            .narrow(0, 1, WIDTH)?
            .reshape((1, 1, WIDTH))?;
        let input = values(2 * FFN + 4)?;
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K] {
            let mut raw = vec![0; WIDTH * (FFN / dtype.block_size()) * dtype.type_size()];
            for (i, block) in raw.chunks_exact_mut(dtype.type_size()).enumerate() {
                // Exercise high scale and minimum bits, signed scales and both bit planes.
                for (j, b) in block.iter_mut().enumerate() {
                    *b = (i * 73 + j * 131 + i * j + (i >> 8)) as u8;
                }
                if dtype == GgmlDType::Q4K {
                    block[..2].copy_from_slice(&0x1000u16.to_le_bytes());
                    block[2..4].copy_from_slice(&0x1c00u16.to_le_bytes());
                } else {
                    let scale = [0x0c00u16, 0x8800, 0x0000][i % 3];
                    block[208..].copy_from_slice(&scale.to_le_bytes());
                }
            }
            assert!(
                kernels
                    .matrix(&device, dtype, WIDTH, FFN, &raw[1..])
                    .is_err()
            );
            assert!(kernels.matrix(&device, dtype, WIDTH, WIDTH, &raw).is_err());
            assert!(
                kernels
                    .matrix(&device, dtype, WIDTH - 1, FFN, &raw)
                    .is_err()
            );
            let op = kernels.matrix(&device, dtype, WIDTH, FFN, &raw)?;
            let stock =
                QMatMul::from_qtensor(qtensor_from_ggml(dtype, &raw, vec![WIDTH, FFN], &device)?)?;
            let compare = |x: &Tensor| -> Result<()> {
                let actual = x.apply_op2_no_bwd(&residual, &op)?;
                let expected = (&residual + stock.forward(&x.force_contiguous()?)?)?;
                assert_eq!(actual.dims(), &[1, 1, WIDTH]);
                let diff = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(diff < 1e-4, "{dtype:?} max error {diff}");
                Ok(())
            };
            compare(&input.narrow(0, 4, FFN)?.reshape((1, 1, FFN))?)?;
            // Probe scale transitions, block boundaries and the final odd block.
            for col in [0, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 4608, 4863] {
                let mut basis = vec![0f32; FFN];
                basis[col] = 1.;
                compare(&Tensor::from_vec(basis, (1, 1, FFN), &device)?)?;
            }
            for (offset, n) in [(1, 1), (0, 2), (4, 2)] {
                let x = input.narrow(0, offset, FFN * n)?.reshape((1, n, FFN))?;
                assert!(x.apply_op2_no_bwd(&residual, &op).is_err());
                let diff = (op.forward(&x)? - stock.forward(&x.force_contiguous()?)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert_eq!(diff, 0.);
            }
        }
        Ok(())
    }
}
