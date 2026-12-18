use super::*;

const QK: usize = WIDTH + KV;

#[allow(clippy::too_many_arguments)]
pub(in crate::qwen2) fn prepare(
    cache: &mut Cache,
    pipe: &ComputePipeline,
    qk: &Tensor,
    value: &Tensor,
    qk_bias: &Tensor,
    v_bias: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let md = qk.device().as_metal_device()?;
    let n = qk.dim(1)?;
    if !cache.half
        || !(2..=crate::PREFILL).contains(&n)
        || qk.dims() != [1, n, QK]
        || value.dims() != [1, n, KV]
        || qk_bias.dims() != [QK]
        || v_bias.dims() != [KV]
        || cos.dims() != [n, DIM / 2]
        || sin.dims() != cos.dims()
    {
        candle_core::bail!("invalid prompt QKV layout")
    }
    for t in [value, qk_bias, v_bias, cos, sin] {
        if t.device().as_metal_device()?.id() != md.id() {
            candle_core::bail!("inconsistent prompt QKV devices")
        }
    }

    let data = cache.reserve(md, n)?;
    let prefix = cache.len;
    let total = prefix + n;
    let query = md.new_buffer(n * WIDTH, DType::F32, "medusa-prompt-query")?;
    let view = md.new_buffer(total * 2 * KV, DType::F32, "medusa-prompt-kv")?;
    {
        let cmd = md.command_encoder()?;
        let enc = cmd.as_ref();
        enc.set_compute_pipeline_state(pipe);
        bind(enc, 0, qk, n * QK)?;
        bind(enc, 1, value, n * KV)?;
        bind(enc, 2, qk_bias, QK)?;
        bind(enc, 3, v_bias, KV)?;
        bind(enc, 4, cos, n * DIM / 2)?;
        bind(enc, 5, sin, n * DIM / 2)?;
        enc.set_output_buffer(6, Some(&query), 0);
        enc.set_output_buffer(7, Some(&data), 0);
        enc.set_output_buffer(8, Some(&view), 0);
        enc.set_bytes(9, &[cache.capacity as u32, prefix as u32, n as u32, 0]);
        // Per fresh token, 128 threads rotate QK and 32 write V. Each
        // previous token contributes four heads of 16 half4 vectors.
        let threads = n * 160 + prefix * 64;
        enc.dispatch_thread_groups(size(threads.div_ceil(128)), size(128));
    }
    cache.len = total;
    let q = tensor(md, query, (1, HEADS, n, DIM));
    let kv = tensor(md, view, (2, KV_HEADS, total, DIM));
    Ok((q, kv.narrow(0, 0, 1)?, kv.narrow(0, 1, 1)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::rotary_emb::rope;

    fn exact(label: &str, got: &Tensor, expected: &Tensor) -> Result<()> {
        assert_eq!(got.dims(), expected.dims());
        let a = got.flatten_all()?.to_vec1::<f32>()?;
        let b = expected.flatten_all()?.to_vec1::<f32>()?;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}] got {x}, wanted {y}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device, no model files needed"]
    fn prompt_qkv_matches_candle_bits() -> Result<()> {
        let device = Device::new_metal(0)?;
        let md = device.as_metal_device()?;
        let pipelines = super::super::super::gemv::Kernels::new(md)?.pipelines;
        let mut cache = Cache::compressed(&pipelines);
        let mut control = Cache::compressed(&pipelines);
        // Include nonzero buffer offsets and non-dyadic inputs to expose
        // rounding changes in the rotation, including FMA contraction order.
        let input = |count: usize, seed: usize| {
            let data = (0..count + 4)
                .map(|i| (((i + seed) * 173 % 2039) as f32 - 1019.) / 333.)
                .collect::<Vec<_>>();
            Tensor::from_vec(data, count + 4, &device)?.narrow(0, 4, count)
        };
        let qb = input(QK, 3)?;
        let vb = input(KV, 19)?;
        let angles = input(512 * DIM / 2, 73)?.reshape((512, DIM / 2))?;
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        // Reach a 128-token boundary, fill the first allocation, then grow.
        for n in [2, 3, 31, 33, 59, 128, 127, 7] {
            let start = cache.len();
            let qk = input(n * QK, start + 103)?.reshape((1, n, QK))?;
            let v = input(n * KV, start + 193)?.reshape((1, n, KV))?;
            let c = cos.narrow(0, start, n)?;
            let s = sin.narrow(0, start, n)?;
            let (query, keys, values) =
                prepare(&mut cache, &pipelines.prompt.qkv, &qk, &v, &qb, &vb, &c, &s)?;
            let format = |x: &Tensor, bias: &Tensor, heads: usize| {
                x.broadcast_add(bias)?
                    .reshape((1, n, heads, DIM))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            let rotated = rope(&format(&qk, &qb, HEADS + KV_HEADS)?, &c, &s)?;
            let k = rotated.narrow(1, HEADS, KV_HEADS)?;
            let v = format(&v, &vb, KV_HEADS)?;
            let (want_k, want_v) = control.append(&k, &v)?;
            assert_eq!(cache.len(), start + n);
            exact("query", &query, &rotated.narrow(1, 0, HEADS)?)?;
            exact("keys", &keys, &want_k)?;
            exact("values", &values, &want_v)?;
        }
        // Widen the last written chunk as a prefix too, checking its stored bits.
        let tail = Tensor::zeros((1, KV_HEADS, 1, DIM), DType::F32, &device)?;
        let (k, v) = cache.append(&tail, &tail)?;
        let (want_k, want_v) = control.append(&tail, &tail)?;
        exact("stored keys", &k, &want_k)?;
        exact("stored values", &v, &want_v)
    }
}
