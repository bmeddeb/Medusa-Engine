// Projection inputs are token-major. SDPA reads head-major FP32 tensors.
// The packed half cache has a separate pitch for space reserved ahead.
kernel void medusa_prompt_qkv(
    device const float4 *qk [[buffer(0)]],
    device const float4 *value [[buffer(1)]],
    device const float4 *qk_bias [[buffer(2)]],
    device const float4 *v_bias [[buffer(3)]],
    device const float4 *co [[buffer(4)]],
    device const float4 *si [[buffer(5)]],
    device float4 *query [[buffer(6)]],
    device half4 *cache [[buffer(7)]],
    device float4 *view [[buffer(8)]],
    constant uint4 &cfg [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {
    const uint cap = cfg.x, prefix = cfg.y, n = cfg.z, total = prefix + n;
    // Eight threads per head each rotate four pairs 32 coordinates apart.
    if (tid < n * 128) {
        const uint token = tid / 128, head = (tid / 8) % 16, j = tid % 8;
        const uint bias = head * 16 + j;
        const uint src = token * 256 + bias;
        const float4 a = qk[src] + qk_bias[bias];
        const float4 b = qk[src + 8] + qk_bias[bias + 8];
        const float4 c = co[token * 8 + j], s = si[token * 8 + j];
        // Preserve Candle's operand order for contraction in rope_f32.
        const float4 x = fma(a, c, -(b * s));
        const float4 y = fma(b, c, a * s);
        if (head < 14) {
            const uint dst = (head * n + token) * 16 + j;
            query[dst] = x;
            query[dst + 8] = y;
        } else {
            const uint pos = prefix + token;
            const uint dst = ((head - 14) * total + pos) * 16 + j;
            const uint slot = ((head - 14) * cap + pos) * 16 + j;
            view[dst] = x;
            view[dst + 8] = y;
            cache[slot] = half4(x);
            cache[slot + 8] = half4(y);
        }
        return;
    }

    // Only the old prefix is read from half storage. All fresh K/V values
    // go to the current attention pass at their original FP32 precision.
    const uint i = tid - n * 128;
    if (i < prefix * 64) {
        const uint token = i / 64, head = (i / 16) % 4, j = i % 16;
        view[(head * total + token) * 16 + j] =
            float4(cache[(head * cap + token) * 16 + j]);
        return;
    }
    const uint v = i - prefix * 64;
    if (v >= n * 32) return;
    const uint pos = prefix + v / 32, head = 2 + (v / 16) % 2, j = v % 16;
    const float4 x = value[v] + v_bias[v % 32];
    view[(head * total + pos) * 16 + j] = x;
    cache[(head * cap + pos) * 16 + j] = half4(x);
}
