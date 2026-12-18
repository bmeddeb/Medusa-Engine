// A single temporary FP32 view lets Candle run its fused prompt kernel
// with FP32 queries. Keep the current chunk at its original precision.
// Only values crossing chunk or decode boundaries are rounded to half.
kernel void medusa_prefill16(
    device const float4 *keys [[buffer(0)]],
    device const float4 *values [[buffer(1)]],
    device half4 *cache [[buffer(2)]],
    device float4 *view [[buffer(3)]],
    constant uint4 &cfg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint stride = (cfg.y + cfg.z) * 16;
    const uint head = tid / stride;
    const uint col = tid % stride;
    const uint addr = head * cfg.x * 16 + col;
    if (col < cfg.y * 16) {
        view[tid] = float4(cache[addr]);
    } else {
        const uint src = (head % 2) * cfg.z * 16 + col - cfg.y * 16;
        const float4 x = head < 2 ? keys[src] : values[src];
        cache[addr] = half4(x);
        view[tid] = x;
    }
}
