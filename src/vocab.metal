// Each 128-row tile consists of 3584 FP16 scales and two nibble planes.
// Each uint packs (q[0],q[4]), ..., (q[3],q[7]) for an 8-element fragment.
inline float2 vocab_dot(device const uchar *weights, device const float4 *input,
                        uint row, uint lane) {
    device const uchar *tile = weights + (row / 128) * 121856;
    device const half *scales = (device const half *)tile;
    device const uint *data = (device const uint *)(tile + 7168);
    const uint start = row % 128 * 28;
    float sums[2] = {};
    #pragma unroll
    for (uint i = lane; i < 112; i += 32) {
        const float4 lo = input[2*i], hi = input[2*i+1];
        #pragma unroll
        for (uint r = 0; r < 2; ++r) {
            const uint b = start + r * 28 + i / 4;
            const uint p = b * 4 + i % 4;
            const uint high = data[p], low = data[p + 14336];
            const char4 a = as_type<char4>((high & 0xf0f0f0f0u) | (low & 0x0f0f0f0fu));
            const char4 c = as_type<char4>(((high << 4) & 0xf0f0f0f0u) | ((low >> 4) & 0x0f0f0f0fu));
            float partial = 0;
            for (uint j = 0; j < 4; ++j) partial += lo[j] * float(a[j]);
            for (uint j = 0; j < 4; ++j) partial += hi[j] * float(c[j]);
            sums[r] += partial * float(scales[b]);
        }
    }
    return float2(simd_sum(sums[0]), simd_sum(sums[1]));
}

// An unsigned ordering key makes ties deterministic (including signed zero).
// Nonfinite scores propagate an invalid token instead of being sampled.
inline uint2 vocab_pair(float score, uint id) {
    uint bits = as_type<uint>(score);
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return uint2(~0u);
    if (magnitude == 0) bits = 0;
    return uint2(bits ^ ((bits >> 31) ? ~0u : 0x80000000u), id);
}

inline uint2 vocab_best(uint2 a, uint2 b) {
    return (a.x > b.x || (a.x == b.x && a.y < b.y)) ? a : b;
}

inline uint2 vocab_reduce(uint2 v) {
    const uint key = simd_max(v.x);
    return uint2(key, simd_min(v.x == key ? v.y : ~0u));
}

// A weight byte is h + l, where h is the signed high nibble times 16
// and l is in [0,15]. With activation x and scale d, its contribution is
// at most (h + 7.5)*x*d + 7.5*abs(x*d). Allow an extra 1/8 quantization
// unit for FP32 rounding in both reductions, plus a floor for tiny sums.
kernel void medusa_bounds(
    device const uchar *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float4 *bounds [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (tid / 32) * 4;
    device const uchar *tile = weights + (row / 128) * 121856;
    device const half *scales = (device const half *)tile;
    device const uint *data = (device const uint *)(tile + 7168);
    const uint start = row % 128 * 28;
    float sums[4] = {};
    #pragma unroll
    for (uint i = lane; i < 112; i += 32) {
        const float4 lo = input[2*i], hi = input[2*i+1];
        const float center = 7.5f * dot(lo + hi, float4(1));
        const float radius = 7.625f * dot(abs(lo) + abs(hi), float4(1));
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint b = start + r * 28 + i / 4;
            const uint h = data[b * 4 + i % 4];
            const float scale = float(scales[b]);
            const float4 a = float4(as_type<char4>(h & 0xf0f0f0f0u));
            const float4 c = float4(as_type<char4>((h << 4) & 0xf0f0f0f0u));
            sums[r] += (dot(lo, a) + dot(hi, c) + center) * scale + radius * abs(scale);
        }
    }
    const float4 u = float4(simd_sum(sums[0]), simd_sum(sums[1]),
                            simd_sum(sums[2]), simd_sum(sums[3]));
    if (lane == 0) bounds[row / 4] = u + 1.e-20f;
}

// The exact score of ANY row is a lower bound on the best score. Choose
// the pair with the highest upper bound to make the cutoff selective.
kernel void medusa_cutoff(
    device const uchar *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device const float2 *bounds [[buffer(2)]],
    device float *cutoff [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 shared[16];
    uint2 v(0);
    for (uint i = tid; i < 75968; i += 512) {
        const float2 pair = bounds[i];
        v = vocab_best(v, vocab_pair(max(pair.x, pair.y), 2*i));
    }
    // Bound the inputs well below FP32 overflow, even at the largest
    // finite half scale. Reject infinities and NaNs using their bit pattern.
    if (tid < 224 && any((as_type<uint4>(input[tid]) & 0x7fffffffu) > 0x4f800000u))
        v = uint2(~0u);
    v = vocab_reduce(v);
    if (lane == 0) shared[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const uint row = vocab_reduce(tid < 16 ? shared[tid] : uint2(0)).y;
        if (row >= 151936) {
            if (tid == 0) cutoff[0] = FLT_MAX;
            return;
        }
        const float2 seed = vocab_dot(weights, input, row, lane);
        if (tid == 0) cutoff[0] = max(seed.x, seed.y);
    }
}

// A SIMD group screens 32 pairs. Every surviving pair uses the full Q8_0
// dot product. Keep equality so the lowest token ID wins a tie.
kernel void medusa_refine(
    device const uchar *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device const float2 *bounds [[buffer(2)]],
    device const float *cutoff [[buffer(3)]],
    device uint2 *partial [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = tid / 32;
    const bool keep = any(bounds[tid] >= float2(cutoff[0]));
    uint mask = simd_sum(keep ? (1u << lane) : 0u);
    uint2 v(0);
    while (mask) {
        const uint row = slot * 64 + 2 * ctz(mask);
        const float2 f = vocab_dot(weights, input, row, lane);
        v = vocab_best(v, vocab_best(vocab_pair(f.x, row), vocab_pair(f.y, row + 1)));
        mask &= mask - 1;
    }
    if (lane == 0) partial[slot] = cutoff[0] == FLT_MAX ? uint2(~0u) : v;
}

kernel void medusa_select(
    device const uint2 *partial [[buffer(0)]],
    device uint *answer [[buffer(1)]],
    constant uint &count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 shared[16];
    uint2 winner(0);
    for (uint i = tid; i < count; i += 512) winner = vocab_best(winner, partial[i]);
    winner = vocab_reduce(winner);
    if (lane == 0) shared[tid / 32] = winner;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        winner = vocab_reduce(tid < 16 ? shared[tid] : uint2(0));
        if (tid == 0) answer[0] = winner.x == 0 ? ~0u : winner.y;
    }
}

// Full-vocabulary validation uses the same weight buffer and dot products.
kernel void medusa_logits(
    device const uchar *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float2 *scores [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint i = tid / 32;
    const float2 v = vocab_dot(weights, input, i * 2, lane);
    if (lane == 0) scores[i] = v;
}
