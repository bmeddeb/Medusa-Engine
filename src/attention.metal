#include <metal_simdgroup_matrix>

// Append the two K and two V heads in one dispatch. The destination pitch
// is the allocated capacity. The source pitch is just this prompt chunk.
kernel void medusa_write_kv(
    device const float4 *keys [[buffer(0)]],
    device const float4 *values [[buffer(1)]],
    device float4 *cache [[buffer(2)]],
    constant uint4 &cfg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint stride = cfg.z * 16;
    const uint head = tid / stride;
    const uint dst = (head * cfg.x + cfg.y) * 16 + tid % stride;
    cache[dst] = head < 2 ? keys[tid] : values[tid - 2 * stride];
}

using Tile = simdgroup_matrix<float, 8, 8>;

// One SIMD group serves seven queries over every 32nd tile of one KV head.
// Row 7 duplicates the last query for the 8x8 multiply and is never written.
// Each lane owns two adjacent columns. XOR 1 and 8 span the other lanes
// of that row in Apple's 32-lane FP32 matrix layout.
template<typename T>
kernel void medusa_part_impl(
    device const float *query [[buffer(0)]],
    device const T *cache [[buffer(1)]],
    device float2 *parts [[buffer(2)]],
    constant uint2 &cfg [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tid / 1024, shard = (tid / 32) % 32;
    const uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    const uint col = ((lane & 8) >> 1) + 2 * (lane & 1);
    const uint q = head * 7 + min(row, 6u);
    device const T *k = cache + head * cfg.x * 64;
    device const T *v = k + cfg.x * 128;

    Tile queries[8], acc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint j = q * 64 + i * 8 + col;
        queries[i].thread_elements()[0] = query[j] * 0.125f;
        queries[i].thread_elements()[1] = query[j+1] * 0.125f;
        acc[i] = Tile(0);
    }
    // For short half caches a split can have no keys. It contributes
    // a zero denominator and numerator when the 32 splits are merged.
    float peak = -FLT_MAX, sum = 0;
    for (uint t = shard * 8; t < cfg.y; t += 256) {
        Tile scores(0);
        const bool full = t + 8 <= cfg.y;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            Tile keys;
            if (full && sizeof(T) == sizeof(float)) {
                simdgroup_matrix<T, 8, 8> packed;
                simdgroup_load(packed, k + t * 64 + i * 8, 64, 0, true);
                keys.thread_elements()[0] = float(packed.thread_elements()[0]);
                keys.thread_elements()[1] = float(packed.thread_elements()[1]);
            } else {
                // For FP16, loading two elements per lane and widening
                // directly beat simdgroup_load. The clamp handles tails
                // in either format. Missing columns are masked below.
                const uint j = i * 8 + row;
                keys.thread_elements()[0] = k[min(t + col, cfg.y - 1) * 64 + j];
                keys.thread_elements()[1] = k[min(t + col + 1, cfg.y - 1) * 64 + j];
            }
            simdgroup_multiply_accumulate(scores, queries[i], keys, scores);
        }

        // Online softmax. Rescale the numerator and denominator together.
        float a = t + col < cfg.y ? scores.thread_elements()[0] : -FLT_MAX;
        float b = t + col + 1 < cfg.y ? scores.thread_elements()[1] : -FLT_MAX;
        float high = max(peak, max(a, b));
        high = max(high, simd_shuffle_xor(high, 1));
        high = max(high, simd_shuffle_xor(high, 8));
        const float scale = fast::exp(peak - high);
        peak = high;
        a = fast::exp(a - high);
        b = fast::exp(b - high);
        scores.thread_elements()[0] = a;
        scores.thread_elements()[1] = b;
        sum = sum * scale + (a + b);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            Tile values;
            if (full && sizeof(T) == sizeof(float)) {
                simdgroup_matrix<T, 8, 8> packed;
                simdgroup_load(packed, v + t * 64 + i * 8, 64);
                values.thread_elements()[0] = float(packed.thread_elements()[0]);
                values.thread_elements()[1] = float(packed.thread_elements()[1]);
            } else {
                const uint j = min(t + row, cfg.y - 1) * 64 + i * 8 + col;
                values.thread_elements()[0] = v[j];
                values.thread_elements()[1] = v[j+1];
            }
            acc[i].thread_elements()[0] *= scale;
            acc[i].thread_elements()[1] *= scale;
            simdgroup_multiply_accumulate(acc[i], scores, values, acc[i]);
        }
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (row < 7) {
        const uint base = (q * 32 + shard) * 33;
        if (col == 0) parts[base + 32] = float2(peak, sum);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            parts[base + i * 4 + col / 2] =
                float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
        }
    }
}

template [[host_name("medusa_part")]] kernel void medusa_part_impl<float>(
    device const float*,
    device const float*,
    device float2*,
    constant uint2&, uint, uint);
#ifdef MEDUSA_KV16
template [[host_name("medusa_part16")]] kernel void medusa_part_impl<half>(
    device const float*,
    device const half*,
    device float2*,
    constant uint2&, uint, uint);
#endif

// Each lane owns one split. A SIMD group merges two output coordinates.
kernel void medusa_merge(
    device const float2 *parts [[buffer(0)]],
    device float2 *context [[buffer(1)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tid / 32;
    const uint base = (pair / 32 * 32 + lane) * 33;
    const float2 stats = parts[base + 32];
    const float w = fast::exp(stats.x - simd_max(stats.x));
    const float2 v = w * parts[base + pair % 32];
    const float2 y = float2(simd_sum(v.x), simd_sum(v.y)) / simd_sum(stats.y * w);
    if (lane == 0) context[pair] = y;
}
