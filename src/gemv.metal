#include <metal_stdlib>
using namespace metal;

// The verified model uses 896 input columns (28 blocks of 32 values).
// One SIMD group covers two Q5_0 rows or four Q8_0 rows. The caller
// dispatches exactly four SIMD groups per threadgroup with no tail rows.
struct Q8 {
    half d;
    char qs[32];
};
static_assert(sizeof(Q8) == 34, "Q8_0 block size");

inline float4 medusa_dot_q8(device const Q8 *weights, device const float4 *input, uint row, uint lane) {
    float sums[4] = {};
    // Keep the original eight-element dot product and scaling order.
    #pragma unroll
    for (uint i = lane; i < 112; i += 32) {
        const float4 lo = input[2*i];
        const float4 hi = input[2*i+1];
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            device const Q8 &block = weights[(row+r)*28 + i/4];
            // GGUF only guarantees two-byte alignment for these blocks.
            device const packed_char4 *qs = (device const packed_char4 *)block.qs;
            char4 a = qs[(i%4)*2];
            char4 b = qs[(i%4)*2+1];
            float partial = 0;
            for (uint j = 0; j < 4; ++j) partial += lo[j]*float(a[j]);
            for (uint j = 0; j < 4; ++j) partial += hi[j]*float(b[j]);
            sums[r] += partial * float(block.d);
        }
    }
    return float4(simd_sum(sums[0]), simd_sum(sums[1]), simd_sum(sums[2]), simd_sum(sums[3]));
}

kernel void medusa_q8_0(
    device const Q8 *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = (tid >> 5) * 4;
    const float4 result = medusa_dot_q8(weights, input, row, lane);
    if (lane == 0) {
        for (uint r = 0; r < 4; ++r) output[row + r] = result[r];
    }
}

// Scatter the next four high bits into bit 4 of each byte.
inline uint q5_high(uint bits) {
    return ((bits & 15u) * 0x02040810u) & 0x10101010u;
}

template<uint stride>
inline float2 medusa_dot_q5(device const ushort *weights, device const float4 *input, uint row, uint lane) {
    float sums[2] = {};
    // One lane per 22-byte Q5_0 block. All lanes join the reduction.
    if (lane < 28) {
        #pragma unroll
        for (uint frag = 0; frag < 4; ++frag) {
            const float4 a = input[8*lane + frag];
            const float4 b = input[8*lane + frag + 4];
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                device const ushort *p = weights + ((row+r*stride)*28 + lane)*11;
                const float scale = float(as_type<half>(p[0]));
                const uint qs = uint(p[3 + frag*2]) | (uint(p[4 + frag*2]) << 16);
                const uint lo = (qs & 0x0f0f0f0fu) | q5_high(uint(p[1]) >> (4*frag));
                const uint hi = ((qs >> 4) & 0x0f0f0f0fu) | q5_high(uint(p[2]) >> (4*frag));
                const float4 qa = float4(as_type<uchar4>(lo)) - 16.0f;
                const float4 qb = float4(as_type<uchar4>(hi)) - 16.0f;
                sums[r] = fma(scale, dot(a, qa) + dot(b, qb), sums[r]);
            }
        }
    }
    return float2(simd_sum(sums[0]), simd_sum(sums[1]));
}

kernel void medusa_q5_0(
    device const ushort *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = (tid >> 5) * 2;
    const float2 result = medusa_dot_q5<1>(weights, input, row, lane);
    if (lane == 0) {
        for (uint r = 0; r < 2; ++r) output[row + r] = result[r];
    }
}
