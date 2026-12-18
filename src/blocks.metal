// Specialize the batch-one Qwen2 decode step. One SIMD group computes a
// pair of rows 32 apart, which are also partners in split-half RoPE.
// The last groups compute V, with uniform control flow in each SIMD group.
template<typename T>
kernel void medusa_qkv_impl(
    device const ushort *qk [[buffer(0)]],
    device const ushort *value [[buffer(1)]],
    device const float4 *input [[buffer(2)]],
    device const float *qk_bias [[buffer(3)]],
    device const float *v_bias [[buffer(4)]],
    device const float *co [[buffer(5)]],
    device const float *si [[buffer(6)]],
    device float *query [[buffer(7)]],
    device T *cache [[buffer(8)]],
    constant uint3 &cfg [[buffer(9)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint group = tid / 32;
    const uint pitch = cfg.x * 64;
    const uint pos = cfg.y * 64;
    if (group < 512) {
        const uint head = group / 32, j = group % 32;
        const uint row = head * 64 + j;
        const float2 sum = medusa_dot_q5<32>(qk, input, row, lane);
        if (lane == 0) {
            const float a = sum.x + qk_bias[row];
            const float b = sum.y + qk_bias[row + 32];
            const float x = a * co[j] - b * si[j];
            const float y = a * si[j] + b * co[j];
            if (head < 14) {
                query[row] = x;
                query[row + 32] = y;
            } else {
                const uint base = (head - 14) * pitch + pos + j;
                cache[base] = T(x);
                cache[base + 32] = T(y);
            }
        }
    } else if (cfg.z != 0) {
        const uint row = (group - 512) * 4;
        const float4 v = medusa_dot_q8((device const Q8 *)value, input, row, lane);
        if (lane == 0) {
            const uint base = (2 + row / 64) * pitch + pos + row % 64;
            for (uint i = 0; i < 4; ++i) cache[base + i] = v[i] + v_bias[row + i];
        }
    } else {
        const uint row = (group - 512) * 2;
        const float2 v = medusa_dot_q5<1>(value, input, row, lane);
        if (lane == 0) {
            const uint base = (2 + row / 64) * pitch + pos + row % 64;
            cache[base] = v.x + v_bias[row];
            cache[base + 1] = v.y + v_bias[row + 1];
        }
    }
}

#define MEDUSA_QKV(T, name) \
template [[host_name(name)]] kernel void medusa_qkv_impl<T>( \
    device const ushort *, device const ushort *, device const float4 *, \
    device const float *, device const float *, device const float *, \
    device const float *, device float *, device T *, constant uint3 &, uint, uint);
MEDUSA_QKV(float, "medusa_qkv")
#ifdef MEDUSA_KV16
MEDUSA_QKV(half, "medusa_qkv16")
#endif
#undef MEDUSA_QKV

// 224 threads handle one float4 each. Seven SIMD groups cooperate on the
// reduction. Keep the unnormalized residual for the down projection.
kernel void medusa_norm(
    device const float4 *x [[buffer(0)]],
    device const float4 *weight [[buffer(1)]],
    device float4 *norm [[buffer(2)]],
    device const float4 *attention [[buffer(3)]],
    device float4 *residual [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint i [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[7];
    float4 v = x[i];
    if (attention != nullptr) {
        v += attention[i];
        residual[i] = v;
    }
    const float s = simd_sum(dot(v, v));
    if (lane == 0) sums[i / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 7 ? sums[lane] : 0.f);
    norm[i] = (v * rsqrt(total / 896.f + eps)) * weight[i];
}

// Pair a row of the gate projection with the corresponding up row.
kernel void medusa_gate(
    device const ushort *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float *product [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tid / 32;
    const float2 gu = medusa_dot_q5<4864>(weights, input, row, lane);
    if (lane == 0) product[row] = (gu.x / (1.f + exp(-gu.x))) * gu.y;
}
