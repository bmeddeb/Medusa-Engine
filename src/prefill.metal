// A threadgroup computes 16 matching gate and up channels. Each SIMD
// group handles B prompt tokens and shares the same unpacked weights.
// Q5_0 rows are 28 blocks of 22 bytes. Use only 2-byte aligned loads.
template<uint S, uint B, uint Pitch>
kernel void medusa_swiglu_impl(
    device const ushort *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &length [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint threads = S / B * 32;
    constexpr uint pieces = 128 / threads;
    threadgroup half tile[32 * Pitch];
    const uint first = group.y * 16;
    const uint base = group.x * S + sg * B;
    const uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    const uint col = ((lane & 8) >> 1) + 2 * (lane & 1);
    simdgroup_float8x8 acc[B/8][4];
    #pragma unroll
    for (uint i = 0; i < B/8; ++i)
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0);

    for (uint k = 0; k < 896; k += 32) {
        // Rows 0..15 are gates. Rows 16..31 are their matching up rows.
        half4 lo[pieces], hi[pieces];
        #pragma unroll
        for (uint f = 0; f < pieces; ++f) {
            const uint a = tid * pieces + f, r = a/4, frag = a%4;
            const uint channel = first + r%16 + (r/16)*4864;
            device const ushort *p = weights + (channel*28 + k/32)*11;
            const half scale = as_type<half>(p[0]);
            const uint bits = medusa_load(p + 3 + 2*frag);
            const uint u = (bits & 0x0f0f0f0fu) | q5_high(p[1] >> (4*frag));
            const uint v = ((bits >> 4) & 0x0f0f0f0fu) | q5_high(p[2] >> (4*frag));
            lo[f] = (half4(as_type<uchar4>(u)) - 16.h) * scale;
            hi[f] = (half4(as_type<uchar4>(v)) - 16.h) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint f = 0; f < pieces; ++f) {
            const uint a = tid * pieces + f;
            threadgroup half4 *p = (threadgroup half4 *)(tile + (a/4)*Pitch + 4*(a%4));
            p[0] = lo[f];
            p[4] = hi[f];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint h = 0; h < 32; h += 8) {
            simdgroup_half8x8 wt[4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(wt[j], tile + j*8*Pitch + h, Pitch, 0, true);
            #pragma unroll
            for (uint i = 0; i < B/8; ++i) {
                simdgroup_float8x8 act;
                const uint token = base + i*8;
                if (token + 8 <= length) {
                    simdgroup_load(act, x + token*896 + k + h, 896);
                } else {
                    // Keep the entire SIMD group active on a partial tile.
                    const uint addr = min(token+row, length-1)*896 + k + h + col;
                    act.thread_elements()[0] = x[addr];
                    act.thread_elements()[1] = x[addr+1];
                }
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], act, wt[j], acc[i][j]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < B/8; ++i) {
        const uint token = base + i*8 + row;
        if (token < length) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const uint addr = token*4864 + first + j*8 + col;
                for (uint v = 0; v < 2; ++v) {
                    const float g = acc[i][j].thread_elements()[v];
                    const float u = acc[i][j+2].thread_elements()[v];
                    // Keep Candle's FP32 rounding between SiLU and multiply.
                    volatile float activated = g / (1.f + exp(-g));
                    out[addr+v] = activated * u;
                }
            }
        }
    }
}

#define PROMPT_FFN(S,B,P,NAME) \
template [[host_name(NAME)]] kernel void medusa_swiglu_impl<S,B,P>( \
    device const ushort *, device const float *, device float *, \
    constant uint &, uint2, uint, uint, uint);
PROMPT_FFN(16, 16, 32, "medusa_swiglu16")
PROMPT_FFN(64, 32, 32, "medusa_swiglu64")
PROMPT_FFN(128, 32, 40, "medusa_swiglu128")
#undef PROMPT_FFN
