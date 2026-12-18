// GGUF down projections have 19 blocks of 256 values per output row.
// Q4_K uses two rows per SIMD group. Two SIMD groups share a threadgroup.
kernel void medusa_q4k(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       device const float *residual [[buffer(3)]],
                       uint tid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows = 2;
    constexpr uint lanes = 16;
    constexpr uint blocks = 19;
    constexpr uint words = 144 / 4;
    constexpr uint chunks = 32 / lanes;
    constexpr uint pair_lanes = lanes / 4;
    const uint row = (tid >> 5) * rows;
    const uint pair_idx = (lane % lanes) / pair_lanes;
    const uint frag = (lane % pair_lanes) * chunks;
    const uint shift = (pair_idx & 1u) * 16u;
    device const uint *weights = (device const uint *)w + row * blocks * words;
    device const float4 *vec = (device const float4 *)x;
    float acc[rows] = {};

    // Each 32-byte panel encodes two groups of 32 consecutive weights.
    // Four lanes each read two adjacent words from the panel.
    for (uint block = lane / lanes; block < blocks; block += 32 / lanes) {
        device const float4 *v = vec + block * 64 + pair_idx * 16 + frag;
        float4 a[chunks], b[chunks];
        float4 sa = 0.f, sb = 0.f;
        #pragma unroll
        for (uint i = 0; i < chunks; ++i) {
            a[i] = v[i];
            b[i] = v[i + 8];
            sa += a[i];
            sb += b[i];
        }
        const float2 sums = float2(dot(sa, float4(1.f)), dot(sb, float4(1.f)));
        #pragma unroll
        for (uint r = 0; r < rows; ++r) {
            device const uint *p = weights + (r * blocks + block) * words;
            const uint4 header = *((device const uint4 *)p);
            const float2 dm = float2(as_type<half2>(header.x));

            // The second four 6-bit scales share the top bits of the first
            // four scales. Their low nibbles share a byte with the minima.
            const uint s = header.y >> shift;
            const uint m = header.z >> shift;
            const uint ext = header.w >> shift;
            const uint sc = pair_idx < 2 ? (s & 0x3f3fu)
                : (((s & 0xc0c0u) >> 2) | (ext & 0x0f0fu));
            const uint mn = pair_idx < 2 ? (m & 0x3f3fu)
                : (((m & 0xc0c0u) >> 2) | ((ext >> 4) & 0x0f0fu));
            const float2 scales = float2(as_type<uchar2>(ushort(sc)));
            const float2 mins = float2(as_type<uchar2>(ushort(mn)));

            float2 dots = 0.f;
            #pragma unroll
            for (uint i = 0; i < chunks; ++i) {
                const uint q = p[4 + 8 * pair_idx + frag + i];
                const float4 lo = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
                const float4 hi = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
                dots += float2(dot(a[i], lo), dot(b[i], hi));
            }
            acc[r] += fma(dm.x, dot(scales, dots), -dm.y * dot(mins, sums));
        }
    }
    #pragma unroll
    for (uint r = 0; r < rows; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0) out[row + r] = residual[row + r] + sum;
    }
}

// GGUF stores 210 bytes per block. Consecutive blocks alternate between
// 4-byte and 2-byte alignment, so only use ushort loads for the bit planes.
struct MedusaQ6Block {
    ushort low[64];
    ushort high[32];
    char scales[16];
    half d;
};
static_assert(sizeof(MedusaQ6Block) == 210, "incorrect Q6_K stride");

inline uint medusa_load(device const ushort *p) {
    return as_type<uint>(ushort2(p[0], p[1]));
}
inline float4 medusa_unpack(uint bits) {
    return float4(as_type<char4>(bits));
}

// Recover four sets of signed quants at once. Flip each six-bit sign bit
// and place it at bit 7 of its byte, making the signed value 4*(q-32).
// Undo that exact power-of-two factor once, after the SIMD reduction.
inline float4 medusa_partial(device const MedusaQ6Block &w,
                             uint lo, uint hi,
                             float4 x0, float4 x1, float4 x2, float4 x3) {
    const uint a = medusa_load(w.low + lo);
    const uint b = medusa_load(w.low + lo + 16);
    const uint h = medusa_load(w.high + hi) ^ 0xaaaaaaaau;
    const uint lmask = 0x3c3c3c3cu;
    const uint hmask = 0xc0c0c0c0u;
    const uint q0 = ((a << 2) & lmask) | ((h << 6) & hmask);
    const uint q1 = ((b << 2) & lmask) | ((h << 4) & hmask);
    const uint q2 = ((a >> 2) & lmask) | ((h << 2) & hmask);
    const uint q3 = ((b >> 2) & lmask) | ( h       & hmask);
    return float4(dot(x0, medusa_unpack(q0)), dot(x1, medusa_unpack(q1)),
                  dot(x2, medusa_unpack(q2)), dot(x3, medusa_unpack(q3)));
}

kernel void medusa_q6k(
    device const MedusaQ6Block *weights [[buffer(0)]],
    device const float4 *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint blocks = 19;
    constexpr uint lanes = 8;
    constexpr uint step = 32 / lanes;
    constexpr uint width = 64 / lanes;  // columns per lane per 32-element strip
    constexpr uint vec = 4;
    constexpr uint stride = 32 / vec;
    const uint row = gid / 32;
    // Interleave simultaneous blocks. Eight lanes cooperate on one block.
    const uint sub = lane / step;
    const uint side = sub / (lanes / 2);
    const uint col = (sub % (lanes / 2)) * width;
    const uint lo = side * 32 + col / 2;
    const uint hi = side * 16 + col / 2;
    const uint sc = side * 8 + col / 16;
    float sum = 0.f;

    for (uint block = lane % step; block < blocks; block += step) {
        device const float4 *x = input + (block * 256 + side * 128 + col) / vec;
        const float4 x0 = x[0], x1 = x[stride], x2 = x[2 * stride], x3 = x[3 * stride];
        const float4 y0 = x[1], y1 = x[stride + 1], y2 = x[2 * stride + 1], y3 = x[3 * stride + 1];
        device const MedusaQ6Block &w = weights[row * blocks + block];
        const float4 scale = float4(w.scales[sc], w.scales[sc + 2],
                                    w.scales[sc + 4], w.scales[sc + 6]);
        float4 parts = medusa_partial(w, lo, hi, x0, x1, x2, x3);
        parts += medusa_partial(w, lo + 2, hi + 2, y0, y1, y2, y3);
        sum += float(w.d) * dot(parts, scale);
    }
    const float total = simd_sum(sum);
    if (lane == 0) output[row] = residual[row] + total * 0.25f;
}
