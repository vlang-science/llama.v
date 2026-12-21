// One 64-lane workgroup per query head. The row holds an eight-word
// header, F32 ALiBi slopes and Q followed by the packed K/V heads.
// Raw words preserve every bit even if the payload resembles a float NaN.
#if defined(LLAMA_VULKAN)
#define KV_BITS(v) uintBitsToFloat(v)
#define KV_HALF(v) unpackHalf2x16(v).x
#define KV_INLINE
#elif defined(__METAL_VERSION__)
#define KV_BITS(v) as_type<float>(v)
#define KV_HALF(v) half_value(v)
#define KV_INLINE static inline
#elif defined(__OPENCL_C_VERSION__)
#define KV_BITS(v) as_float(v)
#define KV_HALF(v) half_value(v)
#define KV_INLINE static inline
#else
using uint = unsigned int;
#define KV_BITS(v) float_bits(v)
#define KV_HALF(v) fp16_value(v)
#define KV_INLINE static __device__ inline
#endif

// K is side zero and V is side one. F16 pairs two halves per word.
// Q8_0 pairs the two scales, followed by separate packed K and V planes.
KV_INLINE float kv_decode(uint mode, uint data, uint scales, uint j, uint side) {
    if (mode == 0u) return KV_BITS(data);
    uint shift = side * 16u;
    if (mode == 1u) return KV_HALF((data >> shift) & 65535u);
    float scale = KV_HALF((scales >> shift) & 65535u);
    uint code = (data >> (8u * (j % 4u))) & 255u;
    float magnitude = code & 127u;
    float sign_bit = code & 128u;
    return (magnitude - sign_bit) * scale;
}

#if defined(LLAMA_VULKAN)
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Cache { uint kv[]; };
layout(std430, binding = 1) readonly buffer Row { uint x[]; };
layout(std430, binding = 2) writeonly buffer Result { float y[]; };
shared float partial[64];
#define KV_BARRIER() barrier()
#define KV_EXP(v) exp(v)
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint head = gl_WorkGroupID.x;
#elif defined(__METAL_VERSION__)
#define KV_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define KV_EXP(v) exp(v)
kernel void llamav_attention(device uint *kv [[buffer(0)]],
                             device const uint *x [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint head [[threadgroup_position_in_grid]]) {
    threadgroup float partial[64];
#elif defined(__OPENCL_C_VERSION__)
#define KV_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define KV_EXP(v) exp(v)
__kernel void llamav_attention(__global uint *kv, __global const uint *x, __global float *y) {
    uint lane = get_local_id(0);
    uint head = get_group_id(0);
    __local float partial[64];
#else
__device__ static inline float kv_exp(float value) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value * 1.44269504089f));
    return result;
}
#define KV_EXP(v) kv_exp(v)
#define KV_BARRIER() asm volatile("bar.sync 0;" ::: "memory")
extern "C" __global__ void llamav_attention(uint *kv, const uint *x, float *y) {
    uint lane = threadIdx.x;
    uint head = blockIdx.x;
    __attribute__((shared)) float partial[64];
#endif
#if defined(__OPENCL_C_VERSION__)
#define KV_FLOAT(v) ((float)(v))
#else
#define KV_FLOAT(v) float(v)
#endif
    uint pos = x[0];
    uint first = x[1];
    uint width = x[2];
    uint heads = x[3];
    uint kv_heads = x[4];
    uint mode = x[7];
    uint scale_words = mode == 2u ? (width + 31u) / 32u : 0u;
    uint plane_words = mode == 2u ? (width + 3u) / 4u : (mode == 0u ? width : 0u);
    uint head_words = mode == 1u ? width : scale_words + 2u * plane_words;
    uint group_size = heads / kv_heads;
    uint offset = (head / group_size) * head_words;
    uint stride = kv_heads * head_words;
    uint q = 8u + heads + head * width;
    uint current = 8u + heads + heads * width + offset;
    uint dst = pos * stride + offset;
    float accum[8];
    for (uint i = 0u; i < 8u; i++) accum[i] = 0.0f;
    if (head % group_size == 0u) {
        for (uint j = lane; j < head_words; j += 64u) {
            kv[dst + j] = x[current + j];
        }
    }
    // Each group reads the current row from x to avoid a cross-group race.
#define KV_AT(i) (t == pos ? x[current + (i)] : kv[row + (i)])
#define KV_ELEMENT(j, side) kv_decode(mode, \
    KV_AT(scale_words + (side) * plane_words + (mode == 2u ? (j) / 4u : (j))), \
    mode == 2u ? KV_AT((j) / 32u) : 0u, j, side)
    // Stable online softmax. No context-sized score array or host reduction.
    float peak = -3.4028234e38f;
    float sum = 0.0f;
    for (uint t = first; t <= pos; t++) {
        uint row = t * stride + offset;
        float dot_value = 0.0f;
        for (uint j = lane; j < width; j += 64u) {
            float k = KV_ELEMENT(j, 0u);
            dot_value += KV_BITS(x[q + j]) * k;
        }
        partial[lane] = dot_value;
        KV_BARRIER();
        for (uint step_size = 32u; step_size > 0u; step_size >>= 1u) {
            if (lane < step_size) partial[lane] += partial[lane + step_size];
            KV_BARRIER();
        }
        float score = partial[0] * KV_BITS(x[5]);
        KV_BARRIER();
        float cap = KV_BITS(x[6]);
        if (cap > 0.0f) {
            float z = score < 0.0f ? score : -score;
            float e = KV_EXP(2.0f * z / cap);
            score = (score < 0.0f ? -cap : cap) * (1.0f - e) / (1.0f + e);
        }
        score -= KV_BITS(x[8u + head]) * KV_FLOAT(pos - t);
        float next_peak = peak > score ? peak : score;
        float rescale = KV_EXP(peak - next_peak);
        float w = KV_EXP(score - next_peak);
        sum = sum * rescale + w;
        for (uint j = lane; j < width; j += 64u) {
            float v = KV_ELEMENT(j, 1u);
            accum[j / 64u] = accum[j / 64u] * rescale + w * v;
        }
        peak = next_peak;
    }
    for (uint j = lane; j < width; j += 64u) {
        y[head * width + j] = accum[j / 64u] / sum;
    }
}
#undef KV_BARRIER
#undef KV_EXP
#undef KV_INLINE
#undef KV_AT
#undef KV_ELEMENT
#undef KV_HALF
#undef KV_BITS
#undef KV_FLOAT
