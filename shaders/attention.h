// One 64-lane workgroup per query head. The input holds a header, ALiBi
// slopes, Q, K and V. Only the first query head of each group appends K/V.
// Other groups read the current token from the input, never a racing write.
#if defined(LLAMA_VULKAN)
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Cache { float kv[]; };
layout(std430, binding = 1) readonly buffer Row { float x[]; };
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
kernel void llamav_attention(device float *kv [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint head [[threadgroup_position_in_grid]]) {
    threadgroup float partial[64];
#elif defined(__OPENCL_C_VERSION__)
#define KV_BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define KV_EXP(v) exp(v)
__kernel void llamav_attention(__global float *kv, __global const float *x, __global float *y) {
    uint lane = get_local_id(0);
    uint head = get_group_id(0);
    __local float partial[64];
#else
using uint = unsigned int;
__device__ static inline float kv_exp(float value) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value * 1.44269504089f));
    return result;
}
#define KV_EXP(v) kv_exp(v)
#define KV_BARRIER() asm volatile("bar.sync 0;" ::: "memory")
extern "C" __global__ void llamav_attention(float *kv, const float *x, float *y) {
    uint lane = threadIdx.x;
    uint head = blockIdx.x;
    __attribute__((shared)) float partial[64];
#endif
#if defined(__OPENCL_C_VERSION__)
#define KV_UINT(v) ((uint)(v))
#define KV_FLOAT(v) ((float)(v))
#else
#define KV_UINT(v) uint(v)
#define KV_FLOAT(v) float(v)
#endif
    uint pos = KV_UINT(x[0]);
    uint first = KV_UINT(x[1]);
    uint width = KV_UINT(x[2]);
    uint heads = KV_UINT(x[3]);
    uint kv_heads = KV_UINT(x[4]);
    uint group_size = heads / kv_heads;
    uint offset = (head / group_size) * width;
    uint stride = kv_heads * width;
    uint q = 8u + heads + head * width;
    uint current = 8u + heads + heads * width + offset;
    uint dst = 2u * pos * stride + offset;
    float accum[8];
    for (uint i = 0u; i < 8u; i++) accum[i] = 0.0f;
    if (head % group_size == 0u) {
        for (uint j = lane; j < width; j += 64u) {
            kv[dst + j] = x[current + j];
            kv[dst + stride + j] = x[current + stride + j];
        }
    }
    // Stable online softmax. No context-sized score array or host reduction.
    float peak = -3.4028234e38f;
    float sum = 0.0f;
    for (uint t = first; t <= pos; t++) {
        uint row = 2u * t * stride + offset;
        float dot_value = 0.0f;
        for (uint j = lane; j < width; j += 64u) {
            float k = t == pos ? x[current + j] : kv[row + j];
            dot_value += x[q + j] * k;
        }
        partial[lane] = dot_value;
        KV_BARRIER();
        for (uint step_size = 32u; step_size > 0u; step_size >>= 1u) {
            if (lane < step_size) partial[lane] += partial[lane + step_size];
            KV_BARRIER();
        }
        float score = partial[0] * x[5];
        KV_BARRIER();
        float cap = x[6];
        if (cap > 0.0f) {
            float z = score < 0.0f ? score : -score;
            float e = KV_EXP(2.0f * z / cap);
            score = (score < 0.0f ? -cap : cap) * (1.0f - e) / (1.0f + e);
        }
        score -= x[8u + head] * KV_FLOAT(pos - t);
        float next_peak = peak > score ? peak : score;
        float rescale = KV_EXP(peak - next_peak);
        float w = KV_EXP(score - next_peak);
        sum = sum * rescale + w;
        for (uint j = lane; j < width; j += 64u) {
            float v = t == pos ? x[current + stride + j] : kv[row + stride + j];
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
#undef KV_UINT
#undef KV_FLOAT
