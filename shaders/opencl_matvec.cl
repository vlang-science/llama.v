// Decode GGUF binary16 scales without requiring cl_khr_fp16.
static float half_value(uint bits) {
    const uint sign = (bits & 0x8000u) << 16;
    const uint exponent = (bits >> 10) & 31u;
    const uint fraction = bits & 1023u;
    if (exponent == 0) {
        const float value = (float)fraction * 0x1.0p-24f;
        return as_float(as_uint(value) | sign);
    }
    const uint bias = exponent == 31 ? 255 : exponent + 112;
    return as_float(sign | (bias << 23) | (fraction << 13));
}

static float read_half(__global const uchar *bytes) {
    return half_value((uint)bytes[0] | ((uint)bytes[1] << 8));
}

#include "gguf_matvec.h"

__kernel void llama_v_q8_matvec(
    __global const uchar *weights,
    __global const char *quants,
    __global float *output,
    uint4 projection
) {
    const uint cols = projection.x;
    const uint block_bytes = projection.y;
    const uint blocks = cols / 32;
    const size_t row = get_group_id(0);
    const uint lane = get_local_id(0);
    const uint lanes = get_local_size(0);
    __global const uchar *row_weights = weights + row * blocks * block_bytes;
    __global const float *input_scales = (__global const float *)(quants + cols);
    __local int dots[32];
    __local float scales[32];
    float sum = 0;
    for (uint start = 0; start < blocks; start += lanes) {
        const uint index = start + lane;
        if (index < blocks) {
            __global const uchar *block = row_weights + (size_t)index * block_bytes;
            __global const char *x = quants + index * 32;
            int dot = 0;
            for (uint i = 0; i < 32; ++i) {
                dot += gguf_signed_byte(block[i + 2]) * (int)x[i];
            }
            dots[lane] = dot;
            scales[lane] = input_scales[index] * read_half(block);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Match the CPU block accumulation order.
        if (lane == 0) {
            for (uint i = 0; i < min(lanes, blocks - start); ++i) {
                sum += scales[i] * (float)dots[i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}

__kernel void llama_v_matvec(
    __global const uchar *weights,
    __global const float *input,
    __global float *output,
    uint4 projection,
    __global const uint *codebooks,
    uint q8_1
) {
    const size_t row = get_group_id(0);
    const uint lane = get_local_id(0);
    const uint lanes = get_local_size(0);
    // Host dispatch uses a power-of-two work-group with at most 32 lanes.
    __local float partial[32];
    partial[lane] = gguf_dot_partial(weights, input, codebooks, projection.x, projection.y, projection.z,
                                     projection.w, q8_1 != 0, row, lane, lanes);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = lanes / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        output[row] = partial[0];
    }
}

#include "attention.h"
