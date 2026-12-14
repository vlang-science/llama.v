#include <metal_stdlib>
using namespace metal;

struct Projection {
    uint rows;
    uint cols;
    uint block_bytes;
    uint block_items;
    uint kind;
    uint q8_1;
};

static float half_value(uint bits) {
    return float(as_type<half>(ushort(bits)));
}

static float read_half(device const uchar *bytes) {
    return half_value(uint(bytes[0]) | (uint(bytes[1]) << 8));
}

#include "gguf_matvec.h"

kernel void llama_v_matvec(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Projection &projection [[buffer(3)]],
    device const uint *codebooks [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_width [[threads_per_simdgroup]]
) {
    if (row >= projection.rows) {
        return;
    }
    const float sum = gguf_dot_partial(weights, input, codebooks, projection.cols, projection.block_bytes,
                                       projection.block_items, projection.kind, projection.q8_1 != 0, row, lane, simd_width);
    const float result = simd_sum(sum);
    if (lane == 0) {
        output[row] = result;
    }
}

#include "attention.h"
