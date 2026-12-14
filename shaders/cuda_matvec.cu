// Regenerate the embedded PTX from the repository root (Clang with NVPTX):
// clang++ --target=x86_64-linux-gnu -x cuda --cuda-device-only --cuda-gpu-arch=sm_60 \
//   -nocudainc -nocudalib -Xclang -target-feature -Xclang +ptx63 -O3 -ffp-contract=off \
//   -S shaders/cuda_matvec.cu -o shaders/cuda_matvec.ptx
#ifdef __clang__
#include <__clang_cuda_builtin_vars.h>
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#endif

using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;

enum WeightKind : u32 {
    F32 = 0,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
};

static __device__ __constant__ const signed char iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
static __device__ __constant__ const signed char fp4_values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};
static __device__ __constant__ const u32 ternary_powers[5] = { 1, 3, 9, 27, 81 };

static __device__ u32 word_at(const u8 *bytes) {
    return u32(bytes[0]) | (u32(bytes[1]) << 8);
}

static __device__ float fp16_value(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

static __device__ float fp16_at(const u8 *bytes) {
    return fp16_value(word_at(bytes));
}

static __device__ float float_bits(u32 bits) {
    float value;
    asm("mov.b32 %0, %1;" : "=f"(value) : "r"(bits));
    return value;
}

static __device__ float compact_weight(const u8 *block, u32 offset, u32 kind) {
    if (kind == Q1_0) {
        const int value = (block[2 + offset / 8] >> (offset % 8)) & 1;
        return fp16_at(block) * (2 * value - 1);
    }
    if (kind == Q2_0) {
        const int value = (block[2 + offset / 4] >> (2 * (offset % 4))) & 3;
        return fp16_at(block) * (value - 1);
    }
    if (kind == MXFP4) {
        const u32 e = block[0];
        const float scale = float_bits(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        const u32 code = (block[1 + offset % 16] >> (4 * (offset / 16))) & 15;
        return scale * fp4_values[code];
    }
    const u32 group = offset / 16;
    const u32 e4m3 = block[group];
    if (e4m3 == 127) return 0;
    const u32 exponent = (e4m3 >> 3) & 15;
    const u32 mantissa = e4m3 & 7;
    const float scale = exponent == 0 ? mantissa * (1.0f / 1024.0f)
                                      : float_bits(((exponent + 119) << 23) | (mantissa << 20));
    const u32 code = (block[4 + group * 8 + offset % 8] >> (4 * (offset % 16 / 8))) & 15;
    return scale * fp4_values[code];
}

static __device__ float iq4_quant(const u8 *quants, u32 lane) {
    const u32 code = (quants[lane % 16] >> (4 * (lane / 16))) & 15;
    return iq4_values[code];
}

static __device__ float dot_block_32(const u8 *block, const float *input, u32 lane, u32 kind) {
    const float scale = fp16_at(block);
    if (kind == Q8_0) {
        return scale * (int(block[2 + lane] ^ 128u) - 128) * input[lane];
    }
    if (kind == IQ4_NL) {
        return scale * iq4_quant(block + 2, lane) * input[lane];
    }
    const bool affine = kind == Q4_1 || kind == Q5_1;
    const bool five_bits = kind == Q5_0 || kind == Q5_1;
    const u8 *quants = block + (affine ? 4 : 2);
    u32 high = 0;
    if (five_bits) {
        high = ((quants[lane / 8] >> (lane % 8)) & 1u) << 4;
        quants += 4;
    }
    const u8 packed = quants[lane % 16];
    const int value = ((packed >> (4 * (lane / 16))) & 15) | high;
    const float weight = affine ? scale * value + fp16_at(block + 2)
                                : scale * (value - (five_bits ? 16 : 8));
    return weight * input[lane];
}

static __device__ float affine_partial(const u8 *row_data, const float *input, u32 cols,
                                       u32 block_bytes, u32 kind, u32 lane) {
    const u32 blocks = cols / 32;
    const bool five_bits = kind == Q5_1;
    float sum = 0;
    for (u32 index = lane; index < blocks; index += 32) {
        const u8 *block = row_data + index * block_bytes;
        const u8 *low = block + (five_bits ? 8 : 4);
        int dot = 0;
        for (u32 j = 0; j < 32; ++j) {
            u32 quant = (low[j % 16] >> (4 * (j / 16))) & 15;
            if (five_bits) {
                quant |= ((block[4 + j / 8] >> (j % 8)) & 1) << 4;
            }
            dot += int(quant) * int(input[index * 32 + j]);
        }
        const float scale = input[cols + index];
        const float scaled_sum = input[cols + blocks + index];
        sum += (fp16_at(block) * scale) * dot + fp16_at(block + 2) * scaled_sum;
    }
    return sum;
}

static __device__ float iq2_weight(const u8 *block, u32 group, u32 lane, u32 kind,
                                   const u32 *codebooks) {
    const u32 slot = lane / 8;
    const u32 index = group * 4 + slot;
    u32 grid, signs, scale;
    if (kind == IQ2_XXS) {
        const u8 *packed = block + 2 + group * 8;
        const u32 meta = u32(packed[4]) | (u32(packed[5]) << 8)
                       | (u32(packed[6]) << 16) | (u32(packed[7]) << 24);
        grid = packed[slot];
        signs = (meta >> (7 * slot)) & 127;
        scale = meta >> 28;
    } else if (kind == IQ2_XS) {
        const u32 code = u32(block[2 + index * 2]) | (u32(block[3 + index * 2]) << 8);
        grid = 256 + (code & 511);
        signs = code >> 9;
        scale = (block[66 + group] >> (4 * (slot / 2))) & 15;
    } else {
        const u32 high = (block[66 + group] >> (2 * slot)) & 3;
        grid = 768 + (u32(block[2 + index]) | (high << 8));
        signs = block[34 + index];
        scale = (block[74 + group] >> (4 * (slot / 2))) & 15;
    }
    if (kind != IQ2_S) {
        u32 bit_count;
        asm("popc.b32 %0, %1;" : "=r"(bit_count) : "r"(signs));
        signs |= (bit_count & 1u) << 7;
    }
    const u32 code = (codebooks[grid / 2] >> (16 * (grid & 1u) + 2 * (lane % 8))) & 3;
    const int magnitude = code == 2 ? 43 : 8 + 17 * int(code);
    const int quant = signs & (1u << (lane % 8)) ? -magnitude : magnitude;
    return fp16_at(block) * (0.125f * (2 * scale + 1)) * quant;
}

static __device__ float iq3_weight(const u8 *block, u32 group, u32 lane, u32 kind,
                                   const u32 *codebooks) {
    const u32 slot = lane / 8;
    u32 grid = block[2 + group * 8 + lane / 4];
    u32 signs, scale;
    float factor;
    if (kind == IQ3_XXS) {
        const u8 *packed = block + 66 + group * 4;
        const u32 meta = u32(packed[0]) | (u32(packed[1]) << 8)
                       | (u32(packed[2]) << 16) | (u32(packed[3]) << 24);
        signs = (meta >> (7 * slot)) & 127;
        u32 bit_count;
        asm("popc.b32 %0, %1;" : "=r"(bit_count) : "r"(signs));
        signs |= (bit_count & 1u) << 7;
        grid += 896;
        scale = meta >> 28;
        factor = 0.25f;
    } else {
        const u32 high = (block[66 + group] >> (lane / 4)) & 1;
        grid += 1152 + (high << 8);
        signs = block[74 + group * 4 + slot];
        scale = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
        factor = 1.0f;
    }
    const int magnitude = (codebooks[grid] >> (8 * (lane % 4))) & 255;
    const int quant = signs & (1u << (lane % 8)) ? -magnitude : magnitude;
    return fp16_at(block) * (factor * (2 * scale + 1)) * quant;
}

static __device__ float iq1_weight(const u8 *block, u32 group, u32 lane, u32 kind,
                                  const u32 *codebooks) {
    const u32 slot = lane / 8;
    const u32 index = group * 4 + slot;
    u32 grid, scale, down;
    float d;
    if (kind == IQ1_S) {
        const u32 meta = word_at(block + 34 + group * 2);
        grid = block[2 + index] | (((meta >> (3 * slot)) & 7) << 8);
        scale = (meta >> 12) & 7;
        down = meta & 0x8000u;
        d = fp16_at(block);
    } else {
        const u32 meta = block[32 + index / 2] >> (4 * (index % 2));
        grid = block[index] | ((meta & 7) << 8);
        down = meta & 8;
        const u32 scales = word_at(block + 48 + (group / 2) * 2);
        scale = (scales >> (6 * (group % 2) + 3 * (slot / 2))) & 7;
        const u32 bits = (word_at(block + 48) >> 12) | ((word_at(block + 50) >> 8) & 0x00f0u)
                       | ((word_at(block + 52) >> 4) & 0x0f00u) | (word_at(block + 54) & 0xf000u);
        d = fp16_value(bits);
    }
    const u32 word = codebooks[1664 + grid / 2];
    const int quant = int((word >> (16 * (grid & 1) + 2 * (lane % 8))) & 3) - 1;
    const float delta = down ? -0.125f : 0.125f;
    return d * (2 * scale + 1) * (quant + delta);
}

static __device__ float dot_block_256(const u8 *block, const float *input, u32 lane, u32 kind,
                                      const u32 *codebooks) {
    float sum = 0;
    if (kind == IQ1_S || kind == IQ1_M) {
        for (u32 group = 0; group < 8; ++group) {
            sum += iq1_weight(block, group, lane, kind, codebooks) * input[group * 32 + lane];
        }
        return sum;
    }
    if (kind == IQ3_XXS || kind == IQ3_S) {
        for (u32 group = 0; group < 8; ++group) {
            sum += iq3_weight(block, group, lane, kind, codebooks) * input[group * 32 + lane];
        }
        return sum;
    }
    if (kind == IQ2_XXS || kind == IQ2_XS || kind == IQ2_S) {
        for (u32 group = 0; group < 8; ++group) {
            sum += iq2_weight(block, group, lane, kind, codebooks) * input[group * 32 + lane];
        }
        return sum;
    }
    if (kind == TQ1_0 || kind == TQ2_0) {
        const float scale = fp16_at(block + (kind == TQ1_0 ? 52 : 64));
        for (u32 group = 0; group < 8; ++group) {
            const u32 offset = group * 32 + lane;
            int code;
            if (kind == TQ2_0) {
                code = (block[group / 4 * 32 + lane] >> (2 * (group % 4))) & 3;
            } else {
                u32 byte_index, trit;
                if (offset < 160) {
                    byte_index = lane;
                    trit = group;
                } else if (offset < 240) {
                    byte_index = 32 + (offset - 160) % 16;
                    trit = (offset - 160) / 16;
                } else {
                    byte_index = 48 + (offset - 240) % 4;
                    trit = (offset - 240) / 4;
                }
                const u32 shifted = (block[byte_index] * ternary_powers[trit]) & 255u;
                code = (shifted * 3) >> 8;
            }
            sum += (scale * (code - 1)) * input[offset];
        }
        return sum;
    }
    if (kind == IQ4_XS) {
        const float d = fp16_at(block);
        const u32 high = u32(block[2]) | (u32(block[3]) << 8);
        for (u32 group = 0; group < 8; ++group) {
            const u32 low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
            const int scale = int(low | (((high >> (2 * group)) & 3) << 4)) - 32;
            sum += (d * scale * iq4_quant(block + 8 + group * 16, lane)) * input[group * 32 + lane];
        }
        return sum;
    }
    if (kind == Q2_K || kind == Q3_K) {
        const bool q3 = kind == Q3_K;
        const float d = fp16_at(block + (q3 ? 108 : 80));
        const float dmin = q3 ? 0.0f : fp16_at(block + 82);
        const u8 *quants = block + (q3 ? 32 : 16);
        for (u32 group = 0; group < 8; ++group) {
            const u32 sub = group * 2 + lane / 16;
            const u32 packed = quants[group / 4 * 32 + lane];
            int value = (packed >> (2 * (group % 4))) & 3;
            float weight;
            if (q3) {
                const u32 low = (block[96 + sub % 8] >> (4 * (sub / 8))) & 15;
                const u32 high = (block[104 + sub % 4] >> (2 * (sub / 4))) & 3;
                const int scale = int(low | (high << 4)) - 32;
                if ((block[lane] & (1u << group)) == 0) value -= 4;
                weight = d * scale * value;
            } else {
                const u32 scales = block[sub];
                weight = d * (scales & 15) * value - dmin * (scales >> 4);
            }
            sum += weight * input[group * 32 + lane];
        }
        return sum;
    }
    if (kind == Q6_K) {
        const float d = fp16_at(block + 208);
        for (u32 group = 0; group < 8; ++group) {
            const u32 half = group / 4;
            const u8 low = block[half * 64 + group % 2 * 32 + lane];
            const u8 high = block[128 + half * 32 + lane];
            const int value = ((low >> (4 * (group % 4 / 2))) & 15)
                            | (((high >> (2 * (group % 4))) & 3) << 4);
            const int scale = int(block[192 + group * 2 + lane / 16] ^ 128u) - 128;
            sum += d * scale * (value - 32) * input[group * 32 + lane];
        }
        return sum;
    }
    const bool q5 = kind == Q5_K;
    const float d = fp16_at(block);
    const float dmin = fp16_at(block + 2);
    const u8 *low = block + (q5 ? 48 : 16);
    for (u32 group = 0; group < 8; ++group) {
        u32 scale, minimum;
        if (group < 4) {
            scale = block[4 + group] & 63;
            minimum = block[8 + group] & 63;
        } else {
            const u8 packed = block[8 + group];
            scale = (packed & 15) | ((block[group] >> 6) << 4);
            minimum = (packed >> 4) | ((block[4 + group] >> 6) << 4);
        }
        const u8 packed = low[group / 2 * 32 + lane];
        u32 value = (packed >> (4 * (group % 2))) & 15;
        if (q5) {
            value |= ((block[16 + lane] >> group) & 1) << 4;
        }
        sum += (d * scale * value - dmin * minimum) * input[group * 32 + lane];
    }
    return sum;
}

extern "C" __global__ void llamav_matvec(const u8 *weights, const float *input, float *output,
                                        u32 rows, u32 cols, u32 block_bytes, u32 block_items, u32 kind,
                                        const u32 *codebooks, u32 q8_1) {
    // Each 32-lane warp handles one output row. Invalid rows exit by full warp.
    const u32 row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const u32 lane = threadIdx.x % 32;
    if (row >= rows) return;

    float sum = 0;
    if (kind == F32) {
        const float *values = reinterpret_cast<const float *>(weights) + u64(row) * cols;
        for (u32 col = lane; col < cols; col += 32) {
            sum += values[col] * input[col];
        }
    } else {
        const u32 blocks = cols / block_items;
        const u8 *start = weights + u64(row) * blocks * block_bytes;
        if (q8_1) {
            sum = affine_partial(start, input, cols, block_bytes, kind, lane);
        } else {
            for (u32 i = 0; i < blocks; ++i) {
                const u8 *block = start + i * block_bytes;
                const float *x = input + i * block_items;
                if (kind >= MXFP4 && kind <= Q2_0) {
                    for (u32 j = lane; j < block_items; j += 32) {
                        sum += compact_weight(block, j, kind) * x[j];
                    }
                } else {
                    sum += block_items == 32 ? dot_block_32(block, x, lane, kind)
                                             : dot_block_256(block, x, lane, kind, codebooks);
                }
            }
        }
    }
    for (u32 step = 16; step > 0; step /= 2) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;"
            : "=f"(other) : "f"(sum), "r"(step));
        sum += other;
    }
    if (lane == 0) output[row] = sum;
}

#include "attention.h"
