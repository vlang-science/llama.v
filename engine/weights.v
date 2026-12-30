module engine

import encoding.binary
import math
import simd
import vtl

const quant_block_size = 32
const q4_block_bytes = 18
const q8_block_bytes = 34

// Values correspond to enum ggml_type in GGUF and the Metal shader.
enum WeightKind {
	fp32    = 0
	fp16    = 1
	q4_0    = 2
	q4_1    = 3
	q5_0    = 6
	q5_1    = 7
	q8_0    = 8
	q8_1    = 9
	q2_k    = 10
	q3_k    = 11
	q4_k    = 12
	q5_k    = 13
	q6_k    = 14
	q8_k    = 15
	iq2_xxs = 16
	iq2_xs  = 17
	iq3_xxs = 18
	iq1_s   = 19
	iq4_nl  = 20
	iq3_s   = 21
	iq2_s   = 22
	iq4_xs  = 23
	int8    = 24
	int16   = 25
	int32   = 26
	int64   = 27
	fp64    = 28
	iq1_m   = 29
	bf16    = 30
	tq1_0   = 34
	tq2_0   = 35
	mxfp4   = 39
	nvfp4   = 40
	q1_0    = 41
	q2_0    = 42
	f8_e4m3 = 43
}

fn (kind WeightKind) is_quantized() bool {
	return kind.block_elements() > 1
}

fn (kind WeightKind) block_elements() int {
	return match kind {
		.fp32, .fp16, .bf16, .f8_e4m3, .int8, .int16, .int32, .int64, .fp64 { 1 }
		.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl, .mxfp4 { quant_block_size }
		.q2_0, .nvfp4 { 64 }
		.q1_0 { 128 }
		.q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k, .iq1_s, .iq1_m, .iq2_xxs, .iq2_xs, .iq2_s,
		.iq3_xxs,
		.iq3_s, .iq4_xs, .tq1_0, .tq2_0 {
			256
		}
	}
}

fn (kind WeightKind) block_bytes() int {
	return match kind {
		.fp32, .int32 { 4 }
		.f8_e4m3, .int8 { 1 }
		.fp16, .bf16, .int16 { 2 }
		.fp64, .int64 { 8 }
		.q4_0 { q4_block_bytes }
		.q8_0 { q8_block_bytes }
		.q8_1 { 36 }
		.q4_1 { 20 }
		.q5_0 { 22 }
		.q5_1 { 24 }
		.q2_k { 84 }
		.q3_k { 110 }
		.q4_k { 144 }
		.q5_k { 176 }
		.q6_k { 210 }
		.q8_k { 292 }
		.iq1_s { 50 }
		.iq1_m { 56 }
		.iq2_xxs { 66 }
		.iq2_xs { 74 }
		.iq2_s { 82 }
		.iq3_xxs { 98 }
		.iq3_s { 110 }
		.iq4_nl { 18 }
		.iq4_xs { 136 }
		.tq1_0 { 54 }
		.tq2_0 { 66 }
		.mxfp4 { 17 }
		.nvfp4 { 36 }
		.q1_0, .q2_0 { 18 }
	}
}

fn (kind WeightKind) is_auxiliary() bool {
	return kind in [.q8_1, .q8_k, .int8, .int16, .int32, .int64, .fp64]
}

fn (kind WeightKind) needs_weight_scale() bool {
	return kind in [.nvfp4, .f8_e4m3]
}

fn (kind WeightKind) uses_compact_block() bool {
	return kind in [.mxfp4, .nvfp4, .q1_0, .q2_0]
}

fn (kind WeightKind) is_ternary() bool {
	return kind in [.tq1_0, .tq2_0]
}

fn (kind WeightKind) uses_iq_codebook() bool {
	return kind in [.iq1_s, .iq1_m, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s]
}

fn (kind WeightKind) is_iq3() bool {
	return kind in [.iq3_xxs, .iq3_s]
}

@[heap]
struct WeightMatrix {
	rows   int
	cols   int
	kind   WeightKind
	dense  &vtl.Tensor[f32] = unsafe { nil }
	packed []u8
mut:
	name   string
	expert int
	scales []f32
}

fn matrix_from_weights(data []u8, kind WeightKind, rows int, cols int) &WeightMatrix {
	if kind.is_quantized() {
		return &WeightMatrix{ rows: rows, cols: cols, kind: kind, packed: data }
	}
	mut dense := vtl.zeros[f32]([rows, cols])
	decode_weights(data, kind, mut dense.data.data)
	return &WeightMatrix{ rows: rows, cols: cols, kind: kind, dense: dense }
}

fn (w &WeightMatrix) check_input(input []f32) ! {
	if input.len != w.cols {
		return error('projection expects ${w.cols} input values, got ${input.len}')
	}
}

fn (w &WeightMatrix) row(index int) []f32 {
	mut out := []f32{len: w.cols}
	w.row_into(index, mut out)
	return out
}

@[direct_array_access]
fn (w &WeightMatrix) row_into(index int, mut out []f32) {
	if !w.kind.is_quantized() {
		offset := index * w.cols
		unsafe {
			C.memcpy(out.data, &f32(w.dense.data.data.data) + offset, uint(w.cols) * sizeof(f32))
		}
		return
	}
	stride := w.cols / w.kind.block_elements() * w.kind.block_bytes()
	offset := index * stride
	decode_weights(w.packed[offset..offset + stride], w.kind, mut out)
}

@[direct_array_access]
fn (w &WeightMatrix) apply_scales(mut output []f32) {
	if w.scales.len == 0 {
		return
	}
	if w.scales.len == 1 {
		scale := w.scales[0]
		s_v := simd.splat_f32x8(scale)
		mut i := 0
		for ; i + 8 <= output.len; i += 8 {
			(simd.load_f32x8_at(output, i) * s_v).store_at(mut output, i)
		}
		for ; i < output.len; i++ {
			output[i] *= scale
		}
	} else {
		n := w.scales.len
		mut i := 0
		for ; i + 8 <= n; i += 8 {
			(simd.load_f32x8_at(output, i) * simd.load_f32x8_at(w.scales, i)).store_at(mut output,
				i)
		}
		for ; i < n; i++ {
			output[i] *= w.scales[i]
		}
	}
}

const f16_lut = build_f16_lut()

fn build_f16_lut() []f32 {
	mut table := []f32{len: 65536}
	for i in 0 .. 65536 {
		table[i] = half_to_float_scalar(u16(i))
	}
	return table
}

@[inline]
fn half_to_float_scalar(bits u16) f32 {
	sign := u32(bits & 0x8000) << 16
	exp := u32(bits >> 10) & 31
	mantissa := u32(bits & 1023)
	return match exp {
		0 {
			// Binary16 subnormals are mantissa * 2^-24.
			magnitude := f32(mantissa) * f32(1.0 / 16777216.0)
			math.f32_from_bits(math.f32_bits(magnitude) | sign)
		}
		31 { math.f32_from_bits(sign | 0x7f800000 | (mantissa << 13)) }
		else { math.f32_from_bits(sign | ((exp + 112) << 23) | (mantissa << 13)) }
	}
}

@[direct_array_access; inline; noalloc]
fn half_to_float(bits u16) f32 {
	return f16_lut[bits]
}

@[inline]
fn float_to_half(value f32) u16 {
	bits := math.f32_bits(value)
	sign := u16((bits >> 16) & 0x8000)
	exponent := int((bits >> 23) & 255)
	mantissa := bits & 0x7fffff
	if exponent >= 143 {
		if exponent == 255 && mantissa != 0 {
			return sign | 0x7e00 | u16(mantissa >> 13)
		}
		return sign | 0x7c00
	}
	if exponent < 102 {
		return sign
	}
	if exponent < 113 {
		// Include the leading bit before rounding into a binary16 subnormal.
		shift := 126 - exponent
		fraction := mantissa | 0x800000
		bias := ((u32(1) << (shift - 1)) - 1) + ((fraction >> shift) & 1)
		return sign | u16((fraction + bias) >> shift)
	}
	// Round ties to even. An overflowing mantissa carries into the exponent.
	rounded := (mantissa + 0x0fff + ((mantissa >> 13) & 1)) >> 13
	return sign | u16((u32(exponent - 112) << 10) + rounded)
}

fn decode_weights(data []u8, kind WeightKind, mut out []f32) {
	match kind {
		.fp32 {
			for i in 0 .. out.len {
				out[i] = math.f32_from_bits(binary.little_endian_u32_at(data, i * 4))
			}
		}
		.fp16 {
			for i in 0 .. out.len {
				out[i] = half_to_float(binary.little_endian_u16_at(data, i * 2))
			}
		}
		.bf16 {
			for i in 0 .. out.len {
				bits := u32(binary.little_endian_u16_at(data, i * 2)) << 16
				out[i] = math.f32_from_bits(bits)
			}
		}
		.f8_e4m3 {
			for i in 0 .. out.len {
				out[i] = fp8_e4m3_to_float(data[i])
			}
		}
		.q4_0 {
			for block in 0 .. out.len / quant_block_size {
				base := block * kind.block_bytes()
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. quant_block_size / 2 {
					packed := data[base + 2 + i]
					out[block * quant_block_size + i] = scale * f32(int(packed & 15) - 8)
					out[block * quant_block_size + quant_block_size / 2 + i] = scale * f32(int(packed >> 4) - 8)
				}
			}
		}
		.q8_0 {
			for block in 0 .. out.len / quant_block_size {
				base := block * kind.block_bytes()
				scale := half_to_float(binary.little_endian_u16_at(data, base))
				for i in 0 .. quant_block_size {
					out[block * quant_block_size + i] = scale * f32(i8(data[base + 2 + i]))
				}
			}
		}
		.q4_1, .q5_0, .q5_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs,
		.mxfp4, .nvfp4, .q1_0, .q2_0, .tq1_0, .tq2_0, .iq1_s, .iq1_m, .iq2_xxs, .iq2_xs, .iq2_s,
		.iq3_xxs, .iq3_s {
			for block in 0 .. out.len / kind.block_elements() {
				decode_quant_block(data, block * kind.block_bytes(), kind, mut out, block * kind.block_elements())
			}
		}
		.q8_1, .q8_k, .int8, .int16, .int32, .int64, .fp64 {
			panic('internal error: decoding GGML auxiliary tensor ${kind} as model weights')
		}
	}
}
