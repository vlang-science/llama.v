module engine

import encoding.binary
import math
import simd
import sync

const iq4_values = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]!

struct LinearQuantBlock {
	scale   f32
	bias    f32
	high    u32
	nibbles int
}

@[direct_array_access; inline]
fn linear_quant_block(data []u8, start int, kind WeightKind) LinearQuantBlock {
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	if kind == .q4_1 {
		return LinearQuantBlock{
			scale:   scale
			bias:    half_to_float(binary.little_endian_u16_at(data, start + 2))
			nibbles: start + 4
		}
	}
	signed := kind == .q5_0
	high_offset := start + if signed { 2 } else { 4 }
	return LinearQuantBlock{
		scale:   scale
		bias:    if signed {
			-16 * scale
		} else {
			half_to_float(binary.little_endian_u16_at(data, start + 2))
		}
		high:    binary.little_endian_u32_at(data, high_offset)
		nibbles: high_offset + 4
	}
}

@[direct_array_access; inline]
fn (block LinearQuantBlock) quant(data []u8, lane int) int {
	packed := data[block.nibbles + lane % 16]
	low := u32((packed >> (4 * (lane / 16))) & 15)
	return int(low | (((block.high >> lane) & 1) << 4))
}

@[inline]
fn (block LinearQuantBlock) weight(data []u8, lane int) f32 {
	return block.scale * f32(block.quant(data, lane)) + block.bias
}

// Q2_K and Q3_K apply per-group scales over 16 consecutive values.
struct SmallKGroup {
	scale     int
	minimum   int
	quants    int
	shift     int
	signs     int
	sign_mask u8
}

@[direct_array_access; inline]
fn small_k_group(data []u8, start int, kind WeightKind, group int) SmallKGroup {
	lane := group % 2 * 16
	plane := group / 2
	quants := start + group / 8 * 32 + lane
	shift := 2 * (plane % 4)
	if kind == .q2_k {
		scales := data[start + group]
		return SmallKGroup{
			scale:   int(scales & 15)
			minimum: int(scales >> 4)
			quants:  quants + 16
			shift:   shift
		}
	}
	// Four low bits and two high bits encode the signed scale with bias 32.
	low_scale := (data[start + 96 + group % 8] >> (4 * (group / 8))) & 15
	high_scale := (data[start + 104 + group % 4] >> (2 * (group / 4))) & 3
	return SmallKGroup{
		scale:     int(low_scale | (high_scale << 4)) - 32
		quants:    quants + 32
		shift:     shift
		signs:     start + lane
		sign_mask: u8(1 << plane)
	}
}

@[direct_array_access; inline]
fn (group SmallKGroup) quant(data []u8, lane int) int {
	mut value := int((data[group.quants + lane] >> group.shift) & 3)
	if group.sign_mask != 0 && (data[group.signs + lane] & group.sign_mask) == 0 {
		value -= 4
	}
	return value
}

@[direct_array_access; inline]
fn small_k_scales(data []u8, start int, kind WeightKind) (f32, f32) {
	if kind == .q2_k {
		return half_to_float(binary.little_endian_u16_at(data, start + 80)), half_to_float(binary.little_endian_u16_at(data, start +
			82))
	}
	return half_to_float(binary.little_endian_u16_at(data, start + 108)), 0
}

@[direct_array_access; inline]
fn iq4_group(data []u8, start int, kind WeightKind, group int) (int, int) {
	if kind == .iq4_nl {
		return start + 2, 1
	}
	low := (data[start + 4 + group / 2] >> (4 * (group % 2))) & 15
	high := (binary.little_endian_u16_at(data, start + 2) >> (2 * group)) & 3
	return start + 8 + group * 16, int(u16(low) | (high << 4)) - 32
}

@[direct_array_access; inline]
fn iq4_quant(data []u8, start int, lane int) int {
	code := (data[start + lane % 16] >> (4 * (lane / 16))) & 15
	return iq4_values[code]
}

@[direct_array_access]
fn decode_quant_block(data []u8, start int, kind WeightKind, mut output []f32, dest int) {
	if kind in [.iq1_s, .iq1_m] {
		decode_iq1_block(data, start, kind, mut output, dest)
		return
	}
	if kind.uses_iq_codebook() {
		decode_iq_block(data, start, kind, mut output, dest)
		return
	}
	if kind.is_ternary() {
		scale := ternary_scale(data, start, kind)
		for lane in 0 .. kind.block_elements() {
			output[dest + lane] = scale * f32(ternary_value(data, start, kind, lane))
		}
		return
	}
	if kind.uses_compact_block() {
		group_width := kind.compact_group_width()
		for group in 0 .. kind.block_elements() / group_width {
			scale := compact_scale(kind, data, start, group)
			first := group * group_width
			for lane in first .. first + group_width {
				output[dest + lane] = scale * f32(compact_value(kind, data, start, lane))
			}
		}
		return
	}
	if kind in [.iq4_nl, .iq4_xs] {
		d := half_to_float(binary.little_endian_u16_at(data, start))
		for group in 0 .. kind.block_elements() / 32 {
			quants, local_scale := iq4_group(data, start, kind, group)
			scale := d * f32(local_scale)
			for lane in 0 .. 32 {
				output[dest + group * 32 + lane] = scale * f32(iq4_quant(data, quants, lane))
			}
		}
		return
	}
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			output[dest + lane] = block.weight(data, lane)
		}
		return
	}
	if kind in [.q2_k, .q3_k] {
		scale, minimum := small_k_scales(data, start, kind)
		for group in 0 .. 16 {
			packed := small_k_group(data, start, kind, group)
			d := scale * f32(packed.scale)
			m := minimum * f32(packed.minimum)
			for lane in 0 .. 16 {
				output[dest + group * 16 + lane] = d * f32(packed.quant(data, lane)) - m
			}
		}
		return
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			for lane in 0 .. 32 {
				local_scale := f32(i8(data[start + 192 + group * 2 + lane / 16])) * scale
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				output[dest + group * 32 + lane] = local_scale * f32(value - 32)
			}
		}
		return
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		for lane in 0 .. 32 {
			packed := data[low + (group / 2) * 32 + lane]
			mut value := (packed >> (4 * (group % 2))) & 15
			if kind == .q5_k {
				value |= ((data[start + 16 + lane] >> group) & 1) << 4
			}
			output[dest + group * 32 + lane] = scale * f32(local_scale) * f32(value) - minimum * f32(local_min)
		}
	}
}

@[direct_array_access]
fn dot_quant_block(data []u8, start int, kind WeightKind, input []f32, col int) f32 {
	if kind in [.iq1_s, .iq1_m] {
		return dot_iq1_block(data, start, kind, input, col)
	}
	if kind.uses_iq_codebook() {
		return dot_iq_block(data, start, kind, input, col)
	}
	mut sum := f32(0)
	if kind.is_ternary() {
		scale := ternary_scale(data, start, kind)
		for lane in 0 .. kind.block_elements() {
			sum += (scale * f32(ternary_value(data, start, kind, lane))) * input[col + lane]
		}
		return sum
	}
	if kind.uses_compact_block() {
		group_width := kind.compact_group_width()
		for group in 0 .. kind.block_elements() / group_width {
			scale := compact_scale(kind, data, start, group)
			first := group * group_width
			for lane in first .. first + group_width {
				sum += scale * f32(compact_value(kind, data, start, lane)) * input[col + lane]
			}
		}
		return sum
	}
	if kind in [.iq4_nl, .iq4_xs] {
		d := half_to_float(binary.little_endian_u16_at(data, start))
		for group in 0 .. kind.block_elements() / 32 {
			quants, local_scale := iq4_group(data, start, kind, group)
			scale := d * f32(local_scale)
			for lane in 0 .. 32 {
				sum += (scale * f32(iq4_quant(data, quants, lane))) * input[col + group * 32 + lane]
			}
		}
		return sum
	}
	if kind.block_elements() == quant_block_size {
		block := linear_quant_block(data, start, kind)
		for lane in 0 .. quant_block_size {
			sum += block.weight(data, lane) * input[col + lane]
		}
		return sum
	}
	if kind in [.q2_k, .q3_k] {
		scale, minimum := small_k_scales(data, start, kind)
		for group in 0 .. 16 {
			packed := small_k_group(data, start, kind, group)
			d := scale * f32(packed.scale)
			m := minimum * f32(packed.minimum)
			for lane in 0 .. 16 {
				sum += (d * f32(packed.quant(data, lane)) - m) * input[col + group * 16 + lane]
			}
		}
		return sum
	}
	if kind == .q6_k {
		scale := half_to_float(binary.little_endian_u16_at(data, start + 208))
		for group in 0 .. 8 {
			half := group / 4
			low := start + half * 64 + (group % 2) * 32
			high := start + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			in_base := col + group * 32
			scale_lo := f32(i8(data[start + 192 + group * 2])) * scale
			scale_hi := f32(i8(data[start + 192 + group * 2 + 1])) * scale
			for lane in 0 .. 16 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_lo * f32(value - 32)) * input[in_base + lane]
			}
			for lane in 16 .. 32 {
				value := int((data[low + lane] >> shift) & 15) | (int((data[high + lane] >> high_shift) & 3) << 4)
				sum += (scale_hi * f32(value - 32)) * input[in_base + lane]
			}
		}
		return sum
	}
	scale := half_to_float(binary.little_endian_u16_at(data, start))
	minimum := half_to_float(binary.little_endian_u16_at(data, start + 2))
	low := start + if kind == .q5_k { 48 } else { 16 }
	for group in 0 .. 8 {
		local_scale, local_min := if group < 4 {
			data[start + 4 + group] & 63, data[start + 8 + group] & 63
		} else {
			packed := data[start + 8 + group]
			sc := (packed & 15) | ((data[start + group] >> 6) << 4)
			mn := (packed >> 4) | ((data[start + 4 + group] >> 6) << 4)
			sc, mn
		}
		d_scale := scale * f32(local_scale)
		d_min := minimum * f32(local_min)
		low_base := low + (group / 2) * 32
		shift := 4 * (group % 2)
		in_base := col + group * 32
		if kind == .q5_k {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := ((packed >> shift) & 15) | (((data[start + 16 + lane] >> group) & 1) << 4)
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		} else {
			for lane in 0 .. 32 {
				packed := data[low_base + lane]
				value := (packed >> shift) & 15
				sum += (d_scale * f32(value) - d_min) * input[in_base + lane]
			}
		}
	}
	return sum
}

@[direct_array_access]
fn project_quant_blocks_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	width := kind.block_elements()
	stride := kind.block_bytes()
	row_bytes := (input.len / width) * stride
	mut offset := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += width {
			sum += dot_quant_block(data, offset, kind, input, col)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

// The loader verifies that each row has complete blocks. The projector checks
// the input width before calling these kernels.
@[direct_array_access]
fn project_q8_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q8_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(input.data) }
	mut row := row_start
	for ; row + 4 <= row_end; row += 4 {
		mut b0 := row * row_bytes
		mut b1 := b0 + row_bytes
		mut b2 := b1 + row_bytes
		mut b3 := b2 + row_bytes
		mut s0 := f32(0)
		mut s1 := f32(0)
		mut s2 := f32(0)
		mut s3 := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			sc0 := half_to_float(binary.little_endian_u16_at(data, b0))
			sc1 := half_to_float(binary.little_endian_u16_at(data, b1))
			sc2 := half_to_float(binary.little_endian_u16_at(data, b2))
			sc3 := half_to_float(binary.little_endian_u16_at(data, b3))
			mut a0 := simd.splat_f32x8(0)
			mut a1 := simd.splat_f32x8(0)
			mut a2 := simd.splat_f32x8(0)
			mut a3 := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size; j += 8 {
				xv := load_f32x8_ptr(unsafe { xp + col + j })
				unsafe {
					p0 := dp + b0 + 2 + j
					p1 := dp + b1 + 2 + j
					p2 := dp + b2 + 2 + j
					p3 := dp + b3 + 2 + j
					w0 := simd.f32x8(f32(i8(p0[0])), f32(i8(p0[1])), f32(i8(p0[2])), f32(i8(p0[3])),
						f32(i8(p0[4])), f32(i8(p0[5])), f32(i8(p0[6])), f32(i8(p0[7])))
					w1 := simd.f32x8(f32(i8(p1[0])), f32(i8(p1[1])), f32(i8(p1[2])), f32(i8(p1[3])),
						f32(i8(p1[4])), f32(i8(p1[5])), f32(i8(p1[6])), f32(i8(p1[7])))
					w2 := simd.f32x8(f32(i8(p2[0])), f32(i8(p2[1])), f32(i8(p2[2])), f32(i8(p2[3])),
						f32(i8(p2[4])), f32(i8(p2[5])), f32(i8(p2[6])), f32(i8(p2[7])))
					w3 := simd.f32x8(f32(i8(p3[0])), f32(i8(p3[1])), f32(i8(p3[2])), f32(i8(p3[3])),
						f32(i8(p3[4])), f32(i8(p3[5])), f32(i8(p3[6])), f32(i8(p3[7])))
					a0 = a0 + w0 * xv
					a1 = a1 + w1 * xv
					a2 = a2 + w2 * xv
					a3 = a3 + w3 * xv
				}
			}
			s0 += sc0 * a0.sum()
			s1 += sc1 * a1.sum()
			s2 += sc2 * a2.sum()
			s3 += sc3 * a3.sum()
			b0 += q8_block_bytes
			b1 += q8_block_bytes
			b2 += q8_block_bytes
			b3 += q8_block_bytes
		}
		unsafe {
			out_ptr[row] = s0
			out_ptr[row + 1] = s1
			out_ptr[row + 2] = s2
			out_ptr[row + 3] = s3
		}
	}
	mut block := row * row_bytes
	for ; row < row_end; row++ {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut acc := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size; j += 8 {
				unsafe {
					p := dp + block + 2 + j
					w := simd.f32x8(f32(i8(p[0])), f32(i8(p[1])), f32(i8(p[2])), f32(i8(p[3])),
						f32(i8(p[4])), f32(i8(p[5])), f32(i8(p[6])), f32(i8(p[7])))
					acc = acc + w * load_f32x8_ptr(xp + col + j)
				}
			}
			sum += scale * acc.sum()
			block += q8_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

@[direct_array_access]
fn project_q4_0_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	row_bytes := (input.len / quant_block_size) * q4_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(input.data) }
	mut row := row_start
	for ; row + 4 <= row_end; row += 4 {
		mut b0 := row * row_bytes
		mut b1 := b0 + row_bytes
		mut b2 := b1 + row_bytes
		mut b3 := b2 + row_bytes
		mut s0 := f32(0)
		mut s1 := f32(0)
		mut s2 := f32(0)
		mut s3 := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			sc0 := half_to_float(binary.little_endian_u16_at(data, b0))
			sc1 := half_to_float(binary.little_endian_u16_at(data, b1))
			sc2 := half_to_float(binary.little_endian_u16_at(data, b2))
			sc3 := half_to_float(binary.little_endian_u16_at(data, b3))
			mut lo0 := simd.splat_f32x8(0)
			mut hi0 := simd.splat_f32x8(0)
			mut lo1 := simd.splat_f32x8(0)
			mut hi1 := simd.splat_f32x8(0)
			mut lo2 := simd.splat_f32x8(0)
			mut hi2 := simd.splat_f32x8(0)
			mut lo3 := simd.splat_f32x8(0)
			mut hi3 := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size / 2; j += 8 {
				x_lo := load_f32x8_ptr(unsafe { xp + col + j })
				x_hi := load_f32x8_ptr(unsafe { xp + col + quant_block_size / 2 + j })
				unsafe {
					p0 := dp + b0 + 2 + j
					lo0 = lo0 + simd.f32x8(f32(int(p0[0] & 15) - 8), f32(int(p0[1] & 15) - 8),
						f32(int(p0[2] & 15) - 8), f32(int(p0[3] & 15) - 8),
						f32(int(p0[4] & 15) - 8), f32(int(p0[5] & 15) - 8),
						f32(int(p0[6] & 15) - 8), f32(int(p0[7] & 15) - 8)) * x_lo
					hi0 = hi0 + simd.f32x8(f32(int(p0[0] >> 4) - 8), f32(int(p0[1] >> 4) - 8),
						f32(int(p0[2] >> 4) - 8), f32(int(p0[3] >> 4) - 8),
						f32(int(p0[4] >> 4) - 8), f32(int(p0[5] >> 4) - 8),
						f32(int(p0[6] >> 4) - 8), f32(int(p0[7] >> 4) - 8)) * x_hi

					p1 := dp + b1 + 2 + j
					lo1 = lo1 + simd.f32x8(f32(int(p1[0] & 15) - 8), f32(int(p1[1] & 15) - 8),
						f32(int(p1[2] & 15) - 8), f32(int(p1[3] & 15) - 8),
						f32(int(p1[4] & 15) - 8), f32(int(p1[5] & 15) - 8),
						f32(int(p1[6] & 15) - 8), f32(int(p1[7] & 15) - 8)) * x_lo
					hi1 = hi1 + simd.f32x8(f32(int(p1[0] >> 4) - 8), f32(int(p1[1] >> 4) - 8),
						f32(int(p1[2] >> 4) - 8), f32(int(p1[3] >> 4) - 8),
						f32(int(p1[4] >> 4) - 8), f32(int(p1[5] >> 4) - 8),
						f32(int(p1[6] >> 4) - 8), f32(int(p1[7] >> 4) - 8)) * x_hi

					p2 := dp + b2 + 2 + j
					lo2 = lo2 + simd.f32x8(f32(int(p2[0] & 15) - 8), f32(int(p2[1] & 15) - 8),
						f32(int(p2[2] & 15) - 8), f32(int(p2[3] & 15) - 8),
						f32(int(p2[4] & 15) - 8), f32(int(p2[5] & 15) - 8),
						f32(int(p2[6] & 15) - 8), f32(int(p2[7] & 15) - 8)) * x_lo
					hi2 = hi2 + simd.f32x8(f32(int(p2[0] >> 4) - 8), f32(int(p2[1] >> 4) - 8),
						f32(int(p2[2] >> 4) - 8), f32(int(p2[3] >> 4) - 8),
						f32(int(p2[4] >> 4) - 8), f32(int(p2[5] >> 4) - 8),
						f32(int(p2[6] >> 4) - 8), f32(int(p2[7] >> 4) - 8)) * x_hi

					p3 := dp + b3 + 2 + j
					lo3 = lo3 + simd.f32x8(f32(int(p3[0] & 15) - 8), f32(int(p3[1] & 15) - 8),
						f32(int(p3[2] & 15) - 8), f32(int(p3[3] & 15) - 8),
						f32(int(p3[4] & 15) - 8), f32(int(p3[5] & 15) - 8),
						f32(int(p3[6] & 15) - 8), f32(int(p3[7] & 15) - 8)) * x_lo
					hi3 = hi3 + simd.f32x8(f32(int(p3[0] >> 4) - 8), f32(int(p3[1] >> 4) - 8),
						f32(int(p3[2] >> 4) - 8), f32(int(p3[3] >> 4) - 8),
						f32(int(p3[4] >> 4) - 8), f32(int(p3[5] >> 4) - 8),
						f32(int(p3[6] >> 4) - 8), f32(int(p3[7] >> 4) - 8)) * x_hi
				}
			}
			s0 += sc0 * (lo0.sum() + hi0.sum())
			s1 += sc1 * (lo1.sum() + hi1.sum())
			s2 += sc2 * (lo2.sum() + hi2.sum())
			s3 += sc3 * (lo3.sum() + hi3.sum())
			b0 += q4_block_bytes
			b1 += q4_block_bytes
			b2 += q4_block_bytes
			b3 += q4_block_bytes
		}
		unsafe {
			out_ptr[row] = s0
			out_ptr[row + 1] = s1
			out_ptr[row + 2] = s2
			out_ptr[row + 3] = s3
		}
	}
	mut block := row * row_bytes
	for ; row < row_end; row++ {
		mut sum := f32(0)
		for col := 0; col < input.len; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(data, block))
			mut low_acc := simd.splat_f32x8(0)
			mut high_acc := simd.splat_f32x8(0)
			for j := 0; j < quant_block_size / 2; j += 8 {
				unsafe {
					p := dp + block + 2 + j
					w_low := simd.f32x8(f32(int(p[0] & 15) - 8), f32(int(p[1] & 15) - 8),
						f32(int(p[2] & 15) - 8), f32(int(p[3] & 15) - 8),
						f32(int(p[4] & 15) - 8), f32(int(p[5] & 15) - 8),
						f32(int(p[6] & 15) - 8), f32(int(p[7] & 15) - 8))
					w_high := simd.f32x8(f32(int(p[0] >> 4) - 8), f32(int(p[1] >> 4) - 8),
						f32(int(p[2] >> 4) - 8), f32(int(p[3] >> 4) - 8),
						f32(int(p[4] >> 4) - 8), f32(int(p[5] >> 4) - 8),
						f32(int(p[6] >> 4) - 8), f32(int(p[7] >> 4) - 8))
					low_acc = low_acc + w_low * load_f32x8_ptr(xp + col + j)
					high_acc = high_acc + w_high * load_f32x8_ptr(xp + col + quant_block_size / 2 + j)
				}
			}
			sum += scale * (low_acc.sum() + high_acc.sum())
			block += q4_block_bytes
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

@[direct_array_access]
fn project_q4_k_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	stride := 144
	row_bytes := (input.len / 256) * stride
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(input.data) }
	mut offset := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += 256 {
			scale := half_to_float(binary.little_endian_u16_at(data, offset))
			minimum := half_to_float(binary.little_endian_u16_at(data, offset + 2))
			low := offset + 16
			for group in 0 .. 8 {
				local_scale, local_min := if group < 4 {
					data[offset + 4 + group] & 63, data[offset + 8 + group] & 63
				} else {
					packed := data[offset + 8 + group]
					sc := (packed & 15) | ((data[offset + group] >> 6) << 4)
					mn := (packed >> 4) | ((data[offset + 4 + group] >> 6) << 4)
					sc, mn
				}
				d_scale := scale * f32(local_scale)
				d_min := minimum * f32(local_min)
				low_base := low + (group / 2) * 32
				in_base := col + group * 32
				mut acc_val := simd.splat_f32x8(0)
				mut acc_x := simd.splat_f32x8(0)
				if group % 2 == 0 {
					for j := 0; j < 32; j += 8 {
						unsafe {
							p := dp + low_base + j
							w := simd.f32x8(f32(p[0] & 15), f32(p[1] & 15), f32(p[2] & 15),
								f32(p[3] & 15), f32(p[4] & 15), f32(p[5] & 15), f32(p[6] & 15),
								f32(p[7] & 15))
							xv := load_f32x8_ptr(xp + in_base + j)
							acc_val = acc_val + w * xv
							acc_x = acc_x + xv
						}
					}
				} else {
					for j := 0; j < 32; j += 8 {
						unsafe {
							p := dp + low_base + j
							w := simd.f32x8(f32(p[0] >> 4), f32(p[1] >> 4), f32(p[2] >> 4),
								f32(p[3] >> 4), f32(p[4] >> 4), f32(p[5] >> 4), f32(p[6] >> 4),
								f32(p[7] >> 4))
							xv := load_f32x8_ptr(xp + in_base + j)
							acc_val = acc_val + w * xv
							acc_x = acc_x + xv
						}
					}
				}
				sum += d_scale * acc_val.sum() - d_min * acc_x.sum()
			}
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

@[direct_array_access]
fn project_q6_k_range(data []u8, input []f32, out_ptr &f32, row_start int, row_end int) {
	stride := 210
	row_bytes := (input.len / 256) * stride
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(input.data) }
	mut offset := row_start * row_bytes
	for row in row_start .. row_end {
		mut sum := f32(0)
		for col := 0; col < input.len; col += 256 {
			scale := half_to_float(binary.little_endian_u16_at(data, offset + 208))
			for group in 0 .. 8 {
				half := group / 4
				low := offset + half * 64 + (group % 2) * 32
				high := offset + 128 + half * 32
				shift := 4 * (group % 4 / 2)
				high_shift := 2 * (group % 4)
				in_base := col + group * 32
				scale_lo := f32(i8(data[offset + 192 + group * 2])) * scale
				scale_hi := f32(i8(data[offset + 192 + group * 2 + 1])) * scale
				mut acc_lo := simd.splat_f32x8(0)
				for j := 0; j < 16; j += 8 {
					unsafe {
						lp := dp + low + j
						hp := dp + high + j
						w := simd.f32x8(
							f32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
						)
						acc_lo = acc_lo + w * load_f32x8_ptr(xp + in_base + j)
					}
				}
				mut acc_hi := simd.splat_f32x8(0)
				for j := 16; j < 32; j += 8 {
					unsafe {
						lp := dp + low + j
						hp := dp + high + j
						w := simd.f32x8(
							f32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
							f32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
						)
						acc_hi = acc_hi + w * load_f32x8_ptr(xp + in_base + j)
					}
				}
				sum += scale_lo * acc_lo.sum() + scale_hi * acc_hi.sum()
			}
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_quantized_range(data []u8, kind WeightKind, input []f32, out_ptr &f32, row_start int, row_end int) {
	match kind {
		.q4_0 { project_q4_0_range(data, input, out_ptr, row_start, row_end) }
		.q8_0 { project_q8_0_range(data, input, out_ptr, row_start, row_end) }
		.q4_k { project_q4_k_range(data, input, out_ptr, row_start, row_end) }
		.q6_k { project_q6_k_range(data, input, out_ptr, row_start, row_end) }
		else { project_quant_blocks_range(data, kind, input, out_ptr, row_start, row_end) }
	}
}

fn projection_workers(rows int, cols int) int {
	return projection_workers_for(rows, cols, 0)
}

fn project_quantized_with_pool(data []u8, kind WeightKind, input []f32, mut output []f32, pool &ProjectionPool, thread_limit int) ! {
	workers := projection_workers_for(output.len, input.len, thread_limit)
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes_with_pool(output.len, workers, pool, fn [data, kind, input, out_ptr] (start int, end int) {
		project_quantized_range(data, kind, input, out_ptr, start, end)
	})!
}

fn project_quantized_with_workers(data []u8, kind WeightKind, input []f32, mut output []f32, requested_workers int) ! {
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(output.len, requested_workers, fn [data, kind, input, out_ptr] (start int, end int) {
		project_quantized_range(data, kind, input, out_ptr, start, end)
	})!
}

fn project_row_stripes(rows int, requested_workers int, project fn (int, int)) ! {
	project_row_stripes_with_pool(rows, requested_workers, unsafe { nil }, project)!
}

fn project_row_stripes_with_pool(rows int, requested_workers int, pool &ProjectionPool, project fn (int, int)) ! {
	if rows == 0 {
		return
	}
	workers := math.min(requested_workers, rows)
	if workers <= 1 {
		project(0, rows)
		return
	}
	if !isnil(pool) {
		mut p := unsafe { pool }
		p.execute(rows, workers, project)
		return
	}
	// Each worker owns a disjoint row stripe and writes only to out_ptr[row_start..row_end].
	sync.parallel_for(0, workers, fn [project, rows, workers] (worker int) {
		row_start := worker * rows / workers
		row_end := (worker + 1) * rows / workers
		project(row_start, row_end)
	}, workers: workers)
}

// Q8Row stores a single activation vector quantized into 32-element Q8_0 blocks
// alongside pre-widened i32 lanes for integer SIMD dot products.
pub struct Q8Row {
pub mut:
	quants     []i8
	quants_i32 []i32
	scales     []f32
}

// quantize_row_q8_0 quantizes an F32 activation vector into 32-element Q8_0 blocks
// for reuse across every row of a quantized projection.
pub fn quantize_row_q8_0(x []f32) !Q8Row {
	if x.len == 0 || x.len % quant_block_size != 0 {
		return error('quantize_row_q8_0 requires a non-empty length divisible by ${quant_block_size}')
	}
	mut row := Q8Row{}
	if !quantize_row_q8_0_into(x, mut row) {
		return error('quantize_row_q8_0 input contains non-finite values')
	}
	return row
}

@[direct_array_access]
fn quantize_row_q8_0_into(input []f32, mut row Q8Row) bool {
	if input.len == 0 || input.len % quant_block_size != 0 {
		return false
	}
	blocks := input.len / quant_block_size
	if row.quants.len != input.len {
		row.quants = []i8{len: input.len}
	}
	if row.quants_i32.len != input.len {
		row.quants_i32 = []i32{len: input.len}
	}
	if row.scales.len != blocks {
		row.scales = []f32{len: blocks}
	}
	xp := unsafe { &f32(input.data) }
	for block in 0 .. blocks {
		start := block * quant_block_size
		mut max_v := simd.splat_f32x8(0)
		for j := 0; j < quant_block_size; j += 8 {
			v := load_f32x8_ptr(unsafe { xp + start + j })
			max_v = max_v.maximum(v.abs())
		}
		peak := max_v.max()
		if math.is_nan(peak) || math.is_inf(peak, 0) {
			return false
		}
		scale := peak / f32(127)
		if scale == 0 {
			row.scales[block] = 0
			for i in start .. start + quant_block_size {
				row.quants[i] = 0
				row.quants_i32[i] = 0
			}
			continue
		}
		inverse := f32(1) / scale
		if math.is_inf(inverse, 0) {
			return false
		}
		row.scales[block] = half_to_float(float_to_half(scale))
		for i in start .. start + quant_block_size {
			q := i8(math.round_to_even(input[i] * inverse))
			row.quants[i] = q
			row.quants_i32[i] = i32(q)
		}
	}
	return true
}

fn q8_row_from_activations(input Q8Activations) Q8Row {
	mut q32 := []i32{len: input.quants.len}
	for i, v in input.quants {
		q32[i] = i32(v)
	}
	return Q8Row{
		quants:     input.quants
		quants_i32: q32
		scales:     input.scales
	}
}

// dot_q4_0_q8_0 computes the dot product of one Q4_0 weight row and a Q8_0
// quantized activation row using pure-V integer SIMD accumulation.
@[direct_array_access]
pub fn dot_q4_0_q8_0(weights []u8, offset int, blocks int, act &Q8Row) f32 {
	dp := unsafe { &u8(weights.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	mut b := offset
	mut sum := f32(0)
	for i in 0 .. blocks {
		w_scale := half_to_float(binary.little_endian_u16_at(weights, b))
		first := i * quant_block_size
		mut acc := simd.splat_i32x8(0)
		for j := 0; j < quant_block_size / 2; j += 8 {
			unsafe {
				p := dp + b + 2 + j
				w_lo := simd.i32x8(i32(int(p[0] & 15) - 8), i32(int(p[1] & 15) - 8),
					i32(int(p[2] & 15) - 8), i32(int(p[3] & 15) - 8), i32(int(p[4] & 15) - 8),
					i32(int(p[5] & 15) - 8), i32(int(p[6] & 15) - 8), i32(int(p[7] & 15) - 8))
				w_hi := simd.i32x8(i32(int(p[0] >> 4) - 8), i32(int(p[1] >> 4) - 8),
					i32(int(p[2] >> 4) - 8), i32(int(p[3] >> 4) - 8), i32(int(p[4] >> 4) - 8),
					i32(int(p[5] >> 4) - 8), i32(int(p[6] >> 4) - 8), i32(int(p[7] >> 4) - 8))
				acc = acc + w_lo * load_i32x8_ptr(xp + first + j)
				acc = acc + w_hi * load_i32x8_ptr(xp + first + quant_block_size / 2 + j)
			}
		}
		sum += (act.scales[i] * w_scale) * f32(acc.sum())
		b += q4_block_bytes
	}
	return sum
}

// dot_q8_0_q8_0 computes the dot product of one Q8_0 weight row and a Q8_0
// quantized activation row using pure-V integer SIMD accumulation.
@[direct_array_access]
pub fn dot_q8_0_q8_0(weights []u8, offset int, blocks int, act &Q8Row) f32 {
	dp := unsafe { &u8(weights.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	mut b := offset
	mut sum := f32(0)
	for i in 0 .. blocks {
		w_scale := half_to_float(binary.little_endian_u16_at(weights, b))
		first := i * quant_block_size
		mut acc := simd.splat_i32x8(0)
		for j := 0; j < quant_block_size; j += 8 {
			unsafe {
				p := dp + b + 2 + j
				wv := simd.i32x8(i32(i8(p[0])), i32(i8(p[1])), i32(i8(p[2])), i32(i8(p[3])),
					i32(i8(p[4])), i32(i8(p[5])), i32(i8(p[6])), i32(i8(p[7])))
				acc = acc + wv * load_i32x8_ptr(xp + first + j)
			}
		}
		sum += (act.scales[i] * w_scale) * f32(acc.sum())
		b += q8_block_bytes
	}
	return sum
}

@[direct_array_access]
fn project_q4_0_q8_0_range(data []u8, act &Q8Row, out_ptr &f32, row_start int, row_end int) {
	blocks := act.scales.len
	row_bytes := blocks * q4_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	mut row := row_start
	for ; row + 4 <= row_end; row += 4 {
		mut b0 := row * row_bytes
		mut b1 := b0 + row_bytes
		mut b2 := b1 + row_bytes
		mut b3 := b2 + row_bytes
		mut s0 := f32(0)
		mut s1 := f32(0)
		mut s2 := f32(0)
		mut s3 := f32(0)
		for i in 0 .. blocks {
			a_scale := act.scales[i]
			sc0 := a_scale * half_to_float(binary.little_endian_u16_at(data, b0))
			sc1 := a_scale * half_to_float(binary.little_endian_u16_at(data, b1))
			sc2 := a_scale * half_to_float(binary.little_endian_u16_at(data, b2))
			sc3 := a_scale * half_to_float(binary.little_endian_u16_at(data, b3))
			first := i * quant_block_size
			mut a0 := simd.splat_i32x8(0)
			mut a1 := simd.splat_i32x8(0)
			mut a2 := simd.splat_i32x8(0)
			mut a3 := simd.splat_i32x8(0)
			for j := 0; j < quant_block_size / 2; j += 8 {
				x_lo := load_i32x8_ptr(unsafe { xp + first + j })
				x_hi := load_i32x8_ptr(unsafe { xp + first + quant_block_size / 2 + j })
				unsafe {
					p0 := dp + b0 + 2 + j
					a0 = a0 + simd.i32x8(i32(int(p0[0] & 15) - 8), i32(int(p0[1] & 15) - 8),
						i32(int(p0[2] & 15) - 8), i32(int(p0[3] & 15) - 8),
						i32(int(p0[4] & 15) - 8), i32(int(p0[5] & 15) - 8),
						i32(int(p0[6] & 15) - 8), i32(int(p0[7] & 15) - 8)) * x_lo
					a0 = a0 + simd.i32x8(i32(int(p0[0] >> 4) - 8), i32(int(p0[1] >> 4) - 8),
						i32(int(p0[2] >> 4) - 8), i32(int(p0[3] >> 4) - 8),
						i32(int(p0[4] >> 4) - 8), i32(int(p0[5] >> 4) - 8),
						i32(int(p0[6] >> 4) - 8), i32(int(p0[7] >> 4) - 8)) * x_hi

					p1 := dp + b1 + 2 + j
					a1 = a1 + simd.i32x8(i32(int(p1[0] & 15) - 8), i32(int(p1[1] & 15) - 8),
						i32(int(p1[2] & 15) - 8), i32(int(p1[3] & 15) - 8),
						i32(int(p1[4] & 15) - 8), i32(int(p1[5] & 15) - 8),
						i32(int(p1[6] & 15) - 8), i32(int(p1[7] & 15) - 8)) * x_lo
					a1 = a1 + simd.i32x8(i32(int(p1[0] >> 4) - 8), i32(int(p1[1] >> 4) - 8),
						i32(int(p1[2] >> 4) - 8), i32(int(p1[3] >> 4) - 8),
						i32(int(p1[4] >> 4) - 8), i32(int(p1[5] >> 4) - 8),
						i32(int(p1[6] >> 4) - 8), i32(int(p1[7] >> 4) - 8)) * x_hi

					p2 := dp + b2 + 2 + j
					a2 = a2 + simd.i32x8(i32(int(p2[0] & 15) - 8), i32(int(p2[1] & 15) - 8),
						i32(int(p2[2] & 15) - 8), i32(int(p2[3] & 15) - 8),
						i32(int(p2[4] & 15) - 8), i32(int(p2[5] & 15) - 8),
						i32(int(p2[6] & 15) - 8), i32(int(p2[7] & 15) - 8)) * x_lo
					a2 = a2 + simd.i32x8(i32(int(p2[0] >> 4) - 8), i32(int(p2[1] >> 4) - 8),
						i32(int(p2[2] >> 4) - 8), i32(int(p2[3] >> 4) - 8),
						i32(int(p2[4] >> 4) - 8), i32(int(p2[5] >> 4) - 8),
						i32(int(p2[6] >> 4) - 8), i32(int(p2[7] >> 4) - 8)) * x_hi

					p3 := dp + b3 + 2 + j
					a3 = a3 + simd.i32x8(i32(int(p3[0] & 15) - 8), i32(int(p3[1] & 15) - 8),
						i32(int(p3[2] & 15) - 8), i32(int(p3[3] & 15) - 8),
						i32(int(p3[4] & 15) - 8), i32(int(p3[5] & 15) - 8),
						i32(int(p3[6] & 15) - 8), i32(int(p3[7] & 15) - 8)) * x_lo
					a3 = a3 + simd.i32x8(i32(int(p3[0] >> 4) - 8), i32(int(p3[1] >> 4) - 8),
						i32(int(p3[2] >> 4) - 8), i32(int(p3[3] >> 4) - 8),
						i32(int(p3[4] >> 4) - 8), i32(int(p3[5] >> 4) - 8),
						i32(int(p3[6] >> 4) - 8), i32(int(p3[7] >> 4) - 8)) * x_hi
				}
			}
			s0 += sc0 * f32(a0.sum())
			s1 += sc1 * f32(a1.sum())
			s2 += sc2 * f32(a2.sum())
			s3 += sc3 * f32(a3.sum())
			b0 += q4_block_bytes
			b1 += q4_block_bytes
			b2 += q4_block_bytes
			b3 += q4_block_bytes
		}
		unsafe {
			out_ptr[row] = s0
			out_ptr[row + 1] = s1
			out_ptr[row + 2] = s2
			out_ptr[row + 3] = s3
		}
	}
	for ; row < row_end; row++ {
		unsafe {
			out_ptr[row] = dot_q4_0_q8_0(data, row * row_bytes, blocks, act)
		}
	}
}

@[direct_array_access]
fn project_q8_0_q8_0_range(data []u8, act &Q8Row, out_ptr &f32, row_start int, row_end int) {
	blocks := act.scales.len
	row_bytes := blocks * q8_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	mut row := row_start
	for ; row + 4 <= row_end; row += 4 {
		mut b0 := row * row_bytes
		mut b1 := b0 + row_bytes
		mut b2 := b1 + row_bytes
		mut b3 := b2 + row_bytes
		mut s0 := f32(0)
		mut s1 := f32(0)
		mut s2 := f32(0)
		mut s3 := f32(0)
		for i in 0 .. blocks {
			a_scale := act.scales[i]
			sc0 := a_scale * half_to_float(binary.little_endian_u16_at(data, b0))
			sc1 := a_scale * half_to_float(binary.little_endian_u16_at(data, b1))
			sc2 := a_scale * half_to_float(binary.little_endian_u16_at(data, b2))
			sc3 := a_scale * half_to_float(binary.little_endian_u16_at(data, b3))
			first := i * quant_block_size
			mut a0 := simd.splat_i32x8(0)
			mut a1 := simd.splat_i32x8(0)
			mut a2 := simd.splat_i32x8(0)
			mut a3 := simd.splat_i32x8(0)
			for j := 0; j < quant_block_size; j += 8 {
				xv := load_i32x8_ptr(unsafe { xp + first + j })
				unsafe {
					p0 := dp + b0 + 2 + j
					p1 := dp + b1 + 2 + j
					p2 := dp + b2 + 2 + j
					p3 := dp + b3 + 2 + j
					a0 = a0 + simd.i32x8(i32(i8(p0[0])), i32(i8(p0[1])), i32(i8(p0[2])),
						i32(i8(p0[3])), i32(i8(p0[4])), i32(i8(p0[5])), i32(i8(p0[6])),
						i32(i8(p0[7]))) * xv
					a1 = a1 + simd.i32x8(i32(i8(p1[0])), i32(i8(p1[1])), i32(i8(p1[2])),
						i32(i8(p1[3])), i32(i8(p1[4])), i32(i8(p1[5])), i32(i8(p1[6])),
						i32(i8(p1[7]))) * xv
					a2 = a2 + simd.i32x8(i32(i8(p2[0])), i32(i8(p2[1])), i32(i8(p2[2])),
						i32(i8(p2[3])), i32(i8(p2[4])), i32(i8(p2[5])), i32(i8(p2[6])),
						i32(i8(p2[7]))) * xv
					a3 = a3 + simd.i32x8(i32(i8(p3[0])), i32(i8(p3[1])), i32(i8(p3[2])),
						i32(i8(p3[3])), i32(i8(p3[4])), i32(i8(p3[5])), i32(i8(p3[6])),
						i32(i8(p3[7]))) * xv
				}
			}
			s0 += sc0 * f32(a0.sum())
			s1 += sc1 * f32(a1.sum())
			s2 += sc2 * f32(a2.sum())
			s3 += sc3 * f32(a3.sum())
			b0 += q8_block_bytes
			b1 += q8_block_bytes
			b2 += q8_block_bytes
			b3 += q8_block_bytes
		}
		unsafe {
			out_ptr[row] = s0
			out_ptr[row + 1] = s1
			out_ptr[row + 2] = s2
			out_ptr[row + 3] = s3
		}
	}
	for ; row < row_end; row++ {
		unsafe {
			out_ptr[row] = dot_q8_0_q8_0(data, row * row_bytes, blocks, act)
		}
	}
}

fn project_q8_row_into(weight &WeightMatrix, act &Q8Row, mut output []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(output.data) }
	workers := projection_workers_for(weight.rows, weight.cols, thread_limit)
	data := weight.packed
	kind := weight.kind
	project_row_stripes_with_pool(weight.rows, workers, pool, fn [data, kind, act, out_ptr] (start int, end int) {
		if kind == .q4_0 {
			project_q4_0_q8_0_range(data, act, out_ptr, start, end)
		} else {
			project_q8_0_q8_0_range(data, act, out_ptr, start, end)
		}
	})!
}

struct Q8Activations {
	quants      []i8
	scales      []f32
	sums        []int
	scaled_sums []f32
}

fn quantize_k_activations(input []f32) ?Q8Activations {
	width := 256
	if input.len % width != 0 {
		return none
	}
	mut quants := []i8{len: input.len}
	mut scales := []f32{len: input.len / width}
	mut sums := []int{len: input.len / 16}
	for start := 0; start < input.len; start += width {
		mut peak := f32(0)
		for i in start .. start + width {
			value := input[i]
			if math.is_nan(value) || math.is_inf(value, 0) {
				return none
			}
			if math.abs(value) > math.abs(peak) {
				peak = value
			}
		}
		if peak == 0 {
			continue
		}
		inverse := f32(-127) / peak
		if math.is_inf(inverse, 0) {
			return none
		}
		scales[start / width] = 1 / inverse
		for i in start .. start + width {
			quant := math.round_to_even(f32(inverse * input[i]))
			quants[i] = i8(math.min(127, quant))
			sums[i / 16] += int(quants[i])
		}
	}
	return Q8Activations{ quants: quants, scales: scales, sums: sums }
}

// Expand the activations used by the pinned integer dot products for the
// shared F32-input kernels.
fn projection_activations(kind WeightKind, input []f32) []f32 {
	if !kind.uses_compact_block() && !kind.is_ternary() && !kind.uses_iq_codebook()
		&& kind !in [.q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs] {
		return input
	}
	quantized := quantize_projection_input(kind, input) or { return input }
	return expand_q8_activations(quantized, if kind.uses_compact_block() {
		quant_block_size
	} else {
		kind.block_elements()
	})
}

fn expand_q8_activations(input Q8Activations, width int) []f32 {
	return []f32{len: input.quants.len, init: f32(input.quants[index]) * input.scales[index / width]}
}

fn quantize_projection_input(kind WeightKind, input []f32) ?Q8Activations {
	if kind == .iq4_nl || kind.uses_compact_block() {
		return quantize_q8_0_activations(input)
	}
	return quantize_k_activations(input)
}

fn quantize_q8_0_activations(input []f32) ?Q8Activations {
	return quantize_q8_32_activations(input, false)
}

fn quantize_q8_32_activations(input []f32, affine bool) ?Q8Activations {
	if input.len % quant_block_size != 0 {
		return none
	}
	mut quants := []i8{len: input.len}
	mut scales := []f32{len: input.len / quant_block_size}
	mut scaled_sums := []f32{len: if affine { scales.len } else { 0 }}
	for start := 0; start < input.len; start += quant_block_size {
		mut peak := f32(0)
		for i in start .. start + quant_block_size {
			if math.is_nan(input[i]) || math.is_inf(input[i], 0) {
				return none
			}
			peak = math.max(peak, math.abs(input[i]))
		}
		scale := peak / f32(127)
		if scale == 0 {
			continue
		}
		inverse := f32(1) / scale
		if math.is_inf(inverse, 0) {
			return none
		}
		block := start / quant_block_size
		scales[block] = half_to_float(float_to_half(scale))
		mut sum := 0
		for i in start .. start + quant_block_size {
			value := input[i] * inverse
			if affine {
				// The pinned portable Q8_1 reference rounds ties away from zero.
				quants[i] = i8(math.round(value))
				sum += int(quants[i])
			} else {
				quants[i] = i8(math.round_to_even(value))
			}
		}
		if affine {
			scaled_sums[block] = half_to_float(float_to_half(scale * f32(sum)))
		}
	}
	return Q8Activations{ quants: quants, scales: scales, scaled_sums: scaled_sums }
}

// GPUs use F32 storage for the integer codes, then read the scales and
// independently rounded sums from two contiguous arrays.
fn (options ProjectionOptions) upload_vector(input []f32) []f32 {
	if quantized := options.q8_1 {
		mut values := []f32{cap: input.len + 2 * quantized.scales.len}
		for quant in quantized.quants {
			values << f32(quant)
		}
		values << quantized.scales
		values << quantized.scaled_sums
		return values
	}
	return input
}

@[direct_array_access]
fn project_affine_q8_1_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	data := weight.packed
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for index, input_scale in input.scales {
			block := linear_quant_block(data, offset, weight.kind)
			mut dot := 0
			for lane in 0 .. quant_block_size {
				dot += block.quant(data, lane) * int(input.quants[index * quant_block_size + lane])
			}
			sum += (block.scale * input_scale) * f32(dot) + block.bias * input.scaled_sums[index]
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_affine_q8_1(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_affine_q8_1_range(weight, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_with_q8_0_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	data := weight.packed
	stride := weight.kind.block_bytes()
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, scale in input.scales {
			weight_scale := half_to_float(binary.little_endian_u16_at(data, offset))
			first := i * quant_block_size
			mut dot := 0
			if weight.kind == .q4_0 {
				for lane in 0 .. quant_block_size / 2 {
					packed := data[offset + 2 + lane]
					dot += (int(packed & 15) - 8) * int(input.quants[first + lane])
					dot += (int(packed >> 4) - 8) * int(input.quants[first + quant_block_size / 2 + lane])
				}
			} else if weight.kind == .q5_0 {
				block := linear_quant_block(data, offset, weight.kind)
				for lane in 0 .. quant_block_size {
					dot += (block.quant(data, lane) - 16) * int(input.quants[first + lane])
				}
			} else {
				for lane in 0 .. quant_block_size {
					dot += int(i8(data[offset + 2 + lane])) * int(input.quants[first + lane])
				}
			}
			sum += (scale * weight_scale) * f32(dot)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_with_q8_0(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	if weight.kind in [.q4_0, .q8_0] {
		row := q8_row_from_activations(input)
		project_q8_row_into(weight, &row, mut output, unsafe { nil }, 0)!
		return output
	}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_with_q8_0_range(weight, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_small_k_range(data []u8, kind WeightKind, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := kind.block_bytes()
	blocks := input.scales.len
	mut offset := start * blocks * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, input_scale in input.scales {
			scale, minimum := small_k_scales(data, offset, kind)
			mut main := 0
			mut mins := 0
			for group in 0 .. 16 {
				packed := small_k_group(data, offset, kind, group)
				mut dot := 0
				group_start := (i * 16 + group) * 16
				for lane in 0 .. 16 {
					value := int(input.quants[group_start + lane])
					dot += packed.quant(data, lane) * value
				}
				main += packed.scale * dot
				mins += packed.minimum * input.sums[i * 16 + group]
			}
			sum -= (minimum * input_scale) * f32(mins)
			sum += (scale * input_scale) * f32(main)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_small_k(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_small_k_range(weight.packed, weight.kind, input, out_ptr, start, end)
	})!
	return output
}

@[direct_array_access]
fn project_iq4_range(weight &WeightMatrix, input Q8Activations, out_ptr &f32, start int, end int) {
	stride := weight.kind.block_bytes()
	width := weight.kind.block_elements()
	data := weight.packed
	mut offset := start * input.scales.len * stride
	for row in start .. end {
		mut sum := f32(0)
		for i, input_scale in input.scales {
			scale := half_to_float(binary.little_endian_u16_at(data, offset))
			mut accum := 0
			for group in 0 .. width / 32 {
				quants, local_scale := iq4_group(data, offset, weight.kind, group)
				group_start := i * width + group * 32
				mut dot := 0
				for lane in 0 .. 32 {
					dot += iq4_quant(data, quants, lane) * int(input.quants[group_start + lane])
				}
				accum += local_scale * dot
			}
			sum += (scale * input_scale) * f32(accum)
			offset += stride
		}
		unsafe {
			out_ptr[row] = sum
		}
	}
}

fn project_iq4(weight &WeightMatrix, input Q8Activations) ![]f32 {
	mut output := []f32{len: weight.rows}
	out_ptr := unsafe { &f32(output.data) }
	project_row_stripes(weight.rows, projection_workers(weight.rows, weight.cols), fn [weight, input, out_ptr] (start int, end int) {
		project_iq4_range(weight, input, out_ptr, start, end)
	})!
	return output
}
