module engine

import encoding.binary
import math
import simd

// Q8KRow stores a single F32 activation vector quantized into 256-element Q8_K
// super-blocks alongside pre-widened i32 lanes and 16-element block sums so
// Q4_K, Q5_K, and Q6_K projections execute directly in integer SIMD without
// expanding activations back to FP32 or recomputing activation sums per row.
pub struct Q8KRow {
pub mut:
	quants     []i8
	quants_i32 []i32
	scales     []f32
	bsums      []i32
}

// quantize_row_q8_k quantizes an F32 activation vector into 256-element Q8_K
// super-blocks matching the pinned quantize_k_activations rounding semantics.
pub fn quantize_row_q8_k(x []f32) !Q8KRow {
	if x.len == 0 || x.len % 256 != 0 {
		return error('quantize_row_q8_k requires a non-empty length divisible by 256')
	}
	mut row := Q8KRow{}
	if !quantize_row_q8_k_into(x, mut row) {
		return error('quantize_row_q8_k input contains non-finite values')
	}
	return row
}

@[direct_array_access]
fn quantize_row_q8_k_into(input []f32, mut row Q8KRow) bool {
	width := 256
	if input.len == 0 || input.len % width != 0 {
		return false
	}
	blocks := input.len / width
	sub_blocks := input.len / 16
	if row.quants.len != input.len {
		row.quants = []i8{len: input.len}
	}
	if row.quants_i32.len != input.len {
		row.quants_i32 = []i32{len: input.len}
	}
	if row.scales.len != blocks {
		row.scales = []f32{len: blocks}
	}
	if row.bsums.len != sub_blocks {
		row.bsums = []i32{len: sub_blocks}
	}
	xp := unsafe { &f32(input.data) }
	for b in 0 .. blocks {
		start := b * width
		mut max_abs_v := simd.splat_f32x8(0)
		for j := 0; j < width; j += 8 {
			v := load_f32x8_ptr(unsafe { xp + start + j })
			max_abs_v = max_abs_v.maximum(v.abs())
		}
		max_abs := max_abs_v.max()
		if math.is_nan(max_abs) || math.is_inf(max_abs, 0) {
			return false
		}
		// Match quantize_k_activations signed-peak selection exactly.
		mut peak := f32(0)
		if max_abs > 0 {
			for i in start .. start + width {
				v := input[i]
				if math.abs(v) > math.abs(peak) {
					peak = v
				}
			}
		}
		if peak == 0 {
			row.scales[b] = 0
			for i in start .. start + width {
				row.quants[i] = 0
				row.quants_i32[i] = 0
			}
			for sb in b * 16 .. (b + 1) * 16 {
				row.bsums[sb] = 0
			}
			continue
		}
		inverse := f32(-127) / peak
		if math.is_inf(inverse, 0) {
			return false
		}
		row.scales[b] = f32(1) / inverse
		for sb in 0 .. 16 {
			sb_start := start + sb * 16
			mut s := i32(0)
			for i in sb_start .. sb_start + 16 {
				quant := math.round_to_even(f32(inverse * input[i]))
				q := i8(math.min(127, quant))
				row.quants[i] = q
				qi := i32(q)
				row.quants_i32[i] = qi
				s += qi
			}
			row.bsums[b * 16 + sb] = s
		}
	}
	return true
}

@[direct_array_access; inline; noalloc]
fn qk_scale_min(dp &u8, offset int, group int) (i32, i32) {
	unsafe {
		if group < 4 {
			return i32(dp[offset + 4 + group] & 63), i32(dp[offset + 8 + group] & 63)
		}
		packed := dp[offset + 8 + group]
		sc := (packed & 15) | ((dp[offset + group] >> 6) << 4)
		mn := (packed >> 4) | ((dp[offset + 4 + group] >> 6) << 4)
		return i32(sc), i32(mn)
	}
}

// dot_q4_k_q8_k computes one Q4_K row dot Q8_K activation vector directly in
// integer SIMD using precomputed activation block sums.
@[direct_array_access]
pub fn dot_q4_k_q8_k(weights []u8, offset int, blocks int, act &Q8KRow) f32 {
	dp := unsafe { &u8(weights.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	bp := unsafe { &i32(act.bsums.data) }
	mut b := offset
	mut sum := f32(0)
	for blk in 0 .. blocks {
		a_scale := act.scales[blk]
		d := half_to_float(binary.little_endian_u16_at(weights, b))
		dmin := half_to_float(binary.little_endian_u16_at(weights, b + 2))
		mut total_dot := i32(0)
		mut total_min := i32(0)
		blk_x := blk * 256
		blk_bs := blk * 16
		for pair in 0 .. 4 {
			g0 := pair * 2
			g1 := g0 + 1
			sc0, mn0 := qk_scale_min(dp, b, g0)
			sc1, mn1 := qk_scale_min(dp, b, g1)
			unsafe {
				total_min += mn0 * (bp[blk_bs + g0 * 2] + bp[blk_bs + g0 * 2 + 1])
				total_min += mn1 * (bp[blk_bs + g1 * 2] + bp[blk_bs + g1 * 2 + 1])
			}
			mut acc0 := simd.splat_i32x8(0)
			mut acc1 := simd.splat_i32x8(0)
			qs_base := b + 16 + pair * 32
			x0_base := blk_x + g0 * 32
			x1_base := blk_x + g1 * 32
			for j := 0; j < 32; j += 8 {
				unsafe {
					p := dp + qs_base + j
					w0 := simd.i32x8(i32(p[0] & 15), i32(p[1] & 15), i32(p[2] & 15),
						i32(p[3] & 15), i32(p[4] & 15), i32(p[5] & 15), i32(p[6] & 15),
						i32(p[7] & 15))
					w1 := simd.i32x8(i32(p[0] >> 4), i32(p[1] >> 4), i32(p[2] >> 4),
						i32(p[3] >> 4), i32(p[4] >> 4), i32(p[5] >> 4), i32(p[6] >> 4),
						i32(p[7] >> 4))
					acc0 = acc0 + w0 * load_i32x8_ptr(xp + x0_base + j)
					acc1 = acc1 + w1 * load_i32x8_ptr(xp + x1_base + j)
				}
			}
			total_dot += sc0 * acc0.sum() + sc1 * acc1.sum()
		}
		sum += (d * a_scale) * f32(total_dot) - (dmin * a_scale) * f32(total_min)
		b += 144
	}
	return sum
}

// dot_q5_k_q8_k computes one Q5_K row dot Q8_K activation vector directly in
// integer SIMD using precomputed activation block sums.
@[direct_array_access]
pub fn dot_q5_k_q8_k(weights []u8, offset int, blocks int, act &Q8KRow) f32 {
	dp := unsafe { &u8(weights.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	bp := unsafe { &i32(act.bsums.data) }
	mut b := offset
	mut sum := f32(0)
	for blk in 0 .. blocks {
		a_scale := act.scales[blk]
		d := half_to_float(binary.little_endian_u16_at(weights, b))
		dmin := half_to_float(binary.little_endian_u16_at(weights, b + 2))
		mut total_dot := i32(0)
		mut total_min := i32(0)
		blk_x := blk * 256
		blk_bs := blk * 16
		qh_base := b + 16
		for pair in 0 .. 4 {
			g0 := pair * 2
			g1 := g0 + 1
			sc0, mn0 := qk_scale_min(dp, b, g0)
			sc1, mn1 := qk_scale_min(dp, b, g1)
			unsafe {
				total_min += mn0 * (bp[blk_bs + g0 * 2] + bp[blk_bs + g0 * 2 + 1])
				total_min += mn1 * (bp[blk_bs + g1 * 2] + bp[blk_bs + g1 * 2 + 1])
			}
			mut acc0 := simd.splat_i32x8(0)
			mut acc1 := simd.splat_i32x8(0)
			qs_base := b + 48 + pair * 32
			x0_base := blk_x + g0 * 32
			x1_base := blk_x + g1 * 32
			for j := 0; j < 32; j += 8 {
				unsafe {
					p := dp + qs_base + j
					q := dp + qh_base + j
					w0 := simd.i32x8(
						i32((p[0] & 15) | (((q[0] >> g0) & 1) << 4)),
						i32((p[1] & 15) | (((q[1] >> g0) & 1) << 4)),
						i32((p[2] & 15) | (((q[2] >> g0) & 1) << 4)),
						i32((p[3] & 15) | (((q[3] >> g0) & 1) << 4)),
						i32((p[4] & 15) | (((q[4] >> g0) & 1) << 4)),
						i32((p[5] & 15) | (((q[5] >> g0) & 1) << 4)),
						i32((p[6] & 15) | (((q[6] >> g0) & 1) << 4)),
						i32((p[7] & 15) | (((q[7] >> g0) & 1) << 4)),
					)
					w1 := simd.i32x8(
						i32((p[0] >> 4) | (((q[0] >> g1) & 1) << 4)),
						i32((p[1] >> 4) | (((q[1] >> g1) & 1) << 4)),
						i32((p[2] >> 4) | (((q[2] >> g1) & 1) << 4)),
						i32((p[3] >> 4) | (((q[3] >> g1) & 1) << 4)),
						i32((p[4] >> 4) | (((q[4] >> g1) & 1) << 4)),
						i32((p[5] >> 4) | (((q[5] >> g1) & 1) << 4)),
						i32((p[6] >> 4) | (((q[6] >> g1) & 1) << 4)),
						i32((p[7] >> 4) | (((q[7] >> g1) & 1) << 4)),
					)
					acc0 = acc0 + w0 * load_i32x8_ptr(xp + x0_base + j)
					acc1 = acc1 + w1 * load_i32x8_ptr(xp + x1_base + j)
				}
			}
			total_dot += sc0 * acc0.sum() + sc1 * acc1.sum()
		}
		sum += (d * a_scale) * f32(total_dot) - (dmin * a_scale) * f32(total_min)
		b += 176
	}
	return sum
}

// dot_q6_k_q8_k computes one Q6_K row dot Q8_K activation vector directly in
// integer SIMD.
@[direct_array_access]
pub fn dot_q6_k_q8_k(weights []u8, offset int, blocks int, act &Q8KRow) f32 {
	dp := unsafe { &u8(weights.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	mut b := offset
	mut sum := f32(0)
	for blk in 0 .. blocks {
		a_scale := act.scales[blk]
		d := half_to_float(binary.little_endian_u16_at(weights, b + 208))
		mut total_dot := i32(0)
		blk_x := blk * 256
		for group in 0 .. 8 {
			half := group / 4
			low := b + half * 64 + (group % 2) * 32
			high := b + 128 + half * 32
			shift := 4 * (group % 4 / 2)
			high_shift := 2 * (group % 4)
			in_base := blk_x + group * 32
			sc_lo := unsafe { i32(i8(dp[b + 192 + group * 2])) }
			sc_hi := unsafe { i32(i8(dp[b + 192 + group * 2 + 1])) }
			mut acc_lo := simd.splat_i32x8(0)
			for j := 0; j < 16; j += 8 {
				unsafe {
					lp := dp + low + j
					hp := dp + high + j
					w := simd.i32x8(
						i32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
					)
					acc_lo = acc_lo + w * load_i32x8_ptr(xp + in_base + j)
				}
			}
			mut acc_hi := simd.splat_i32x8(0)
			for j := 16; j < 32; j += 8 {
				unsafe {
					lp := dp + low + j
					hp := dp + high + j
					w := simd.i32x8(
						i32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
						i32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
					)
					acc_hi = acc_hi + w * load_i32x8_ptr(xp + in_base + j)
				}
			}
			total_dot += sc_lo * acc_lo.sum() + sc_hi * acc_hi.sum()
		}
		sum += (d * a_scale) * f32(total_dot)
		b += 210
	}
	return sum
}

@[direct_array_access]
fn project_q4_k_q8_k_range(data []u8, act &Q8KRow, out_ptr &f32, row_start int, row_end int) {
	blocks := act.scales.len
	row_bytes := blocks * 144
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	bp := unsafe { &i32(act.bsums.data) }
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
		for blk in 0 .. blocks {
			a_scale := act.scales[blk]
			d0 := half_to_float(binary.little_endian_u16_at(data, b0)) * a_scale
			dm0 := half_to_float(binary.little_endian_u16_at(data, b0 + 2)) * a_scale
			d1 := half_to_float(binary.little_endian_u16_at(data, b1)) * a_scale
			dm1 := half_to_float(binary.little_endian_u16_at(data, b1 + 2)) * a_scale
			d2 := half_to_float(binary.little_endian_u16_at(data, b2)) * a_scale
			dm2 := half_to_float(binary.little_endian_u16_at(data, b2 + 2)) * a_scale
			d3 := half_to_float(binary.little_endian_u16_at(data, b3)) * a_scale
			dm3 := half_to_float(binary.little_endian_u16_at(data, b3 + 2)) * a_scale
			mut td0 := i32(0)
			mut tm0 := i32(0)
			mut td1 := i32(0)
			mut tm1 := i32(0)
			mut td2 := i32(0)
			mut tm2 := i32(0)
			mut td3 := i32(0)
			mut tm3 := i32(0)
			blk_x := blk * 256
			blk_bs := blk * 16
			for pair in 0 .. 4 {
				g0 := pair * 2
				g1 := g0 + 1
				bs0 := unsafe { bp[blk_bs + g0 * 2] + bp[blk_bs + g0 * 2 + 1] }
				bs1 := unsafe { bp[blk_bs + g1 * 2] + bp[blk_bs + g1 * 2 + 1] }
				sc00, mn00 := qk_scale_min(dp, b0, g0)
				sc01, mn01 := qk_scale_min(dp, b0, g1)
				sc10, mn10 := qk_scale_min(dp, b1, g0)
				sc11, mn11 := qk_scale_min(dp, b1, g1)
				sc20, mn20 := qk_scale_min(dp, b2, g0)
				sc21, mn21 := qk_scale_min(dp, b2, g1)
				sc30, mn30 := qk_scale_min(dp, b3, g0)
				sc31, mn31 := qk_scale_min(dp, b3, g1)
				tm0 += mn00 * bs0 + mn01 * bs1
				tm1 += mn10 * bs0 + mn11 * bs1
				tm2 += mn20 * bs0 + mn21 * bs1
				tm3 += mn30 * bs0 + mn31 * bs1

				mut a00 := simd.splat_i32x8(0)
				mut a01 := simd.splat_i32x8(0)
				mut a10 := simd.splat_i32x8(0)
				mut a11 := simd.splat_i32x8(0)
				mut a20 := simd.splat_i32x8(0)
				mut a21 := simd.splat_i32x8(0)
				mut a30 := simd.splat_i32x8(0)
				mut a31 := simd.splat_i32x8(0)
				q_off := 16 + pair * 32
				x0_base := blk_x + g0 * 32
				x1_base := blk_x + g1 * 32
				for j := 0; j < 32; j += 8 {
					x0v := load_i32x8_ptr(unsafe { xp + x0_base + j })
					x1v := load_i32x8_ptr(unsafe { xp + x1_base + j })
					unsafe {
						p0 := dp + b0 + q_off + j
						a00 = a00 + simd.i32x8(i32(p0[0] & 15), i32(p0[1] & 15), i32(p0[2] & 15),
							i32(p0[3] & 15), i32(p0[4] & 15), i32(p0[5] & 15), i32(p0[6] & 15),
							i32(p0[7] & 15)) * x0v
						a01 = a01 + simd.i32x8(i32(p0[0] >> 4), i32(p0[1] >> 4), i32(p0[2] >> 4),
							i32(p0[3] >> 4), i32(p0[4] >> 4), i32(p0[5] >> 4), i32(p0[6] >> 4),
							i32(p0[7] >> 4)) * x1v

						p1 := dp + b1 + q_off + j
						a10 = a10 + simd.i32x8(i32(p1[0] & 15), i32(p1[1] & 15), i32(p1[2] & 15),
							i32(p1[3] & 15), i32(p1[4] & 15), i32(p1[5] & 15), i32(p1[6] & 15),
							i32(p1[7] & 15)) * x0v
						a11 = a11 + simd.i32x8(i32(p1[0] >> 4), i32(p1[1] >> 4), i32(p1[2] >> 4),
							i32(p1[3] >> 4), i32(p1[4] >> 4), i32(p1[5] >> 4), i32(p1[6] >> 4),
							i32(p1[7] >> 4)) * x1v

						p2 := dp + b2 + q_off + j
						a20 = a20 + simd.i32x8(i32(p2[0] & 15), i32(p2[1] & 15), i32(p2[2] & 15),
							i32(p2[3] & 15), i32(p2[4] & 15), i32(p2[5] & 15), i32(p2[6] & 15),
							i32(p2[7] & 15)) * x0v
						a21 = a21 + simd.i32x8(i32(p2[0] >> 4), i32(p2[1] >> 4), i32(p2[2] >> 4),
							i32(p2[3] >> 4), i32(p2[4] >> 4), i32(p2[5] >> 4), i32(p2[6] >> 4),
							i32(p2[7] >> 4)) * x1v

						p3 := dp + b3 + q_off + j
						a30 = a30 + simd.i32x8(i32(p3[0] & 15), i32(p3[1] & 15), i32(p3[2] & 15),
							i32(p3[3] & 15), i32(p3[4] & 15), i32(p3[5] & 15), i32(p3[6] & 15),
							i32(p3[7] & 15)) * x0v
						a31 = a31 + simd.i32x8(i32(p3[0] >> 4), i32(p3[1] >> 4), i32(p3[2] >> 4),
							i32(p3[3] >> 4), i32(p3[4] >> 4), i32(p3[5] >> 4), i32(p3[6] >> 4),
							i32(p3[7] >> 4)) * x1v
					}
				}
				td0 += sc00 * a00.sum() + sc01 * a01.sum()
				td1 += sc10 * a10.sum() + sc11 * a11.sum()
				td2 += sc20 * a20.sum() + sc21 * a21.sum()
				td3 += sc30 * a30.sum() + sc31 * a31.sum()
			}
			s0 += d0 * f32(td0) - dm0 * f32(tm0)
			s1 += d1 * f32(td1) - dm1 * f32(tm1)
			s2 += d2 * f32(td2) - dm2 * f32(tm2)
			s3 += d3 * f32(td3) - dm3 * f32(tm3)
			b0 += 144
			b1 += 144
			b2 += 144
			b3 += 144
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
			out_ptr[row] = dot_q4_k_q8_k(data, row * row_bytes, blocks, act)
		}
	}
}

@[direct_array_access]
fn project_q5_k_q8_k_range(data []u8, act &Q8KRow, out_ptr &f32, row_start int, row_end int) {
	blocks := act.scales.len
	row_bytes := blocks * 176
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &i32(act.quants_i32.data) }
	bp := unsafe { &i32(act.bsums.data) }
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
		for blk in 0 .. blocks {
			a_scale := act.scales[blk]
			d0 := half_to_float(binary.little_endian_u16_at(data, b0)) * a_scale
			dm0 := half_to_float(binary.little_endian_u16_at(data, b0 + 2)) * a_scale
			d1 := half_to_float(binary.little_endian_u16_at(data, b1)) * a_scale
			dm1 := half_to_float(binary.little_endian_u16_at(data, b1 + 2)) * a_scale
			d2 := half_to_float(binary.little_endian_u16_at(data, b2)) * a_scale
			dm2 := half_to_float(binary.little_endian_u16_at(data, b2 + 2)) * a_scale
			d3 := half_to_float(binary.little_endian_u16_at(data, b3)) * a_scale
			dm3 := half_to_float(binary.little_endian_u16_at(data, b3 + 2)) * a_scale
			mut td0 := i32(0)
			mut tm0 := i32(0)
			mut td1 := i32(0)
			mut tm1 := i32(0)
			mut td2 := i32(0)
			mut tm2 := i32(0)
			mut td3 := i32(0)
			mut tm3 := i32(0)
			blk_x := blk * 256
			blk_bs := blk * 16
			for pair in 0 .. 4 {
				g0 := pair * 2
				g1 := g0 + 1
				bs0 := unsafe { bp[blk_bs + g0 * 2] + bp[blk_bs + g0 * 2 + 1] }
				bs1 := unsafe { bp[blk_bs + g1 * 2] + bp[blk_bs + g1 * 2 + 1] }
				sc00, mn00 := qk_scale_min(dp, b0, g0)
				sc01, mn01 := qk_scale_min(dp, b0, g1)
				sc10, mn10 := qk_scale_min(dp, b1, g0)
				sc11, mn11 := qk_scale_min(dp, b1, g1)
				sc20, mn20 := qk_scale_min(dp, b2, g0)
				sc21, mn21 := qk_scale_min(dp, b2, g1)
				sc30, mn30 := qk_scale_min(dp, b3, g0)
				sc31, mn31 := qk_scale_min(dp, b3, g1)
				tm0 += mn00 * bs0 + mn01 * bs1
				tm1 += mn10 * bs0 + mn11 * bs1
				tm2 += mn20 * bs0 + mn21 * bs1
				tm3 += mn30 * bs0 + mn31 * bs1

				mut a00 := simd.splat_i32x8(0)
				mut a01 := simd.splat_i32x8(0)
				mut a10 := simd.splat_i32x8(0)
				mut a11 := simd.splat_i32x8(0)
				mut a20 := simd.splat_i32x8(0)
				mut a21 := simd.splat_i32x8(0)
				mut a30 := simd.splat_i32x8(0)
				mut a31 := simd.splat_i32x8(0)
				q_off := 48 + pair * 32
				x0_base := blk_x + g0 * 32
				x1_base := blk_x + g1 * 32
				for j := 0; j < 32; j += 8 {
					x0v := load_i32x8_ptr(unsafe { xp + x0_base + j })
					x1v := load_i32x8_ptr(unsafe { xp + x1_base + j })
					unsafe {
						p0 := dp + b0 + q_off + j
						q0 := dp + b0 + 16 + j
						a00 = a00 + simd.i32x8(
							i32((p0[0] & 15) | (((q0[0] >> g0) & 1) << 4)),
							i32((p0[1] & 15) | (((q0[1] >> g0) & 1) << 4)),
							i32((p0[2] & 15) | (((q0[2] >> g0) & 1) << 4)),
							i32((p0[3] & 15) | (((q0[3] >> g0) & 1) << 4)),
							i32((p0[4] & 15) | (((q0[4] >> g0) & 1) << 4)),
							i32((p0[5] & 15) | (((q0[5] >> g0) & 1) << 4)),
							i32((p0[6] & 15) | (((q0[6] >> g0) & 1) << 4)),
							i32((p0[7] & 15) | (((q0[7] >> g0) & 1) << 4)),
						) * x0v
						a01 = a01 + simd.i32x8(
							i32((p0[0] >> 4) | (((q0[0] >> g1) & 1) << 4)),
							i32((p0[1] >> 4) | (((q0[1] >> g1) & 1) << 4)),
							i32((p0[2] >> 4) | (((q0[2] >> g1) & 1) << 4)),
							i32((p0[3] >> 4) | (((q0[3] >> g1) & 1) << 4)),
							i32((p0[4] >> 4) | (((q0[4] >> g1) & 1) << 4)),
							i32((p0[5] >> 4) | (((q0[5] >> g1) & 1) << 4)),
							i32((p0[6] >> 4) | (((q0[6] >> g1) & 1) << 4)),
							i32((p0[7] >> 4) | (((q0[7] >> g1) & 1) << 4)),
						) * x1v

						p1 := dp + b1 + q_off + j
						q1 := dp + b1 + 16 + j
						a10 = a10 + simd.i32x8(
							i32((p1[0] & 15) | (((q1[0] >> g0) & 1) << 4)),
							i32((p1[1] & 15) | (((q1[1] >> g0) & 1) << 4)),
							i32((p1[2] & 15) | (((q1[2] >> g0) & 1) << 4)),
							i32((p1[3] & 15) | (((q1[3] >> g0) & 1) << 4)),
							i32((p1[4] & 15) | (((q1[4] >> g0) & 1) << 4)),
							i32((p1[5] & 15) | (((q1[5] >> g0) & 1) << 4)),
							i32((p1[6] & 15) | (((q1[6] >> g0) & 1) << 4)),
							i32((p1[7] & 15) | (((q1[7] >> g0) & 1) << 4)),
						) * x0v
						a11 = a11 + simd.i32x8(
							i32((p1[0] >> 4) | (((q1[0] >> g1) & 1) << 4)),
							i32((p1[1] >> 4) | (((q1[1] >> g1) & 1) << 4)),
							i32((p1[2] >> 4) | (((q1[2] >> g1) & 1) << 4)),
							i32((p1[3] >> 4) | (((q1[3] >> g1) & 1) << 4)),
							i32((p1[4] >> 4) | (((q1[4] >> g1) & 1) << 4)),
							i32((p1[5] >> 4) | (((q1[5] >> g1) & 1) << 4)),
							i32((p1[6] >> 4) | (((q1[6] >> g1) & 1) << 4)),
							i32((p1[7] >> 4) | (((q1[7] >> g1) & 1) << 4)),
						) * x1v

						p2 := dp + b2 + q_off + j
						q2 := dp + b2 + 16 + j
						a20 = a20 + simd.i32x8(
							i32((p2[0] & 15) | (((q2[0] >> g0) & 1) << 4)),
							i32((p2[1] & 15) | (((q2[1] >> g0) & 1) << 4)),
							i32((p2[2] & 15) | (((q2[2] >> g0) & 1) << 4)),
							i32((p2[3] & 15) | (((q2[3] >> g0) & 1) << 4)),
							i32((p2[4] & 15) | (((q2[4] >> g0) & 1) << 4)),
							i32((p2[5] & 15) | (((q2[5] >> g0) & 1) << 4)),
							i32((p2[6] & 15) | (((q2[6] >> g0) & 1) << 4)),
							i32((p2[7] & 15) | (((q2[7] >> g0) & 1) << 4)),
						) * x0v
						a21 = a21 + simd.i32x8(
							i32((p2[0] >> 4) | (((q2[0] >> g1) & 1) << 4)),
							i32((p2[1] >> 4) | (((q2[1] >> g1) & 1) << 4)),
							i32((p2[2] >> 4) | (((q2[2] >> g1) & 1) << 4)),
							i32((p2[3] >> 4) | (((q2[3] >> g1) & 1) << 4)),
							i32((p2[4] >> 4) | (((q2[4] >> g1) & 1) << 4)),
							i32((p2[5] >> 4) | (((q2[5] >> g1) & 1) << 4)),
							i32((p2[6] >> 4) | (((q2[6] >> g1) & 1) << 4)),
							i32((p2[7] >> 4) | (((q2[7] >> g1) & 1) << 4)),
						) * x1v

						p3 := dp + b3 + q_off + j
						q3 := dp + b3 + 16 + j
						a30 = a30 + simd.i32x8(
							i32((p3[0] & 15) | (((q3[0] >> g0) & 1) << 4)),
							i32((p3[1] & 15) | (((q3[1] >> g0) & 1) << 4)),
							i32((p3[2] & 15) | (((q3[2] >> g0) & 1) << 4)),
							i32((p3[3] & 15) | (((q3[3] >> g0) & 1) << 4)),
							i32((p3[4] & 15) | (((q3[4] >> g0) & 1) << 4)),
							i32((p3[5] & 15) | (((q3[5] >> g0) & 1) << 4)),
							i32((p3[6] & 15) | (((q3[6] >> g0) & 1) << 4)),
							i32((p3[7] & 15) | (((q3[7] >> g0) & 1) << 4)),
						) * x0v
						a31 = a31 + simd.i32x8(
							i32((p3[0] >> 4) | (((q3[0] >> g1) & 1) << 4)),
							i32((p3[1] >> 4) | (((q3[1] >> g1) & 1) << 4)),
							i32((p3[2] >> 4) | (((q3[2] >> g1) & 1) << 4)),
							i32((p3[3] >> 4) | (((q3[3] >> g1) & 1) << 4)),
							i32((p3[4] >> 4) | (((q3[4] >> g1) & 1) << 4)),
							i32((p3[5] >> 4) | (((q3[5] >> g1) & 1) << 4)),
							i32((p3[6] >> 4) | (((q3[6] >> g1) & 1) << 4)),
							i32((p3[7] >> 4) | (((q3[7] >> g1) & 1) << 4)),
						) * x1v
					}
				}
				td0 += sc00 * a00.sum() + sc01 * a01.sum()
				td1 += sc10 * a10.sum() + sc11 * a11.sum()
				td2 += sc20 * a20.sum() + sc21 * a21.sum()
				td3 += sc30 * a30.sum() + sc31 * a31.sum()
			}
			s0 += d0 * f32(td0) - dm0 * f32(tm0)
			s1 += d1 * f32(td1) - dm1 * f32(tm1)
			s2 += d2 * f32(td2) - dm2 * f32(tm2)
			s3 += d3 * f32(td3) - dm3 * f32(tm3)
			b0 += 176
			b1 += 176
			b2 += 176
			b3 += 176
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
			out_ptr[row] = dot_q5_k_q8_k(data, row * row_bytes, blocks, act)
		}
	}
}

@[direct_array_access]
fn project_q6_k_q8_k_range(data []u8, act &Q8KRow, out_ptr &f32, row_start int, row_end int) {
	blocks := act.scales.len
	row_bytes := blocks * 210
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
		for blk in 0 .. blocks {
			a_scale := act.scales[blk]
			d0 := half_to_float(binary.little_endian_u16_at(data, b0 + 208)) * a_scale
			d1 := half_to_float(binary.little_endian_u16_at(data, b1 + 208)) * a_scale
			d2 := half_to_float(binary.little_endian_u16_at(data, b2 + 208)) * a_scale
			d3 := half_to_float(binary.little_endian_u16_at(data, b3 + 208)) * a_scale
			mut td0 := i32(0)
			mut td1 := i32(0)
			mut td2 := i32(0)
			mut td3 := i32(0)
			blk_x := blk * 256
			for group in 0 .. 8 {
				half := group / 4
				low_off := half * 64 + (group % 2) * 32
				high_off := 128 + half * 32
				shift := 4 * (group % 4 / 2)
				high_shift := 2 * (group % 4)
				in_base := blk_x + group * 32
				sc_off := 192 + group * 2
				mut a0_lo := simd.splat_i32x8(0)
				mut a1_lo := simd.splat_i32x8(0)
				mut a2_lo := simd.splat_i32x8(0)
				mut a3_lo := simd.splat_i32x8(0)
				for j := 0; j < 16; j += 8 {
					xv := load_i32x8_ptr(unsafe { xp + in_base + j })
					unsafe {
						lp0 := dp + b0 + low_off + j
						hp0 := dp + b0 + high_off + j
						a0_lo = a0_lo + simd.i32x8(
							i32((int((lp0[0] >> shift) & 15) | (int((hp0[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[1] >> shift) & 15) | (int((hp0[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[2] >> shift) & 15) | (int((hp0[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[3] >> shift) & 15) | (int((hp0[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[4] >> shift) & 15) | (int((hp0[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[5] >> shift) & 15) | (int((hp0[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[6] >> shift) & 15) | (int((hp0[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[7] >> shift) & 15) | (int((hp0[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp1 := dp + b1 + low_off + j
						hp1 := dp + b1 + high_off + j
						a1_lo = a1_lo + simd.i32x8(
							i32((int((lp1[0] >> shift) & 15) | (int((hp1[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[1] >> shift) & 15) | (int((hp1[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[2] >> shift) & 15) | (int((hp1[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[3] >> shift) & 15) | (int((hp1[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[4] >> shift) & 15) | (int((hp1[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[5] >> shift) & 15) | (int((hp1[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[6] >> shift) & 15) | (int((hp1[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[7] >> shift) & 15) | (int((hp1[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp2 := dp + b2 + low_off + j
						hp2 := dp + b2 + high_off + j
						a2_lo = a2_lo + simd.i32x8(
							i32((int((lp2[0] >> shift) & 15) | (int((hp2[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[1] >> shift) & 15) | (int((hp2[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[2] >> shift) & 15) | (int((hp2[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[3] >> shift) & 15) | (int((hp2[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[4] >> shift) & 15) | (int((hp2[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[5] >> shift) & 15) | (int((hp2[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[6] >> shift) & 15) | (int((hp2[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[7] >> shift) & 15) | (int((hp2[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp3 := dp + b3 + low_off + j
						hp3 := dp + b3 + high_off + j
						a3_lo = a3_lo + simd.i32x8(
							i32((int((lp3[0] >> shift) & 15) | (int((hp3[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[1] >> shift) & 15) | (int((hp3[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[2] >> shift) & 15) | (int((hp3[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[3] >> shift) & 15) | (int((hp3[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[4] >> shift) & 15) | (int((hp3[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[5] >> shift) & 15) | (int((hp3[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[6] >> shift) & 15) | (int((hp3[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[7] >> shift) & 15) | (int((hp3[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
					}
				}
				mut a0_hi := simd.splat_i32x8(0)
				mut a1_hi := simd.splat_i32x8(0)
				mut a2_hi := simd.splat_i32x8(0)
				mut a3_hi := simd.splat_i32x8(0)
				for j := 16; j < 32; j += 8 {
					xv := load_i32x8_ptr(unsafe { xp + in_base + j })
					unsafe {
						lp0 := dp + b0 + low_off + j
						hp0 := dp + b0 + high_off + j
						a0_hi = a0_hi + simd.i32x8(
							i32((int((lp0[0] >> shift) & 15) | (int((hp0[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[1] >> shift) & 15) | (int((hp0[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[2] >> shift) & 15) | (int((hp0[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[3] >> shift) & 15) | (int((hp0[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[4] >> shift) & 15) | (int((hp0[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[5] >> shift) & 15) | (int((hp0[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[6] >> shift) & 15) | (int((hp0[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp0[7] >> shift) & 15) | (int((hp0[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp1 := dp + b1 + low_off + j
						hp1 := dp + b1 + high_off + j
						a1_hi = a1_hi + simd.i32x8(
							i32((int((lp1[0] >> shift) & 15) | (int((hp1[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[1] >> shift) & 15) | (int((hp1[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[2] >> shift) & 15) | (int((hp1[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[3] >> shift) & 15) | (int((hp1[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[4] >> shift) & 15) | (int((hp1[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[5] >> shift) & 15) | (int((hp1[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[6] >> shift) & 15) | (int((hp1[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp1[7] >> shift) & 15) | (int((hp1[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp2 := dp + b2 + low_off + j
						hp2 := dp + b2 + high_off + j
						a2_hi = a2_hi + simd.i32x8(
							i32((int((lp2[0] >> shift) & 15) | (int((hp2[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[1] >> shift) & 15) | (int((hp2[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[2] >> shift) & 15) | (int((hp2[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[3] >> shift) & 15) | (int((hp2[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[4] >> shift) & 15) | (int((hp2[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[5] >> shift) & 15) | (int((hp2[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[6] >> shift) & 15) | (int((hp2[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp2[7] >> shift) & 15) | (int((hp2[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
						lp3 := dp + b3 + low_off + j
						hp3 := dp + b3 + high_off + j
						a3_hi = a3_hi + simd.i32x8(
							i32((int((lp3[0] >> shift) & 15) | (int((hp3[0] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[1] >> shift) & 15) | (int((hp3[1] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[2] >> shift) & 15) | (int((hp3[2] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[3] >> shift) & 15) | (int((hp3[3] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[4] >> shift) & 15) | (int((hp3[4] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[5] >> shift) & 15) | (int((hp3[5] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[6] >> shift) & 15) | (int((hp3[6] >> high_shift) & 3) << 4)) - 32),
							i32((int((lp3[7] >> shift) & 15) | (int((hp3[7] >> high_shift) & 3) << 4)) - 32),
						) * xv
					}
				}
				unsafe {
					td0 += i32(i8(dp[b0 + sc_off])) * a0_lo.sum() +
						i32(i8(dp[b0 + sc_off + 1])) * a0_hi.sum()
					td1 += i32(i8(dp[b1 + sc_off])) * a1_lo.sum() +
						i32(i8(dp[b1 + sc_off + 1])) * a1_hi.sum()
					td2 += i32(i8(dp[b2 + sc_off])) * a2_lo.sum() +
						i32(i8(dp[b2 + sc_off + 1])) * a2_hi.sum()
					td3 += i32(i8(dp[b3 + sc_off])) * a3_lo.sum() +
						i32(i8(dp[b3 + sc_off + 1])) * a3_hi.sum()
				}
			}
			s0 += d0 * f32(td0)
			s1 += d1 * f32(td1)
			s2 += d2 * f32(td2)
			s3 += d3 * f32(td3)
			b0 += 210
			b1 += 210
			b2 += 210
			b3 += 210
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
			out_ptr[row] = dot_q6_k_q8_k(data, row * row_bytes, blocks, act)
		}
	}
}

fn project_q8_k_row_into(weight &WeightMatrix, act &Q8KRow, mut output []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(output.data) }
	workers := projection_workers_for(weight.rows, weight.cols, thread_limit)
	data := weight.packed
	kind := weight.kind
	project_row_stripes_with_pool(weight.rows, workers, pool, fn [data, kind, act, out_ptr] (start int, end int) {
		match kind {
			.q4_k { project_q4_k_q8_k_range(data, act, out_ptr, start, end) }
			.q5_k { project_q5_k_q8_k_range(data, act, out_ptr, start, end) }
			.q6_k { project_q6_k_q8_k_range(data, act, out_ptr, start, end) }
			else {}
		}
	})!
}

// Batched quantized GEMM kernels: unpack each weight block ONCE and reuse it
// across 4 prompt tokens simultaneously, cutting weight DRAM reads and nibble
// decoding by 4x during prefill, BatchContext.decode, and draft verification.

@[direct_array_access]
fn project_q4_0_batch_range(data []u8, rows int, cols int, inputs []f32, batch int, out_ptr &f32, row_start int, row_end int) {
	blocks := cols / quant_block_size
	row_bytes := blocks * q4_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(inputs.data) }
	mut t := 0
	for ; t + 4 <= batch; t += 4 {
		x0 := unsafe { xp + t * cols }
		x1 := unsafe { x0 + cols }
		x2 := unsafe { x1 + cols }
		x3 := unsafe { x2 + cols }
		y0 := unsafe { out_ptr + t * rows }
		y1 := unsafe { y0 + rows }
		y2 := unsafe { y1 + rows }
		y3 := unsafe { y2 + rows }
		mut b := row_start * row_bytes
		for row in row_start .. row_end {
			mut s0 := f32(0)
			mut s1 := f32(0)
			mut s2 := f32(0)
			mut s3 := f32(0)
			for col := 0; col < cols; col += quant_block_size {
				sc := half_to_float(binary.little_endian_u16_at(data, b))
				mut lo0 := simd.splat_f32x8(0)
				mut hi0 := simd.splat_f32x8(0)
				mut lo1 := simd.splat_f32x8(0)
				mut hi1 := simd.splat_f32x8(0)
				mut lo2 := simd.splat_f32x8(0)
				mut hi2 := simd.splat_f32x8(0)
				mut lo3 := simd.splat_f32x8(0)
				mut hi3 := simd.splat_f32x8(0)
				for j := 0; j < quant_block_size / 2; j += 8 {
					unsafe {
						p := dp + b + 2 + j
						w_lo := simd.f32x8(f32(int(p[0] & 15) - 8), f32(int(p[1] & 15) - 8),
							f32(int(p[2] & 15) - 8), f32(int(p[3] & 15) - 8),
							f32(int(p[4] & 15) - 8), f32(int(p[5] & 15) - 8),
							f32(int(p[6] & 15) - 8), f32(int(p[7] & 15) - 8))
						w_hi := simd.f32x8(f32(int(p[0] >> 4) - 8), f32(int(p[1] >> 4) - 8),
							f32(int(p[2] >> 4) - 8), f32(int(p[3] >> 4) - 8),
							f32(int(p[4] >> 4) - 8), f32(int(p[5] >> 4) - 8),
							f32(int(p[6] >> 4) - 8), f32(int(p[7] >> 4) - 8))
						lo0 = lo0 + w_lo * load_f32x8_ptr(x0 + col + j)
						hi0 = hi0 + w_hi * load_f32x8_ptr(x0 + col + 16 + j)
						lo1 = lo1 + w_lo * load_f32x8_ptr(x1 + col + j)
						hi1 = hi1 + w_hi * load_f32x8_ptr(x1 + col + 16 + j)
						lo2 = lo2 + w_lo * load_f32x8_ptr(x2 + col + j)
						hi2 = hi2 + w_hi * load_f32x8_ptr(x2 + col + 16 + j)
						lo3 = lo3 + w_lo * load_f32x8_ptr(x3 + col + j)
						hi3 = hi3 + w_hi * load_f32x8_ptr(x3 + col + 16 + j)
					}
				}
				s0 += sc * (lo0.sum() + hi0.sum())
				s1 += sc * (lo1.sum() + hi1.sum())
				s2 += sc * (lo2.sum() + hi2.sum())
				s3 += sc * (lo3.sum() + hi3.sum())
				b += q4_block_bytes
			}
			unsafe {
				y0[row] = s0
				y1[row] = s1
				y2[row] = s2
				y3[row] = s3
			}
		}
	}
	for ; t < batch; t++ {
		xt := unsafe { inputs[t * cols..(t + 1) * cols] }
		project_q4_0_range(data, xt, unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

@[direct_array_access]
fn project_q8_0_batch_range(data []u8, rows int, cols int, inputs []f32, batch int, out_ptr &f32, row_start int, row_end int) {
	blocks := cols / quant_block_size
	row_bytes := blocks * q8_block_bytes
	dp := unsafe { &u8(data.data) }
	xp := unsafe { &f32(inputs.data) }
	mut t := 0
	for ; t + 4 <= batch; t += 4 {
		x0 := unsafe { xp + t * cols }
		x1 := unsafe { x0 + cols }
		x2 := unsafe { x1 + cols }
		x3 := unsafe { x2 + cols }
		y0 := unsafe { out_ptr + t * rows }
		y1 := unsafe { y0 + rows }
		y2 := unsafe { y1 + rows }
		y3 := unsafe { y2 + rows }
		mut b := row_start * row_bytes
		for row in row_start .. row_end {
			mut s0 := f32(0)
			mut s1 := f32(0)
			mut s2 := f32(0)
			mut s3 := f32(0)
			for col := 0; col < cols; col += quant_block_size {
				sc := half_to_float(binary.little_endian_u16_at(data, b))
				mut a0 := simd.splat_f32x8(0)
				mut a1 := simd.splat_f32x8(0)
				mut a2 := simd.splat_f32x8(0)
				mut a3 := simd.splat_f32x8(0)
				for j := 0; j < quant_block_size; j += 8 {
					unsafe {
						p := dp + b + 2 + j
						wv := simd.f32x8(f32(i8(p[0])), f32(i8(p[1])), f32(i8(p[2])),
							f32(i8(p[3])), f32(i8(p[4])), f32(i8(p[5])), f32(i8(p[6])),
							f32(i8(p[7])))
						a0 = a0 + wv * load_f32x8_ptr(x0 + col + j)
						a1 = a1 + wv * load_f32x8_ptr(x1 + col + j)
						a2 = a2 + wv * load_f32x8_ptr(x2 + col + j)
						a3 = a3 + wv * load_f32x8_ptr(x3 + col + j)
					}
				}
				s0 += sc * a0.sum()
				s1 += sc * a1.sum()
				s2 += sc * a2.sum()
				s3 += sc * a3.sum()
				b += q8_block_bytes
			}
			unsafe {
				y0[row] = s0
				y1[row] = s1
				y2[row] = s2
				y3[row] = s3
			}
		}
	}
	for ; t < batch; t++ {
		xt := unsafe { inputs[t * cols..(t + 1) * cols] }
		project_q8_0_range(data, xt, unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

@[direct_array_access]
fn project_q4_k_q8_k_batch_range(data []u8, rows int, acts []Q8KRow, batch int, out_ptr &f32, row_start int, row_end int) {
	blocks := acts[0].scales.len
	row_bytes := blocks * 144
	dp := unsafe { &u8(data.data) }
	mut t := 0
	for ; t + 4 <= batch; t += 4 {
		act0 := &acts[t]
		act1 := &acts[t + 1]
		act2 := &acts[t + 2]
		act3 := &acts[t + 3]
		x0 := unsafe { &i32(act0.quants_i32.data) }
		x1 := unsafe { &i32(act1.quants_i32.data) }
		x2 := unsafe { &i32(act2.quants_i32.data) }
		x3 := unsafe { &i32(act3.quants_i32.data) }
		bp0 := unsafe { &i32(act0.bsums.data) }
		bp1 := unsafe { &i32(act1.bsums.data) }
		bp2 := unsafe { &i32(act2.bsums.data) }
		bp3 := unsafe { &i32(act3.bsums.data) }
		y0 := unsafe { out_ptr + t * rows }
		y1 := unsafe { y0 + rows }
		y2 := unsafe { y1 + rows }
		y3 := unsafe { y2 + rows }
		mut b := row_start * row_bytes
		for row in row_start .. row_end {
			mut s0 := f32(0)
			mut s1 := f32(0)
			mut s2 := f32(0)
			mut s3 := f32(0)
			for blk in 0 .. blocks {
				d := half_to_float(binary.little_endian_u16_at(data, b))
				dmin := half_to_float(binary.little_endian_u16_at(data, b + 2))
				mut td0 := i32(0)
				mut tm0 := i32(0)
				mut td1 := i32(0)
				mut tm1 := i32(0)
				mut td2 := i32(0)
				mut tm2 := i32(0)
				mut td3 := i32(0)
				mut tm3 := i32(0)
				blk_x := blk * 256
				blk_bs := blk * 16
				for pair in 0 .. 4 {
					g0 := pair * 2
					g1 := g0 + 1
					sc0, mn0 := qk_scale_min(dp, b, g0)
					sc1, mn1 := qk_scale_min(dp, b, g1)
					unsafe {
						tm0 += mn0 * (bp0[blk_bs + g0 * 2] + bp0[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp0[blk_bs + g1 * 2] + bp0[blk_bs + g1 * 2 + 1])
						tm1 += mn0 * (bp1[blk_bs + g0 * 2] + bp1[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp1[blk_bs + g1 * 2] + bp1[blk_bs + g1 * 2 + 1])
						tm2 += mn0 * (bp2[blk_bs + g0 * 2] + bp2[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp2[blk_bs + g1 * 2] + bp2[blk_bs + g1 * 2 + 1])
						tm3 += mn0 * (bp3[blk_bs + g0 * 2] + bp3[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp3[blk_bs + g1 * 2] + bp3[blk_bs + g1 * 2 + 1])
					}
					mut a00 := simd.splat_i32x8(0)
					mut a01 := simd.splat_i32x8(0)
					mut a10 := simd.splat_i32x8(0)
					mut a11 := simd.splat_i32x8(0)
					mut a20 := simd.splat_i32x8(0)
					mut a21 := simd.splat_i32x8(0)
					mut a30 := simd.splat_i32x8(0)
					mut a31 := simd.splat_i32x8(0)
					qs_base := b + 16 + pair * 32
					x0_base := blk_x + g0 * 32
					x1_base := blk_x + g1 * 32
					for j := 0; j < 32; j += 8 {
						unsafe {
							p := dp + qs_base + j
							w0 := simd.i32x8(i32(p[0] & 15), i32(p[1] & 15), i32(p[2] & 15),
								i32(p[3] & 15), i32(p[4] & 15), i32(p[5] & 15), i32(p[6] & 15),
								i32(p[7] & 15))
							w1 := simd.i32x8(i32(p[0] >> 4), i32(p[1] >> 4), i32(p[2] >> 4),
								i32(p[3] >> 4), i32(p[4] >> 4), i32(p[5] >> 4), i32(p[6] >> 4),
								i32(p[7] >> 4))
							a00 = a00 + w0 * load_i32x8_ptr(x0 + x0_base + j)
							a01 = a01 + w1 * load_i32x8_ptr(x0 + x1_base + j)
							a10 = a10 + w0 * load_i32x8_ptr(x1 + x0_base + j)
							a11 = a11 + w1 * load_i32x8_ptr(x1 + x1_base + j)
							a20 = a20 + w0 * load_i32x8_ptr(x2 + x0_base + j)
							a21 = a21 + w1 * load_i32x8_ptr(x2 + x1_base + j)
							a30 = a30 + w0 * load_i32x8_ptr(x3 + x0_base + j)
							a31 = a31 + w1 * load_i32x8_ptr(x3 + x1_base + j)
						}
					}
					td0 += sc0 * a00.sum() + sc1 * a01.sum()
					td1 += sc0 * a10.sum() + sc1 * a11.sum()
					td2 += sc0 * a20.sum() + sc1 * a21.sum()
					td3 += sc0 * a30.sum() + sc1 * a31.sum()
				}
				as0 := act0.scales[blk]
				as1 := act1.scales[blk]
				as2 := act2.scales[blk]
				as3 := act3.scales[blk]
				s0 += (d * as0) * f32(td0) - (dmin * as0) * f32(tm0)
				s1 += (d * as1) * f32(td1) - (dmin * as1) * f32(tm1)
				s2 += (d * as2) * f32(td2) - (dmin * as2) * f32(tm2)
				s3 += (d * as3) * f32(td3) - (dmin * as3) * f32(tm3)
				b += 144
			}
			unsafe {
				y0[row] = s0
				y1[row] = s1
				y2[row] = s2
				y3[row] = s3
			}
		}
	}
	for ; t < batch; t++ {
		project_q4_k_q8_k_range(data, &acts[t], unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

@[direct_array_access]
fn project_q6_k_q8_k_batch_range(data []u8, rows int, acts []Q8KRow, batch int, out_ptr &f32, row_start int, row_end int) {
	blocks := acts[0].scales.len
	row_bytes := blocks * 210
	dp := unsafe { &u8(data.data) }
	mut t := 0
	for ; t + 4 <= batch; t += 4 {
		act0 := &acts[t]
		act1 := &acts[t + 1]
		act2 := &acts[t + 2]
		act3 := &acts[t + 3]
		x0 := unsafe { &i32(act0.quants_i32.data) }
		x1 := unsafe { &i32(act1.quants_i32.data) }
		x2 := unsafe { &i32(act2.quants_i32.data) }
		x3 := unsafe { &i32(act3.quants_i32.data) }
		y0 := unsafe { out_ptr + t * rows }
		y1 := unsafe { y0 + rows }
		y2 := unsafe { y1 + rows }
		y3 := unsafe { y2 + rows }
		mut b := row_start * row_bytes
		for row in row_start .. row_end {
			mut s0 := f32(0)
			mut s1 := f32(0)
			mut s2 := f32(0)
			mut s3 := f32(0)
			for blk in 0 .. blocks {
				d := half_to_float(binary.little_endian_u16_at(data, b + 208))
				mut td0 := i32(0)
				mut td1 := i32(0)
				mut td2 := i32(0)
				mut td3 := i32(0)
				blk_x := blk * 256
				for group in 0 .. 8 {
					half := group / 4
					low := b + half * 64 + (group % 2) * 32
					high := b + 128 + half * 32
					shift := 4 * (group % 4 / 2)
					high_shift := 2 * (group % 4)
					in_base := blk_x + group * 32
					sc_lo := unsafe { i32(i8(dp[b + 192 + group * 2])) }
					sc_hi := unsafe { i32(i8(dp[b + 192 + group * 2 + 1])) }
					mut a0_lo := simd.splat_i32x8(0)
					mut a1_lo := simd.splat_i32x8(0)
					mut a2_lo := simd.splat_i32x8(0)
					mut a3_lo := simd.splat_i32x8(0)
					for j := 0; j < 16; j += 8 {
						unsafe {
							lp := dp + low + j
							hp := dp + high + j
							w := simd.i32x8(
								i32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
							)
							a0_lo = a0_lo + w * load_i32x8_ptr(x0 + in_base + j)
							a1_lo = a1_lo + w * load_i32x8_ptr(x1 + in_base + j)
							a2_lo = a2_lo + w * load_i32x8_ptr(x2 + in_base + j)
							a3_lo = a3_lo + w * load_i32x8_ptr(x3 + in_base + j)
						}
					}
					mut a0_hi := simd.splat_i32x8(0)
					mut a1_hi := simd.splat_i32x8(0)
					mut a2_hi := simd.splat_i32x8(0)
					mut a3_hi := simd.splat_i32x8(0)
					for j := 16; j < 32; j += 8 {
						unsafe {
							lp := dp + low + j
							hp := dp + high + j
							w := simd.i32x8(
								i32((int((lp[0] >> shift) & 15) | (int((hp[0] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[1] >> shift) & 15) | (int((hp[1] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[2] >> shift) & 15) | (int((hp[2] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[3] >> shift) & 15) | (int((hp[3] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[4] >> shift) & 15) | (int((hp[4] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[5] >> shift) & 15) | (int((hp[5] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[6] >> shift) & 15) | (int((hp[6] >> high_shift) & 3) << 4)) - 32),
								i32((int((lp[7] >> shift) & 15) | (int((hp[7] >> high_shift) & 3) << 4)) - 32),
							)
							a0_hi = a0_hi + w * load_i32x8_ptr(x0 + in_base + j)
							a1_hi = a1_hi + w * load_i32x8_ptr(x1 + in_base + j)
							a2_hi = a2_hi + w * load_i32x8_ptr(x2 + in_base + j)
							a3_hi = a3_hi + w * load_i32x8_ptr(x3 + in_base + j)
						}
					}
					td0 += sc_lo * a0_lo.sum() + sc_hi * a0_hi.sum()
					td1 += sc_lo * a1_lo.sum() + sc_hi * a1_hi.sum()
					td2 += sc_lo * a2_lo.sum() + sc_hi * a2_hi.sum()
					td3 += sc_lo * a3_lo.sum() + sc_hi * a3_hi.sum()
				}
				s0 += (d * act0.scales[blk]) * f32(td0)
				s1 += (d * act1.scales[blk]) * f32(td1)
				s2 += (d * act2.scales[blk]) * f32(td2)
				s3 += (d * act3.scales[blk]) * f32(td3)
				b += 210
			}
			unsafe {
				y0[row] = s0
				y1[row] = s1
				y2[row] = s2
				y3[row] = s3
			}
		}
	}
	for ; t < batch; t++ {
		project_q6_k_q8_k_range(data, &acts[t], unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

@[direct_array_access]
fn project_q5_k_q8_k_batch_range(data []u8, rows int, acts []Q8KRow, batch int, out_ptr &f32, row_start int, row_end int) {
	blocks := acts[0].scales.len
	row_bytes := blocks * 176
	dp := unsafe { &u8(data.data) }
	mut t := 0
	for ; t + 4 <= batch; t += 4 {
		act0 := &acts[t]
		act1 := &acts[t + 1]
		act2 := &acts[t + 2]
		act3 := &acts[t + 3]
		x0 := unsafe { &i32(act0.quants_i32.data) }
		x1 := unsafe { &i32(act1.quants_i32.data) }
		x2 := unsafe { &i32(act2.quants_i32.data) }
		x3 := unsafe { &i32(act3.quants_i32.data) }
		bp0 := unsafe { &i32(act0.bsums.data) }
		bp1 := unsafe { &i32(act1.bsums.data) }
		bp2 := unsafe { &i32(act2.bsums.data) }
		bp3 := unsafe { &i32(act3.bsums.data) }
		y0 := unsafe { out_ptr + t * rows }
		y1 := unsafe { y0 + rows }
		y2 := unsafe { y1 + rows }
		y3 := unsafe { y2 + rows }
		mut b := row_start * row_bytes
		for row in row_start .. row_end {
			mut s0 := f32(0)
			mut s1 := f32(0)
			mut s2 := f32(0)
			mut s3 := f32(0)
			for blk in 0 .. blocks {
				d := half_to_float(binary.little_endian_u16_at(data, b))
				dmin := half_to_float(binary.little_endian_u16_at(data, b + 2))
				mut td0 := i32(0)
				mut tm0 := i32(0)
				mut td1 := i32(0)
				mut tm1 := i32(0)
				mut td2 := i32(0)
				mut tm2 := i32(0)
				mut td3 := i32(0)
				mut tm3 := i32(0)
				blk_x := blk * 256
				blk_bs := blk * 16
				qh_base := b + 16
				for pair in 0 .. 4 {
					g0 := pair * 2
					g1 := g0 + 1
					sc0, mn0 := qk_scale_min(dp, b, g0)
					sc1, mn1 := qk_scale_min(dp, b, g1)
					unsafe {
						tm0 += mn0 * (bp0[blk_bs + g0 * 2] + bp0[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp0[blk_bs + g1 * 2] + bp0[blk_bs + g1 * 2 + 1])
						tm1 += mn0 * (bp1[blk_bs + g0 * 2] + bp1[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp1[blk_bs + g1 * 2] + bp1[blk_bs + g1 * 2 + 1])
						tm2 += mn0 * (bp2[blk_bs + g0 * 2] + bp2[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp2[blk_bs + g1 * 2] + bp2[blk_bs + g1 * 2 + 1])
						tm3 += mn0 * (bp3[blk_bs + g0 * 2] + bp3[blk_bs + g0 * 2 + 1]) +
							mn1 * (bp3[blk_bs + g1 * 2] + bp3[blk_bs + g1 * 2 + 1])
					}
					mut a00 := simd.splat_i32x8(0)
					mut a01 := simd.splat_i32x8(0)
					mut a10 := simd.splat_i32x8(0)
					mut a11 := simd.splat_i32x8(0)
					mut a20 := simd.splat_i32x8(0)
					mut a21 := simd.splat_i32x8(0)
					mut a30 := simd.splat_i32x8(0)
					mut a31 := simd.splat_i32x8(0)
					qs_base := b + 48 + pair * 32
					x0_base := blk_x + g0 * 32
					x1_base := blk_x + g1 * 32
					for j := 0; j < 32; j += 8 {
						unsafe {
							p := dp + qs_base + j
							q := dp + qh_base + j
							w0 := simd.i32x8(
								i32((p[0] & 15) | (((q[0] >> g0) & 1) << 4)),
								i32((p[1] & 15) | (((q[1] >> g0) & 1) << 4)),
								i32((p[2] & 15) | (((q[2] >> g0) & 1) << 4)),
								i32((p[3] & 15) | (((q[3] >> g0) & 1) << 4)),
								i32((p[4] & 15) | (((q[4] >> g0) & 1) << 4)),
								i32((p[5] & 15) | (((q[5] >> g0) & 1) << 4)),
								i32((p[6] & 15) | (((q[6] >> g0) & 1) << 4)),
								i32((p[7] & 15) | (((q[7] >> g0) & 1) << 4)),
							)
							w1 := simd.i32x8(
								i32((p[0] >> 4) | (((q[0] >> g1) & 1) << 4)),
								i32((p[1] >> 4) | (((q[1] >> g1) & 1) << 4)),
								i32((p[2] >> 4) | (((q[2] >> g1) & 1) << 4)),
								i32((p[3] >> 4) | (((q[3] >> g1) & 1) << 4)),
								i32((p[4] >> 4) | (((q[4] >> g1) & 1) << 4)),
								i32((p[5] >> 4) | (((q[5] >> g1) & 1) << 4)),
								i32((p[6] >> 4) | (((q[6] >> g1) & 1) << 4)),
								i32((p[7] >> 4) | (((q[7] >> g1) & 1) << 4)),
							)
							a00 = a00 + w0 * load_i32x8_ptr(x0 + x0_base + j)
							a01 = a01 + w1 * load_i32x8_ptr(x0 + x1_base + j)
							a10 = a10 + w0 * load_i32x8_ptr(x1 + x0_base + j)
							a11 = a11 + w1 * load_i32x8_ptr(x1 + x1_base + j)
							a20 = a20 + w0 * load_i32x8_ptr(x2 + x0_base + j)
							a21 = a21 + w1 * load_i32x8_ptr(x2 + x1_base + j)
							a30 = a30 + w0 * load_i32x8_ptr(x3 + x0_base + j)
							a31 = a31 + w1 * load_i32x8_ptr(x3 + x1_base + j)
						}
					}
					td0 += sc0 * a00.sum() + sc1 * a01.sum()
					td1 += sc0 * a10.sum() + sc1 * a11.sum()
					td2 += sc0 * a20.sum() + sc1 * a21.sum()
					td3 += sc0 * a30.sum() + sc1 * a31.sum()
				}
				as0 := act0.scales[blk]
				as1 := act1.scales[blk]
				as2 := act2.scales[blk]
				as3 := act3.scales[blk]
				s0 += (d * as0) * f32(td0) - (dmin * as0) * f32(tm0)
				s1 += (d * as1) * f32(td1) - (dmin * as1) * f32(tm1)
				s2 += (d * as2) * f32(td2) - (dmin * as2) * f32(tm2)
				s3 += (d * as3) * f32(td3) - (dmin * as3) * f32(tm3)
				b += 176
			}
			unsafe {
				y0[row] = s0
				y1[row] = s1
				y2[row] = s2
				y3[row] = s3
			}
		}
	}
	for ; t < batch; t++ {
		project_q5_k_q8_k_range(data, &acts[t], unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

fn project_quantized_batch_into_pool(weight &WeightMatrix, inputs []f32, batch int, mut outputs []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(outputs.data) }
	workers := projection_batch_workers_for(weight.rows, weight.cols, batch, thread_limit)
	data := weight.packed
	kind := weight.kind
	rows := weight.rows
	cols := weight.cols
	project_row_stripes_with_pool(rows, workers, pool, fn [data, kind, rows, cols, inputs, batch, out_ptr] (start int, end int) {
		if kind == .q4_0 {
			project_q4_0_batch_range(data, rows, cols, inputs, batch, out_ptr, start, end)
		} else {
			project_q8_0_batch_range(data, rows, cols, inputs, batch, out_ptr, start, end)
		}
	})!
}

fn project_q8_k_batch_into_pool(weight &WeightMatrix, acts []Q8KRow, batch int, mut outputs []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(outputs.data) }
	workers := projection_batch_workers_for(weight.rows, weight.cols, batch, thread_limit)
	data := weight.packed
	kind := weight.kind
	rows := weight.rows
	project_row_stripes_with_pool(rows, workers, pool, fn [data, kind, rows, acts, batch, out_ptr] (start int, end int) {
		match kind {
			.q4_k { project_q4_k_q8_k_batch_range(data, rows, acts, batch, out_ptr, start, end) }
			.q5_k { project_q5_k_q8_k_batch_range(data, rows, acts, batch, out_ptr, start, end) }
			.q6_k { project_q6_k_q8_k_batch_range(data, rows, acts, batch, out_ptr, start, end) }
			else {}
		}
	})!
}
