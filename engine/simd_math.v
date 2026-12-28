module engine

import math
import simd

@[inline]
fn load_f32x8_ptr(p &f32) simd.F32x8 {
	mut r := simd.F32x8{}
	unsafe {
		C.memcpy(&r, p, 32)
	}
	return r
}

@[inline]
fn store_f32x8_ptr(p &f32, v simd.F32x8) {
	unsafe {
		C.memcpy(p, &v, 32)
	}
}

@[inline]
fn i32x8_bits_to_f32x8(v simd.I32x8) simd.F32x8 {
	mut r := simd.F32x8{}
	unsafe {
		C.memcpy(&r, &v, 32)
	}
	return r
}

@[inline]
fn load_i32x8_ptr(p &i32) simd.I32x8 {
	mut r := simd.I32x8{}
	unsafe {
		C.memcpy(&r, p, 32)
	}
	return r
}

// simd_exp_f32x8 computes e^x for 8 lanes in pure V using Cody-Waite range
// reduction, a degree-6 polynomial on [-ln(2)/2, ln(2)/2], and IEEE-754
// exponent scaling. Max relative error is under 2e-7 across normal outputs;
// inputs below -87.33654 (including -Inf) flush cleanly to 0.
@[inline]
fn simd_exp_f32x8(x simd.F32x8) simd.F32x8 {
	lo := simd.splat_f32x8(-87.33654)
	hi := simd.splat_f32x8(88.37626)
	xc := x.maximum(lo).minimum(hi)

	inv_ln2 := simd.splat_f32x8(1.4426950408889634)
	magic := simd.splat_f32x8(12582912.0)
	kf := (xc * inv_ln2 + magic) - magic
	k := kf.to_i32x8()

	ln2_hi := simd.splat_f32x8(0.693359375)
	ln2_lo := simd.splat_f32x8(-2.12194440e-4)
	r := (xc - kf * ln2_hi) - kf * ln2_lo

	c2 := simd.splat_f32x8(0.5)
	c3 := simd.splat_f32x8(0.16666667)
	c4 := simd.splat_f32x8(0.041666668)
	c5 := simd.splat_f32x8(0.008333334)
	c6 := simd.splat_f32x8(0.0013888889)
	one := simd.splat_f32x8(1.0)

	p := c5 + r * c6
	p4 := c4 + r * p
	p3 := c3 + r * p4
	p2 := c2 + r * p3
	poly := one + r + (r * r) * p2

	pow2k := i32x8_bits_to_f32x8((k + simd.splat_i32x8(127)).shl(23))
	res := poly * pow2k
	return simd.select_f32x8(x.lt(lo), simd.splat_f32x8(0), res)
}

// simd_add_in_place adds src into dst elementwise: dst[i] += src[i].
@[direct_array_access]
fn simd_add_in_place(mut dst []f32, src []f32) {
	n := src.len
	if n == 0 {
		return
	}
	dp := unsafe { &f32(dst.data) }
	sp := unsafe { &f32(src.data) }
	mut i := 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			store_f32x8_ptr(dp + i, load_f32x8_ptr(dp + i) + load_f32x8_ptr(sp + i))
		}
	}
	for ; i < n; i++ {
		dst[i] += src[i]
	}
}

// simd_axpy_in_place computes dst[i] += alpha * src[i].
@[direct_array_access]
fn simd_axpy_in_place(alpha f32, src []f32, mut dst []f32) {
	n := src.len
	if n == 0 {
		return
	}
	av := simd.splat_f32x8(alpha)
	dp := unsafe { &f32(dst.data) }
	sp := unsafe { &f32(src.data) }
	mut i := 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			store_f32x8_ptr(dp + i, load_f32x8_ptr(dp + i) + load_f32x8_ptr(sp + i) * av)
		}
	}
	for ; i < n; i++ {
		dst[i] += alpha * src[i]
	}
}

// simd_dot_f32 computes the dot product of a[a_off..a_off+n] and b[b_off..b_off+n].
@[direct_array_access; inline]
fn simd_dot_f32(a_ptr &f32, b_ptr &f32, n int) f32 {
	mut acc := simd.splat_f32x8(0)
	mut i := 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			acc = acc + load_f32x8_ptr(a_ptr + i) * load_f32x8_ptr(b_ptr + i)
		}
	}
	mut s := acc.sum()
	for ; i < n; i++ {
		unsafe {
			s += a_ptr[i] * b_ptr[i]
		}
	}
	return s
}

// simd_softmax_in_place normalizes values[..n] in place with pure-V SIMD exp.
@[direct_array_access]
fn simd_softmax_in_place(mut values []f32, n int) {
	if n <= 0 {
		return
	}
	vp := unsafe { &f32(values.data) }
	mut maximum := values[0]
	mut i := 0
	if n >= 8 {
		mut max_v := load_f32x8_ptr(vp)
		i = 8
		for ; i + 8 <= n; i += 8 {
			max_v = max_v.maximum(load_f32x8_ptr(unsafe { vp + i }))
		}
		maximum = max_v.max()
	}
	for ; i < n; i++ {
		v := values[i]
		if v > maximum {
			maximum = v
		}
	}

	max_vec := simd.splat_f32x8(maximum)
	mut sum_v := simd.splat_f32x8(0)
	i = 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			e := simd_exp_f32x8(load_f32x8_ptr(vp + i) - max_vec)
			store_f32x8_ptr(vp + i, e)
			sum_v = sum_v + e
		}
	}
	mut total := sum_v.sum()
	for ; i < n; i++ {
		e := f32(math.exp(f64(values[i] - maximum)))
		values[i] = e
		total += e
	}

	inv := f32(1.0) / total
	inv_v := simd.splat_f32x8(inv)
	i = 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			store_f32x8_ptr(vp + i, load_f32x8_ptr(vp + i) * inv_v)
		}
	}
	for ; i < n; i++ {
		values[i] *= inv
	}
}

// silu_fused_mul_in_place computes gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// in place with zero temporary allocations.
@[direct_array_access]
fn silu_fused_mul_in_place(mut gate []f32, up []f32) {
	n := gate.len
	if n == 0 {
		return
	}
	gp := unsafe { &f32(gate.data) }
	up_ptr := unsafe { &f32(up.data) }
	one := simd.splat_f32x8(1.0)
	zero := simd.splat_f32x8(0.0)
	neg_lo := simd.splat_f32x8(-87.33654)
	mut i := 0
	for ; i + 8 <= n; i += 8 {
		unsafe {
			g := load_f32x8_ptr(gp + i)
			u := load_f32x8_ptr(up_ptr + i)
			res := (g * u) / (one + simd_exp_f32x8(g.neg()))
			store_f32x8_ptr(gp + i, simd.select_f32x8(g.lt(neg_lo), zero, res))
		}
	}
	for ; i < n; i++ {
		g := gate[i]
		gate[i] = g * sigmoid(g) * up[i]
	}
}

// project_f32_range computes out_ptr[row_start..row_end] = weights * input
// using 4-row-blocked simd.F32x8 accumulation so input loads are shared across
// 4 output rows and 4 independent FMA pipelines hide latency.
@[direct_array_access]
fn project_f32_range(weights []f32, cols int, input []f32, out_ptr &f32, row_start int, row_end int) {
	wp := unsafe { &f32(weights.data) }
	xp := unsafe { &f32(input.data) }
	mut r := row_start
	for ; r + 4 <= row_end; r += 4 {
		w0 := unsafe { wp + r * cols }
		w1 := unsafe { w0 + cols }
		w2 := unsafe { w1 + cols }
		w3 := unsafe { w2 + cols }
		mut acc0 := simd.splat_f32x8(0)
		mut acc1 := simd.splat_f32x8(0)
		mut acc2 := simd.splat_f32x8(0)
		mut acc3 := simd.splat_f32x8(0)
		mut k := 0
		for ; k + 8 <= cols; k += 8 {
			unsafe {
				xv := load_f32x8_ptr(xp + k)
				acc0 = acc0 + load_f32x8_ptr(w0 + k) * xv
				acc1 = acc1 + load_f32x8_ptr(w1 + k) * xv
				acc2 = acc2 + load_f32x8_ptr(w2 + k) * xv
				acc3 = acc3 + load_f32x8_ptr(w3 + k) * xv
			}
		}
		mut s0 := acc0.sum()
		mut s1 := acc1.sum()
		mut s2 := acc2.sum()
		mut s3 := acc3.sum()
		for ; k < cols; k++ {
			unsafe {
				x := xp[k]
				s0 += w0[k] * x
				s1 += w1[k] * x
				s2 += w2[k] * x
				s3 += w3[k] * x
			}
		}
		unsafe {
			out_ptr[r] = s0
			out_ptr[r + 1] = s1
			out_ptr[r + 2] = s2
			out_ptr[r + 3] = s3
		}
	}
	for ; r < row_end; r++ {
		w0 := unsafe { wp + r * cols }
		mut acc0 := simd.splat_f32x8(0)
		mut k := 0
		for ; k + 8 <= cols; k += 8 {
			unsafe {
				acc0 = acc0 + load_f32x8_ptr(w0 + k) * load_f32x8_ptr(xp + k)
			}
		}
		mut s0 := acc0.sum()
		for ; k < cols; k++ {
			unsafe {
				s0 += w0[k] * xp[k]
			}
		}
		unsafe {
			out_ptr[r] = s0
		}
	}
}

fn project_f32_into_pool(weights []f32, rows int, cols int, input []f32, mut output []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(output.data) }
	workers := projection_workers_for(rows, cols, thread_limit)
	if workers <= 1 {
		project_f32_range(weights, cols, input, out_ptr, 0, rows)
		return
	}
	project_row_stripes_with_pool(rows, workers, pool, fn [weights, cols, input, out_ptr] (start int, end int) {
		project_f32_range(weights, cols, input, out_ptr, start, end)
	})!
}

// project_f32_batch_range computes outputs[t, r] = sum_k weights[r, k] * inputs[t, k]
// for r in [row_start, row_end) and t in [0, batch) using a 2-row x 4-token
// register-blocked micro-kernel (13 live F32x8 registers, zero spills on AVX2)
// that preserves the exact per-(row, token) summation order of project_f32_range.
@[direct_array_access]
fn project_f32_batch_range(weights []f32, rows int, cols int, inputs []f32, batch int, out_ptr &f32, row_start int, row_end int) {
	wp := unsafe { &f32(weights.data) }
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
		mut r := row_start
		for ; r + 2 <= row_end; r += 2 {
			w0 := unsafe { wp + r * cols }
			w1 := unsafe { w0 + cols }
			mut a00 := simd.splat_f32x8(0)
			mut a01 := simd.splat_f32x8(0)
			mut a02 := simd.splat_f32x8(0)
			mut a03 := simd.splat_f32x8(0)
			mut a10 := simd.splat_f32x8(0)
			mut a11 := simd.splat_f32x8(0)
			mut a12 := simd.splat_f32x8(0)
			mut a13 := simd.splat_f32x8(0)
			mut k := 0
			for ; k + 8 <= cols; k += 8 {
				unsafe {
					x0v := load_f32x8_ptr(x0 + k)
					x1v := load_f32x8_ptr(x1 + k)
					x2v := load_f32x8_ptr(x2 + k)
					x3v := load_f32x8_ptr(x3 + k)
					w0v := load_f32x8_ptr(w0 + k)
					a00 = a00 + w0v * x0v
					a01 = a01 + w0v * x1v
					a02 = a02 + w0v * x2v
					a03 = a03 + w0v * x3v
					w1v := load_f32x8_ptr(w1 + k)
					a10 = a10 + w1v * x0v
					a11 = a11 + w1v * x1v
					a12 = a12 + w1v * x2v
					a13 = a13 + w1v * x3v
				}
			}
			mut s00 := a00.sum()
			mut s01 := a01.sum()
			mut s02 := a02.sum()
			mut s03 := a03.sum()
			mut s10 := a10.sum()
			mut s11 := a11.sum()
			mut s12 := a12.sum()
			mut s13 := a13.sum()
			for ; k < cols; k++ {
				unsafe {
					v0 := w0[k]
					v1 := w1[k]
					xv0 := x0[k]
					xv1 := x1[k]
					xv2 := x2[k]
					xv3 := x3[k]
					s00 += v0 * xv0
					s01 += v0 * xv1
					s02 += v0 * xv2
					s03 += v0 * xv3
					s10 += v1 * xv0
					s11 += v1 * xv1
					s12 += v1 * xv2
					s13 += v1 * xv3
				}
			}
			unsafe {
				y0[r] = s00
				y1[r] = s01
				y2[r] = s02
				y3[r] = s03
				y0[r + 1] = s10
				y1[r + 1] = s11
				y2[r + 1] = s12
				y3[r + 1] = s13
			}
		}
		for ; r < row_end; r++ {
			w0 := unsafe { wp + r * cols }
			mut a00 := simd.splat_f32x8(0)
			mut a01 := simd.splat_f32x8(0)
			mut a02 := simd.splat_f32x8(0)
			mut a03 := simd.splat_f32x8(0)
			mut k := 0
			for ; k + 8 <= cols; k += 8 {
				unsafe {
					w0v := load_f32x8_ptr(w0 + k)
					a00 = a00 + w0v * load_f32x8_ptr(x0 + k)
					a01 = a01 + w0v * load_f32x8_ptr(x1 + k)
					a02 = a02 + w0v * load_f32x8_ptr(x2 + k)
					a03 = a03 + w0v * load_f32x8_ptr(x3 + k)
				}
			}
			mut s00 := a00.sum()
			mut s01 := a01.sum()
			mut s02 := a02.sum()
			mut s03 := a03.sum()
			for ; k < cols; k++ {
				unsafe {
					v0 := w0[k]
					s00 += v0 * x0[k]
					s01 += v0 * x1[k]
					s02 += v0 * x2[k]
					s03 += v0 * x3[k]
				}
			}
			unsafe {
				y0[r] = s00
				y1[r] = s01
				y2[r] = s02
				y3[r] = s03
			}
		}
	}
	for ; t < batch; t++ {
		xt := unsafe { inputs[t * cols..(t + 1) * cols] }
		project_f32_range(weights, cols, xt, unsafe { out_ptr + t * rows }, row_start, row_end)
	}
}

fn project_f32_batch_into_pool(weights []f32, rows int, cols int, inputs []f32, batch int, mut outputs []f32, pool &ProjectionPool, thread_limit int) ! {
	out_ptr := unsafe { &f32(outputs.data) }
	workers := projection_batch_workers_for(rows, cols, batch, thread_limit)
	if workers <= 1 {
		project_f32_batch_range(weights, rows, cols, inputs, batch, out_ptr, 0, rows)
		return
	}
	project_row_stripes_with_pool(rows, workers, pool, fn [weights, rows, cols, inputs, batch, out_ptr] (start int, end int) {
		project_f32_batch_range(weights, rows, cols, inputs, batch, out_ptr, start, end)
	})!
}
