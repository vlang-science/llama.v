module engine

import math
import simd

const flash_tile_k = 32
const flash_max_gqa_chunk = 8
const attention_parallel_work_threshold = i64(65_536)

// flash_attention_kv_head_8 executes GQA-grouped online-softmax FlashAttention
// for head_size == 8 (such as stories260K), reading each K and V vector once
// per KV head group instead of once per query head and avoiding context-sized
// score arrays.
@[direct_array_access]
fn flash_attention_kv_head_8(qp &f32, kp &f32, vp &f32, rp &f32, kv_head int, group_size int, kv_size int, n_pos int, scale f32) {
	kv_off := kv_head * 8
	q_base_head := kv_head * group_size
	if group_size == 2 {
		// Fast register-resident GQA-2 path: loads each K and V vector once
		// across both query heads with 4x unrolled inner loops and zero unused
		// stack array initialization.
		q0 := load_f32x8_ptr(unsafe { qp + q_base_head * 8 })
		q1 := load_f32x8_ptr(unsafe { qp + (q_base_head + 1) * 8 })
		mut o0 := simd.splat_f32x8(0)
		mut o1 := simd.splat_f32x8(0)
		mut p0 := f32(-3.4028234e38)
		mut p1 := f32(-3.4028234e38)
		mut l0 := f32(0)
		mut l1 := f32(0)
		mut s0 := [flash_tile_k]f32{}
		mut s1 := [flash_tile_k]f32{}
		sp0 := unsafe { &s0[0] }
		sp1 := unsafe { &s1[0] }
		for t0 := 0; t0 < n_pos; t0 += flash_tile_k {
			tlen := if t0 + flash_tile_k <= n_pos { flash_tile_k } else { n_pos - t0 }
			mut k_ptr := unsafe { kp + t0 * kv_size + kv_off }
			mut ti := 0
			for ; ti + 4 <= tlen; ti += 4 {
				unsafe {
					k0 := load_f32x8_ptr(k_ptr)
					k1 := load_f32x8_ptr(k_ptr + kv_size)
					k2 := load_f32x8_ptr(k_ptr + 2 * kv_size)
					k3 := load_f32x8_ptr(k_ptr + 3 * kv_size)
					s0[ti] = (q0 * k0).sum() * scale
					s1[ti] = (q1 * k0).sum() * scale
					s0[ti + 1] = (q0 * k1).sum() * scale
					s1[ti + 1] = (q1 * k1).sum() * scale
					s0[ti + 2] = (q0 * k2).sum() * scale
					s1[ti + 2] = (q1 * k2).sum() * scale
					s0[ti + 3] = (q0 * k3).sum() * scale
					s1[ti + 3] = (q1 * k3).sum() * scale
					k_ptr += 4 * kv_size
				}
			}
			for ; ti < tlen; ti++ {
				kv := load_f32x8_ptr(k_ptr)
				s0[ti] = (q0 * kv).sum() * scale
				s1[ti] = (q1 * kv).sum() * scale
				k_ptr = unsafe { k_ptr + kv_size }
			}

			// Online softmax update for head 0 and head 1.
			mut tm0 := s0[0]
			mut tm1 := s1[0]
			mut i := 0
			if tlen >= 8 {
				mut mv0 := load_f32x8_ptr(sp0)
				mut mv1 := load_f32x8_ptr(sp1)
				i = 8
				for ; i + 8 <= tlen; i += 8 {
					mv0 = mv0.maximum(load_f32x8_ptr(unsafe { sp0 + i }))
					mv1 = mv1.maximum(load_f32x8_ptr(unsafe { sp1 + i }))
				}
				tm0 = mv0.max()
				tm1 = mv1.max()
			}
			for ; i < tlen; i++ {
				if s0[i] > tm0 {
					tm0 = s0[i]
				}
				if s1[i] > tm1 {
					tm1 = s1[i]
				}
			}
			np0 := if tm0 > p0 { tm0 } else { p0 }
			np1 := if tm1 > p1 { tm1 } else { p1 }
			if t0 > 0 {
				if np0 > p0 {
					r0 := f32(math.exp(f64(p0 - np0)))
					o0 = o0 * simd.splat_f32x8(r0)
					l0 *= r0
				}
				if np1 > p1 {
					r1 := f32(math.exp(f64(p1 - np1)))
					o1 = o1 * simd.splat_f32x8(r1)
					l1 *= r1
				}
			}
			p0 = np0
			p1 = np1
			mv0 := simd.splat_f32x8(np0)
			mv1 := simd.splat_f32x8(np1)
			mut sv0 := simd.splat_f32x8(0)
			mut sv1 := simd.splat_f32x8(0)
			i = 0
			for ; i + 8 <= tlen; i += 8 {
				unsafe {
					e0 := simd_exp_f32x8(load_f32x8_ptr(sp0 + i) - mv0)
					e1 := simd_exp_f32x8(load_f32x8_ptr(sp1 + i) - mv1)
					store_f32x8_ptr(sp0 + i, e0)
					store_f32x8_ptr(sp1 + i, e1)
					sv0 = sv0 + e0
					sv1 = sv1 + e1
				}
			}
			mut ts0 := sv0.sum()
			mut ts1 := sv1.sum()
			for ; i < tlen; i++ {
				e0 := f32(math.exp(f64(s0[i] - np0)))
				e1 := f32(math.exp(f64(s1[i] - np1)))
				s0[i] = e0
				s1[i] = e1
				ts0 += e0
				ts1 += e1
			}
			l0 += ts0
			l1 += ts1

			mut v_ptr := unsafe { vp + t0 * kv_size + kv_off }
			ti = 0
			for ; ti + 4 <= tlen; ti += 4 {
				unsafe {
					v0 := load_f32x8_ptr(v_ptr)
					v1 := load_f32x8_ptr(v_ptr + kv_size)
					v2 := load_f32x8_ptr(v_ptr + 2 * kv_size)
					v3 := load_f32x8_ptr(v_ptr + 3 * kv_size)
					o0 = o0 + v0 * simd.splat_f32x8(s0[ti]) +
						v1 * simd.splat_f32x8(s0[ti + 1]) +
						v2 * simd.splat_f32x8(s0[ti + 2]) +
						v3 * simd.splat_f32x8(s0[ti + 3])
					o1 = o1 + v0 * simd.splat_f32x8(s1[ti]) +
						v1 * simd.splat_f32x8(s1[ti + 1]) +
						v2 * simd.splat_f32x8(s1[ti + 2]) +
						v3 * simd.splat_f32x8(s1[ti + 3])
					v_ptr += 4 * kv_size
				}
			}
			for ; ti < tlen; ti++ {
				vv := load_f32x8_ptr(v_ptr)
				o0 = o0 + vv * simd.splat_f32x8(s0[ti])
				o1 = o1 + vv * simd.splat_f32x8(s1[ti])
				v_ptr = unsafe { v_ptr + kv_size }
			}
		}
		store_f32x8_ptr(unsafe { rp + q_base_head * 8 }, o0 * simd.splat_f32x8(f32(1.0) / l0))
		store_f32x8_ptr(unsafe { rp + (q_base_head + 1) * 8 }, o1 * simd.splat_f32x8(f32(1.0) / l1))
		return
	}
	for g_start := 0; g_start < group_size; g_start += flash_max_gqa_chunk {
		g_cnt := if g_start + flash_max_gqa_chunk <= group_size {
			flash_max_gqa_chunk
		} else {
			group_size - g_start
		}
		mut qv := [flash_max_gqa_chunk]simd.F32x8{}
		mut out_v := [flash_max_gqa_chunk]simd.F32x8{}
		mut peak := [flash_max_gqa_chunk]f32{}
		mut sum_l := [flash_max_gqa_chunk]f32{}
		mut tile_scores := [flash_max_gqa_chunk][flash_tile_k]f32{}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			qv[g] = load_f32x8_ptr(unsafe { qp + q_head * 8 })
			out_v[g] = simd.splat_f32x8(0)
			peak[g] = f32(-3.4028234e38)
			sum_l[g] = 0
		}
		for t0 := 0; t0 < n_pos; t0 += flash_tile_k {
			tlen := if t0 + flash_tile_k <= n_pos { flash_tile_k } else { n_pos - t0 }
			mut k_ptr := unsafe { kp + t0 * kv_size + kv_off }
			for ti in 0 .. tlen {
				kv := load_f32x8_ptr(k_ptr)
				for g in 0 .. g_cnt {
					tile_scores[g][ti] = (qv[g] * kv).sum() * scale
				}
				k_ptr = unsafe { k_ptr + kv_size }
			}
			for g in 0 .. g_cnt {
				sp := unsafe { &tile_scores[g][0] }
				mut tmax := tile_scores[g][0]
				mut i := 0
				if tlen >= 8 {
					mut mv := load_f32x8_ptr(sp)
					i = 8
					for ; i + 8 <= tlen; i += 8 {
						mv = mv.maximum(load_f32x8_ptr(unsafe { sp + i }))
					}
					tmax = mv.max()
				}
				for ; i < tlen; i++ {
					if tile_scores[g][i] > tmax {
						tmax = tile_scores[g][i]
					}
				}
				next_peak := if tmax > peak[g] { tmax } else { peak[g] }
				if t0 > 0 && next_peak > peak[g] {
					rescale := f32(math.exp(f64(peak[g] - next_peak)))
					out_v[g] = out_v[g] * simd.splat_f32x8(rescale)
					sum_l[g] *= rescale
				}
				peak[g] = next_peak
				max_vec := simd.splat_f32x8(next_peak)
				mut sv := simd.splat_f32x8(0)
				i = 0
				for ; i + 8 <= tlen; i += 8 {
					unsafe {
						e := simd_exp_f32x8(load_f32x8_ptr(sp + i) - max_vec)
						store_f32x8_ptr(sp + i, e)
						sv = sv + e
					}
				}
				mut tile_sum := sv.sum()
				for ; i < tlen; i++ {
					e := f32(math.exp(f64(tile_scores[g][i] - next_peak)))
					tile_scores[g][i] = e
					tile_sum += e
				}
				sum_l[g] += tile_sum
			}
			mut v_ptr := unsafe { vp + t0 * kv_size + kv_off }
			for ti in 0 .. tlen {
				vv := load_f32x8_ptr(v_ptr)
				for g in 0 .. g_cnt {
					out_v[g] = out_v[g] + vv * simd.splat_f32x8(tile_scores[g][ti])
				}
				v_ptr = unsafe { v_ptr + kv_size }
			}
		}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			inv := simd.splat_f32x8(f32(1.0) / sum_l[g])
			store_f32x8_ptr(unsafe { rp + q_head * 8 }, out_v[g] * inv)
		}
	}
}

// flash_attention_kv_head_general executes GQA-grouped online-softmax
// FlashAttention for arbitrary head_size, streaming K and V once per KV head
// group and keeping per-tile scores in a tiny L1-resident stack buffer.
@[direct_array_access]
fn flash_attention_kv_head_general(qp &f32, kp &f32, vp &f32, rp &f32, kv_head int, group_size int, head_size int, kv_size int, n_pos int, scale f32) {
	kv_off := kv_head * head_size
	q_base_head := kv_head * group_size
	for g_start := 0; g_start < group_size; g_start += flash_max_gqa_chunk {
		g_cnt := if g_start + flash_max_gqa_chunk <= group_size {
			flash_max_gqa_chunk
		} else {
			group_size - g_start
		}
		mut peak := [flash_max_gqa_chunk]f32{}
		mut sum_l := [flash_max_gqa_chunk]f32{}
		mut tile_scores := [flash_max_gqa_chunk][flash_tile_k]f32{}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			unsafe {
				C.memset(rp + q_head * head_size, 0, uint(head_size) * sizeof(f32))
			}
			peak[g] = f32(-3.4028234e38)
			sum_l[g] = 0
		}
		for t0 := 0; t0 < n_pos; t0 += flash_tile_k {
			tlen := if t0 + flash_tile_k <= n_pos { flash_tile_k } else { n_pos - t0 }
			mut k_ptr := unsafe { kp + t0 * kv_size + kv_off }
			for ti in 0 .. tlen {
				for g in 0 .. g_cnt {
					q_ptr := unsafe { qp + (q_base_head + g_start + g) * head_size }
					tile_scores[g][ti] = simd_dot_f32(q_ptr, k_ptr, head_size) * scale
				}
				k_ptr = unsafe { k_ptr + kv_size }
			}
			for g in 0 .. g_cnt {
				sp := unsafe { &tile_scores[g][0] }
				mut tmax := tile_scores[g][0]
				mut i := 0
				if tlen >= 8 {
					mut mv := load_f32x8_ptr(sp)
					i = 8
					for ; i + 8 <= tlen; i += 8 {
						mv = mv.maximum(load_f32x8_ptr(unsafe { sp + i }))
					}
					tmax = mv.max()
				}
				for ; i < tlen; i++ {
					if tile_scores[g][i] > tmax {
						tmax = tile_scores[g][i]
					}
				}
				next_peak := if tmax > peak[g] { tmax } else { peak[g] }
				if t0 > 0 && next_peak > peak[g] {
					rescale := f32(math.exp(f64(peak[g] - next_peak)))
					rv := simd.splat_f32x8(rescale)
					out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
					mut j := 0
					for ; j + 8 <= head_size; j += 8 {
						unsafe {
							store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) * rv)
						}
					}
					for ; j < head_size; j++ {
						unsafe {
							out_ptr[j] *= rescale
						}
					}
					sum_l[g] *= rescale
				}
				peak[g] = next_peak
				max_vec := simd.splat_f32x8(next_peak)
				mut sv := simd.splat_f32x8(0)
				i = 0
				for ; i + 8 <= tlen; i += 8 {
					unsafe {
						e := simd_exp_f32x8(load_f32x8_ptr(sp + i) - max_vec)
						store_f32x8_ptr(sp + i, e)
						sv = sv + e
					}
				}
				mut tile_sum := sv.sum()
				for ; i < tlen; i++ {
					e := f32(math.exp(f64(tile_scores[g][i] - next_peak)))
					tile_scores[g][i] = e
					tile_sum += e
				}
				sum_l[g] += tile_sum
			}
			mut v_ptr := unsafe { vp + t0 * kv_size + kv_off }
			for ti in 0 .. tlen {
				for g in 0 .. g_cnt {
					w := tile_scores[g][ti]
					wv := simd.splat_f32x8(w)
					out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
					mut j := 0
					for ; j + 8 <= head_size; j += 8 {
						unsafe {
							store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) +
								load_f32x8_ptr(v_ptr + j) * wv)
						}
					}
					for ; j < head_size; j++ {
						unsafe {
							out_ptr[j] += w * v_ptr[j]
						}
					}
				}
				v_ptr = unsafe { v_ptr + kv_size }
			}
		}
		for g in 0 .. g_cnt {
			inv := f32(1.0) / sum_l[g]
			inv_v := simd.splat_f32x8(inv)
			out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
			mut j := 0
			for ; j + 8 <= head_size; j += 8 {
				unsafe {
					store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) * inv_v)
				}
			}
			for ; j < head_size; j++ {
				unsafe {
					out_ptr[j] *= inv
				}
			}
		}
	}
}

@[direct_array_access]
fn flash_attention_kv_head_indexed_8(qp &f32, kp &f32, vp &f32, rp &f32, rows []int, kv_head int, group_size int, kv_size int, n_pos int, scale f32) {
	kv_off := kv_head * 8
	q_base_head := kv_head * group_size
	for g_start := 0; g_start < group_size; g_start += flash_max_gqa_chunk {
		g_cnt := if g_start + flash_max_gqa_chunk <= group_size {
			flash_max_gqa_chunk
		} else {
			group_size - g_start
		}
		mut qv := [flash_max_gqa_chunk]simd.F32x8{}
		mut out_v := [flash_max_gqa_chunk]simd.F32x8{}
		mut peak := [flash_max_gqa_chunk]f32{}
		mut sum_l := [flash_max_gqa_chunk]f32{}
		mut tile_scores := [flash_max_gqa_chunk][flash_tile_k]f32{}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			qv[g] = load_f32x8_ptr(unsafe { qp + q_head * 8 })
			out_v[g] = simd.splat_f32x8(0)
			peak[g] = f32(-3.4028234e38)
			sum_l[g] = 0
		}
		for t0 := 0; t0 < n_pos; t0 += flash_tile_k {
			tlen := if t0 + flash_tile_k <= n_pos { flash_tile_k } else { n_pos - t0 }
			for ti in 0 .. tlen {
				row := rows[t0 + ti]
				kv := load_f32x8_ptr(unsafe { kp + row * kv_size + kv_off })
				for g in 0 .. g_cnt {
					tile_scores[g][ti] = (qv[g] * kv).sum() * scale
				}
			}
			for g in 0 .. g_cnt {
				sp := unsafe { &tile_scores[g][0] }
				mut tmax := tile_scores[g][0]
				mut i := 0
				if tlen >= 8 {
					mut mv := load_f32x8_ptr(sp)
					i = 8
					for ; i + 8 <= tlen; i += 8 {
						mv = mv.maximum(load_f32x8_ptr(unsafe { sp + i }))
					}
					tmax = mv.max()
				}
				for ; i < tlen; i++ {
					if tile_scores[g][i] > tmax {
						tmax = tile_scores[g][i]
					}
				}
				next_peak := if tmax > peak[g] { tmax } else { peak[g] }
				if t0 > 0 && next_peak > peak[g] {
					rescale := f32(math.exp(f64(peak[g] - next_peak)))
					out_v[g] = out_v[g] * simd.splat_f32x8(rescale)
					sum_l[g] *= rescale
				}
				peak[g] = next_peak
				max_vec := simd.splat_f32x8(next_peak)
				mut sv := simd.splat_f32x8(0)
				i = 0
				for ; i + 8 <= tlen; i += 8 {
					unsafe {
						e := simd_exp_f32x8(load_f32x8_ptr(sp + i) - max_vec)
						store_f32x8_ptr(sp + i, e)
						sv = sv + e
					}
				}
				mut tile_sum := sv.sum()
				for ; i < tlen; i++ {
					e := f32(math.exp(f64(tile_scores[g][i] - next_peak)))
					tile_scores[g][i] = e
					tile_sum += e
				}
				sum_l[g] += tile_sum
			}
			for ti in 0 .. tlen {
				row := rows[t0 + ti]
				vv := load_f32x8_ptr(unsafe { vp + row * kv_size + kv_off })
				for g in 0 .. g_cnt {
					out_v[g] = out_v[g] + vv * simd.splat_f32x8(tile_scores[g][ti])
				}
			}
		}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			inv := simd.splat_f32x8(f32(1.0) / sum_l[g])
			store_f32x8_ptr(unsafe { rp + q_head * 8 }, out_v[g] * inv)
		}
	}
}

@[direct_array_access]
fn flash_attention_kv_head_indexed_general(qp &f32, kp &f32, vp &f32, rp &f32, rows []int, kv_head int, group_size int, head_size int, kv_size int, n_pos int, scale f32) {
	kv_off := kv_head * head_size
	q_base_head := kv_head * group_size
	for g_start := 0; g_start < group_size; g_start += flash_max_gqa_chunk {
		g_cnt := if g_start + flash_max_gqa_chunk <= group_size {
			flash_max_gqa_chunk
		} else {
			group_size - g_start
		}
		mut peak := [flash_max_gqa_chunk]f32{}
		mut sum_l := [flash_max_gqa_chunk]f32{}
		mut tile_scores := [flash_max_gqa_chunk][flash_tile_k]f32{}
		for g in 0 .. g_cnt {
			q_head := q_base_head + g_start + g
			unsafe {
				C.memset(rp + q_head * head_size, 0, uint(head_size) * sizeof(f32))
			}
			peak[g] = f32(-3.4028234e38)
			sum_l[g] = 0
		}
		for t0 := 0; t0 < n_pos; t0 += flash_tile_k {
			tlen := if t0 + flash_tile_k <= n_pos { flash_tile_k } else { n_pos - t0 }
			for ti in 0 .. tlen {
				row := rows[t0 + ti]
				k_ptr := unsafe { kp + row * kv_size + kv_off }
				for g in 0 .. g_cnt {
					q_ptr := unsafe { qp + (q_base_head + g_start + g) * head_size }
					tile_scores[g][ti] = simd_dot_f32(q_ptr, k_ptr, head_size) * scale
				}
			}
			for g in 0 .. g_cnt {
				sp := unsafe { &tile_scores[g][0] }
				mut tmax := tile_scores[g][0]
				mut i := 0
				if tlen >= 8 {
					mut mv := load_f32x8_ptr(sp)
					i = 8
					for ; i + 8 <= tlen; i += 8 {
						mv = mv.maximum(load_f32x8_ptr(unsafe { sp + i }))
					}
					tmax = mv.max()
				}
				for ; i < tlen; i++ {
					if tile_scores[g][i] > tmax {
						tmax = tile_scores[g][i]
					}
				}
				next_peak := if tmax > peak[g] { tmax } else { peak[g] }
				if t0 > 0 && next_peak > peak[g] {
					rescale := f32(math.exp(f64(peak[g] - next_peak)))
					rv := simd.splat_f32x8(rescale)
					out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
					mut j := 0
					for ; j + 8 <= head_size; j += 8 {
						unsafe {
							store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) * rv)
						}
					}
					for ; j < head_size; j++ {
						unsafe {
							out_ptr[j] *= rescale
						}
					}
					sum_l[g] *= rescale
				}
				peak[g] = next_peak
				max_vec := simd.splat_f32x8(next_peak)
				mut sv := simd.splat_f32x8(0)
				i = 0
				for ; i + 8 <= tlen; i += 8 {
					unsafe {
						e := simd_exp_f32x8(load_f32x8_ptr(sp + i) - max_vec)
						store_f32x8_ptr(sp + i, e)
						sv = sv + e
					}
				}
				mut tile_sum := sv.sum()
				for ; i < tlen; i++ {
					e := f32(math.exp(f64(tile_scores[g][i] - next_peak)))
					tile_scores[g][i] = e
					tile_sum += e
				}
				sum_l[g] += tile_sum
			}
			for ti in 0 .. tlen {
				row := rows[t0 + ti]
				v_ptr := unsafe { vp + row * kv_size + kv_off }
				for g in 0 .. g_cnt {
					w := tile_scores[g][ti]
					wv := simd.splat_f32x8(w)
					out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
					mut j := 0
					for ; j + 8 <= head_size; j += 8 {
						unsafe {
							store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) +
								load_f32x8_ptr(v_ptr + j) * wv)
						}
					}
					for ; j < head_size; j++ {
						unsafe {
							out_ptr[j] += w * v_ptr[j]
						}
					}
				}
			}
		}
		for g in 0 .. g_cnt {
			inv := f32(1.0) / sum_l[g]
			inv_v := simd.splat_f32x8(inv)
			out_ptr := unsafe { rp + (q_base_head + g_start + g) * head_size }
			mut j := 0
			for ; j + 8 <= head_size; j += 8 {
				unsafe {
					store_f32x8_ptr(out_ptr + j, load_f32x8_ptr(out_ptr + j) * inv_v)
				}
			}
			for ; j < head_size; j++ {
				unsafe {
					out_ptr[j] *= inv
				}
			}
		}
	}
}

@[direct_array_access]
fn flash_attention_range(qp &f32, kp &f32, vp &f32, rp &f32, kv_start int, kv_end int, group_size int, head_size int, kv_size int, n_pos int, scale f32) {
	if head_size == 8 {
		for kv_head in kv_start .. kv_end {
			flash_attention_kv_head_8(qp, kp, vp, rp, kv_head, group_size, kv_size, n_pos, scale)
		}
		return
	}
	for kv_head in kv_start .. kv_end {
		flash_attention_kv_head_general(qp, kp, vp, rp, kv_head, group_size, head_size, kv_size,
			n_pos, scale)
	}
}

@[direct_array_access]
fn flash_attention_indexed_range(qp &f32, kp &f32, vp &f32, rp &f32, rows []int, kv_start int, kv_end int, group_size int, head_size int, kv_size int, n_pos int, scale f32) {
	if head_size == 8 {
		for kv_head in kv_start .. kv_end {
			flash_attention_kv_head_indexed_8(qp, kp, vp, rp, rows, kv_head, group_size, kv_size,
				n_pos, scale)
		}
		return
	}
	for kv_head in kv_start .. kv_end {
		flash_attention_kv_head_indexed_general(qp, kp, vp, rp, rows, kv_head, group_size,
			head_size, kv_size, n_pos, scale)
	}
}

@[direct_array_access]
fn attention_into_pool(query []f32, keys []f32, values []f32, c Config, position int, mask AttentionMask, mut result []f32, mut scores []f32, pool &ProjectionPool, thread_limit int) {
	if mask.cells.len == 0 && c.gemma.attention_cap == 0 && c.alibi_slopes.len == 0 {
		n_pos := position + 1
		scale := causal_attention_scale(c)
		group_size := c.heads / c.kv_heads
		head_size := c.head_size
		kv_size := c.kv_size
		qp := unsafe { &f32(query.data) }
		kp := unsafe { &f32(keys.data) }
		vp := unsafe { &f32(values.data) }
		rp := unsafe { &f32(result.data) }
		work := i64(c.heads) * i64(n_pos) * i64(head_size)
		if mask.rows.len > 0 {
			rows := mask.rows
			if !isnil(pool) && c.kv_heads >= 2 && work >= attention_parallel_work_threshold {
				limit := effective_thread_limit(thread_limit)
				workers := math.min(limit, c.kv_heads)
				if workers > 1 {
					mut p := unsafe { pool }
					p.execute_chunks(c.kv_heads, workers, 1, fn [qp, kp, vp, rp, rows, group_size, head_size, kv_size, n_pos, scale] (kv_start int, kv_end int) {
						flash_attention_indexed_range(qp, kp, vp, rp, rows, kv_start, kv_end,
							group_size, head_size, kv_size, n_pos, scale)
					})
					return
				}
			}
			flash_attention_indexed_range(qp, kp, vp, rp, rows, 0, c.kv_heads, group_size,
				head_size, kv_size, n_pos, scale)
			return
		}
		if !isnil(pool) && c.kv_heads >= 2 && work >= attention_parallel_work_threshold {
			limit := effective_thread_limit(thread_limit)
			workers := math.min(limit, c.kv_heads)
			if workers > 1 {
				mut p := unsafe { pool }
				p.execute_chunks(c.kv_heads, workers, 1, fn [qp, kp, vp, rp, group_size, head_size, kv_size, n_pos, scale] (kv_start int, kv_end int) {
					flash_attention_range(qp, kp, vp, rp, kv_start, kv_end, group_size, head_size,
						kv_size, n_pos, scale)
				})
				return
			}
		}
		flash_attention_range(qp, kp, vp, rp, 0, c.kv_heads, group_size, head_size, kv_size, n_pos,
			scale)
		return
	}
	attention_into(query, keys, values, c, position, mask, mut result, mut scores)
}
