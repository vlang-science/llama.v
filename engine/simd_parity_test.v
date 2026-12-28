module engine

import encoding.binary
import math
import os
import simd

fn test_simd_rms_norm_and_heads_match_scalar_across_tail_lengths() {
	for n in [1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
		x := []f32{len: n, init: f32(index % 11 - 5) * 0.25}
		w := []f32{len: n, init: f32(index % 7 + 1) * 0.15}
		eps := f32(1e-5)
		actual := rms_norm(x, w, eps, RmsNormOptions{})
		scale := rms_scale(x, eps)
		for i in 0 .. n {
			expected := x[i] * scale * w[i]
			assert math.abs(actual[i] - expected) < 1e-6
		}

		// Two heads of width n
		mut heads := []f32{cap: 2 * n}
		heads << x
		for v in x {
			heads << -v * 0.5
		}
		mut expected_heads := heads.clone()
		rms_norm_heads(mut heads, w, eps, RmsNormOptions{})
		for start := 0; start < expected_heads.len; start += n {
			s := rms_scale(expected_heads[start..start + n], eps)
			for i in 0 .. n {
				expected_heads[start + i] = expected_heads[start + i] * s * w[i]
				assert math.abs(heads[start + i] - expected_heads[start + i]) < 1e-6
			}
		}
	}
}

fn test_simd_softmax_silu_mul_and_apply_scales_match_scalar() {
	for n in [1, 3, 7, 8, 9, 15, 16, 17, 33] {
		mut sm := []f32{len: n, init: f32(index % 9 - 4) * 0.35}
		mut sm_ref := sm.clone()
		softmax(mut sm)

		mut mx := sm_ref[0]
		for v in sm_ref {
			if v > mx {
				mx = v
			}
		}
		mut total := f64(0)
		for i in 0 .. n {
			sm_ref[i] = f32(math.exp(f64(sm_ref[i] - mx)))
			total += sm_ref[i]
		}
		for i in 0 .. n {
			sm_ref[i] /= f32(total)
			assert math.abs(sm[i] - sm_ref[i]) < 1e-5
		}

		mut gate := []f32{len: n, init: f32(index - 3) * 0.2}
		up := []f32{len: n, init: f32(index % 7 - 3) * 0.3}
		gate_ref := []f32{len: n, init: gate[index] * sigmoid(gate[index]) * up[index]}
		silu_fused_mul_in_place(mut gate, up)
		for i in 0 .. n {
			assert math.abs(gate[i] - gate_ref[i]) < 1e-5
		}

		mut out_uniform := []f32{len: n, init: f32(index + 1) * 0.5}
		w_uniform := WeightMatrix{
			scales: [f32(1.75)]
		}
		w_uniform.apply_scales(mut out_uniform)
		for i in 0 .. n {
			assert math.abs(out_uniform[i] - f32(i + 1) * 0.5 * 1.75) < 1e-6
		}

		scales_vec := []f32{len: n, init: f32(index % 4 + 1) * 0.25}
		mut out_vec := []f32{len: n, init: f32(index + 1) * 0.5}
		w_vec := WeightMatrix{
			scales: scales_vec
		}
		w_vec.apply_scales(mut out_vec)
		for i in 0 .. n {
			assert math.abs(out_vec[i] - f32(i + 1) * 0.5 * scales_vec[i]) < 1e-6
		}
	}
}

fn test_simd_q8_0_and_q4_0_projection_match_scalar() {
	rows := 5
	blocks := 3
	cols := blocks * quant_block_size
	input := []f32{len: cols, init: f32((index * 17) % 29 - 14) / 8.0}

	// Q8_0 parity
	mut q8_data := []u8{cap: rows * blocks * q8_block_bytes}
	for b in 0 .. rows * blocks {
		q8_data << binary.little_endian_get_u16(float_to_half(f32(b % 5 + 1) / 16.0))
		for j in 0 .. quant_block_size {
			q8_data << u8(i8((b * 13 + j * 7) % 127 - 63))
		}
	}
	mut q8_simd := []f32{len: rows}
	project_q8_0_range(q8_data, input, unsafe { &f32(q8_simd.data) }, 0, rows)
	mut block := 0
	for r in 0 .. rows {
		mut sum := f32(0)
		for col := 0; col < cols; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(q8_data, block))
			mut dot := f32(0)
			for j in 0 .. quant_block_size {
				dot += f32(i8(q8_data[block + 2 + j])) * input[col + j]
			}
			sum += scale * dot
			block += q8_block_bytes
		}
		assert math.abs(q8_simd[r] - sum) < 1e-4
	}

	// Q4_0 parity
	mut q4_data := []u8{cap: rows * blocks * q4_block_bytes}
	for b in 0 .. rows * blocks {
		q4_data << binary.little_endian_get_u16(float_to_half(f32(b % 4 + 1) / 8.0))
		for j in 0 .. quant_block_size / 2 {
			lo := u8((b + j * 3) & 15)
			hi := u8((b * 5 + j) & 15)
			q4_data << (lo | (hi << 4))
		}
	}
	mut q4_simd := []f32{len: rows}
	project_q4_0_range(q4_data, input, unsafe { &f32(q4_simd.data) }, 0, rows)
	block = 0
	for r in 0 .. rows {
		mut sum := f32(0)
		for col := 0; col < cols; col += quant_block_size {
			scale := half_to_float(binary.little_endian_u16_at(q4_data, block))
			mut lo_sum := f32(0)
			mut hi_sum := f32(0)
			for j in 0 .. quant_block_size / 2 {
				v := q4_data[block + 2 + j]
				lo_sum += f32(int(v & 15) - 8) * input[col + j]
				hi_sum += f32(int(v >> 4) - 8) * input[col + quant_block_size / 2 + j]
			}
			sum += scale * (lo_sum + hi_sum)
			block += q4_block_bytes
		}
		assert math.abs(q4_simd[r] - sum) < 1e-4
	}
}

fn test_simd_exp_accuracy_and_underflow() {
	xs := [f32(-100.0), -87.0, -10.0, -1.5, -0.1, 0.0, 0.5, 10.0]
	v := simd.load_f32x8_at(xs, 0)
	got := simd_exp_f32x8(v).to_array()
	assert got[0] == 0.0
	for i in 1 .. 8 {
		expected := f32(math.exp(f64(xs[i])))
		rel := math.abs(got[i] - expected) / math.max(expected, f32(1e-30))
		assert rel < 1e-6, 'exp(${xs[i]}): got ${got[i]}, expected ${expected}, rel ${rel}'
	}
	inf_v := simd.splat_f32x8(f32(math.inf(-1)))
	inf_got := simd_exp_f32x8(inf_v).to_array()
	for lane in inf_got {
		assert lane == 0.0
	}
}

fn test_simd_f32_matvec_4row_matches_scalar_across_shapes() ! {
	for rows in [1, 2, 3, 4, 5, 7, 8, 9, 64] {
		for cols in [1, 7, 8, 9, 15, 16, 17, 64] {
			weights := []f32{len: rows * cols, init: f32((index * 13) % 29 - 14) * 0.125}
			input := []f32{len: cols, init: f32((index * 7) % 19 - 9) * 0.25}
			mut actual := []f32{len: rows}
			project_f32_into_pool(weights, rows, cols, input, mut actual, unsafe { nil }, 0)!
			for r in 0 .. rows {
				mut expected := f32(0)
				for c in 0 .. cols {
					expected += weights[r * cols + c] * input[c]
				}
				assert math.abs(actual[r] - expected) < 1e-4, 'shape ${rows}x${cols} row ${r}'
			}
		}
	}
}

fn test_simd_q4_k_and_q6_k_projection_match_scalar() {
	rows := 5
	blocks := 2
	cols := blocks * 256
	input := []f32{len: cols, init: f32((index * 11) % 23 - 11) * 0.125}
	for kind in [WeightKind.q4_k, .q6_k] {
		stride := kind.block_bytes()
		mut packed := []u8{len: rows * blocks * stride}
		for b in 0 .. rows * blocks {
			base := b * stride
			if kind == .q6_k {
				packed[base + 209] = 0x38
			} else {
				packed[base + 1] = 0x38
				packed[base + 3] = 0x34
			}
			for j in 4 .. stride - 2 {
				packed[base + j] = u8((b * 17 + j * 13) & 255)
			}
		}
		mut actual := []f32{len: rows}
		project_quantized_range(packed, kind, input, unsafe { &f32(actual.data) }, 0, rows)
		mut expected := []f32{len: rows}
		project_quant_blocks_range(packed, kind, input, unsafe { &f32(expected.data) }, 0, rows)
		for r in 0 .. rows {
			assert math.abs(actual[r] - expected[r]) < 1e-3, '${kind} row ${r}: got ${actual[r]}, expected ${expected[r]}'
		}
	}
}

fn test_pure_greedy_sampler_fast_path_and_candidates() ! {
	mut sampler := new_sampler()!
	logits := [f32(-1.0), 2.5, 2.5, -5.0]
	id := sampler.sample(logits)!
	assert id == 1
	cands := sampler.candidates()
	assert cands.len == 4
	assert cands[1].probability == 1 && cands[0].probability == 0 && cands[2].probability == 0
	if _ := sampler.sample([f32(math.inf(-1)), f32(math.inf(-1))]) {
		assert false, 'all-masked greedy logits should fail'
	}
	if _ := sampler.sample([f32(1.0), f32(math.nan())]) {
		assert false, 'NaN greedy logits should fail'
	}
	if _ := sampler.sample([f32(1.0), f32(math.inf(1))]) {
		assert false, '+Inf greedy logits should fail'
	}
}

fn test_q8_activation_simd_dots_match_scalar_and_f32_tolerance() ! {
	rows := 13
	blocks := 4
	cols := blocks * quant_block_size
	input := []f32{len: cols, init: f32((index * 19) % 41 - 20) * 0.125}
	act := quantize_row_q8_0(input)!
	assert act.quants.len == cols
	assert act.quants_i32.len == cols
	assert act.scales.len == blocks
	ref_q8 := quantize_q8_0_activations(input) or { panic('expected Q8_0 activations') }
	assert act.quants == ref_q8.quants
	assert act.scales == ref_q8.scales

	for kind in [WeightKind.q4_0, .q8_0] {
		stride := kind.block_bytes()
		mut packed := []u8{len: rows * blocks * stride}
		for b in 0 .. rows * blocks {
			base := b * stride
			scale_bits := float_to_half(f32((b % 7) + 1) * 0.0625)
			packed[base] = u8(scale_bits)
			packed[base + 1] = u8(scale_bits >> 8)
			for j in 2 .. stride {
				packed[base + j] = u8((b * 23 + j * 11) & 255)
			}
		}
		weight := matrix_from_weights(packed, kind, rows, cols)
		mut scalar_q8 := []f32{len: rows}
		project_with_q8_0_range(weight, ref_q8, unsafe { &f32(scalar_q8.data) }, 0, rows)
		mut simd_q8 := []f32{len: rows}
		project_q8_row_into(weight, &act, mut simd_q8, unsafe { nil }, 1)!
		mut f32_out := []f32{len: rows}
		project_quantized_range(packed, kind, input, unsafe { &f32(f32_out.data) }, 0, rows)
		for r in 0 .. rows {
			// Integer SIMD dot must match scalar integer dot exactly.
			assert simd_q8[r] == scalar_q8[r], '${kind} row ${r}: simd ${simd_q8[r]} != scalar ${scalar_q8[r]}'
			// Quantized activation dot must stay within Q8_0 quantization tolerance of F32.
			tol := math.max(f32(0.05), math.abs(f32_out[r]) * 0.03)
			assert math.abs(simd_q8[r] - f32_out[r]) <= tol, '${kind} row ${r}: q8 ${simd_q8[r]} vs f32 ${f32_out[r]}'
		}
	}
}

fn test_persistent_projection_pool_matches_serial() ! {
	mut pool := new_projection_pool(4)
	defer { pool.close() }
	for rows in [17, 128, 257] {
		cols := 256
		weights := []f32{len: rows * cols, init: f32((index * 7) % 17 - 8) * 0.125}
		input := []f32{len: cols, init: f32((index * 11) % 13 - 6) * 0.25}
		mut serial := []f32{len: rows}
		project_f32_range(weights, cols, input, unsafe { &f32(serial.data) }, 0, rows)
		mut pooled := []f32{len: rows}
		project_f32_into_pool(weights, rows, cols, input, mut pooled, pool, 4)!
		assert pooled == serial
	}
}

fn test_context_truncate_prefix_matches_fresh_decode() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	assert model.param_count() > 0
	assert model.file_size_bytes() > 0
	assert model.file_type_name() == 'F32'
	assert !model.has_recurrent_layers()

	p1 := model.tokenize('Once upon a time, there was a little girl', 64)!
	p2 := model.tokenize('Once upon a time, there was a brave boy', 64)!
	mut common := 0
	for common < p1.len && common < p2.len && p1[common] == p2[common] {
		common++
	}
	assert common >= 4

	mut reused := model.new_context(64)!
	defer { reused.close() }
	reused.decode(p1)!
	assert reused.position() == p1.len
	reused.truncate_prefix(common)!
	assert reused.position() == common
	reused_logits := reused.decode(p2[common..])!

	mut fresh := model.new_context(64)!
	defer { fresh.close() }
	fresh_logits := fresh.decode(p2)!
	assert reused_logits == fresh_logits
	detok := model.detokenize(p2)
	assert detok.trim_space() == 'Once upon a time, there was a brave boy'
}
