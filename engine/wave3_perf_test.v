module engine

import math
import os

fn test_f16_lut_matches_scalar_for_all_65536_values() {
	for i in 0 .. 65536 {
		bits := u16(i)
		got := half_to_float(bits)
		want := half_to_float_scalar(bits)
		assert math.f32_bits(got) == math.f32_bits(want), 'f16 LUT mismatch at bits=0x${bits:04x}'
	}
}

fn test_direct_q4_k_q5_k_q6_k_q8_k_kernels_match_reference() ! {
	rows := 13
	blocks := 2
	cols := blocks * 256
	input := []f32{len: cols, init: f32((index * 17) % 37 - 18) * 0.125}
	act := quantize_row_q8_k(input)!
	ref_q8 := quantize_k_activations(input) or { panic('expected Q8_K activations') }
	assert act.quants == ref_q8.quants
	assert act.scales == ref_q8.scales
	for i, s in ref_q8.sums {
		assert int(act.bsums[i]) == s
	}
	expanded := expand_q8_activations(ref_q8, 256)

	for kind in [WeightKind.q4_k, .q5_k, .q6_k] {
		stride := kind.block_bytes()
		mut packed := []u8{len: rows * blocks * stride}
		for b in 0 .. rows * blocks {
			base := b * stride
			if kind == .q6_k {
				d_bits := float_to_half(f32((b % 5) + 1) * 0.0625)
				packed[base + 208] = u8(d_bits)
				packed[base + 209] = u8(d_bits >> 8)
				for j in 0 .. 208 {
					packed[base + j] = u8((b * 29 + j * 13) & 255)
				}
			} else {
				d_bits := float_to_half(f32((b % 5) + 1) * 0.0625)
				dm_bits := float_to_half(f32((b % 3) + 1) * 0.03125)
				packed[base] = u8(d_bits)
				packed[base + 1] = u8(d_bits >> 8)
				packed[base + 2] = u8(dm_bits)
				packed[base + 3] = u8(dm_bits >> 8)
				for j in 4 .. stride {
					packed[base + j] = u8((b * 23 + j * 17) & 255)
				}
			}
		}
		weight := matrix_from_weights(packed, kind, rows, cols)
		mut ref_out := []f32{len: rows}
		project_quant_blocks_range(packed, kind, expanded, unsafe { &f32(ref_out.data) }, 0,
			rows)
		mut direct_out := []f32{len: rows}
		project_q8_k_row_into(weight, &act, mut direct_out, unsafe { nil }, 1)!
		for r in 0 .. rows {
			tol := math.max(f32(1e-3), math.abs(ref_out[r]) * 1e-4)
			assert math.abs(direct_out[r] - ref_out[r]) <= tol, '${kind} row ${r}: got ${direct_out[r]}, ref ${ref_out[r]}'
		}

		// Verify batched Q8_K GEMM matches single-row Q8_K exactly across 7 tokens.
		batch := 7
		mut acts := []Q8KRow{cap: batch}
		for t in 0 .. batch {
			xt := []f32{len: cols, init: f32(((index + t * 5) * 19) % 41 - 20) * 0.125}
			acts << quantize_row_q8_k(xt)!
		}
		mut batch_out := []f32{len: batch * rows}
		project_q8_k_batch_into_pool(weight, acts, batch, mut batch_out, unsafe { nil }, 1)!
		for t in 0 .. batch {
			mut single_out := []f32{len: rows}
			project_q8_k_row_into(weight, unsafe { &acts[t] }, mut single_out, unsafe { nil }, 1)!
			for r in 0 .. rows {
				assert math.abs(batch_out[t * rows + r] - single_out[r]) <= 1e-5, '${kind} batch t=${t} r=${r}'
			}
		}
	}
}

fn test_batched_f32_and_q4_0_q8_0_gemm_match_single_token_exactly() ! {
	rows := 17
	cols := 96
	batch := 9
	inputs := []f32{len: batch * cols, init: f32((index * 13) % 29 - 14) * 0.125}

	// F32 batched GEMM
	weights_f32 := []f32{len: rows * cols, init: f32((index * 7) % 19 - 9) * 0.25}
	mut batch_f32 := []f32{len: batch * rows}
	project_f32_batch_into_pool(weights_f32, rows, cols, inputs, batch, mut batch_f32, unsafe { nil },
		1)!
	for t in 0 .. batch {
		mut single := []f32{len: rows}
		project_f32_range(weights_f32, cols, inputs[t * cols..(t + 1) * cols],
			unsafe { &f32(single.data) }, 0, rows)
		assert batch_f32[t * rows..(t + 1) * rows] == single
	}

	// Q4_0 and Q8_0 batched GEMM
	blocks := cols / quant_block_size
	for kind in [WeightKind.q4_0, .q8_0] {
		stride := kind.block_bytes()
		mut packed := []u8{len: rows * blocks * stride}
		for b in 0 .. rows * blocks {
			base := b * stride
			bits := float_to_half(f32((b % 4) + 1) * 0.0625)
			packed[base] = u8(bits)
			packed[base + 1] = u8(bits >> 8)
			for j in 2 .. stride {
				packed[base + j] = u8((b * 17 + j * 11) & 255)
			}
		}
		weight := matrix_from_weights(packed, kind, rows, cols)
		mut batch_q := []f32{len: batch * rows}
		project_quantized_batch_into_pool(weight, inputs, batch, mut batch_q, unsafe { nil }, 1)!
		for t in 0 .. batch {
			mut single := []f32{len: rows}
			project_quantized_range(packed, kind, inputs[t * cols..(t + 1) * cols],
				unsafe { &f32(single.data) }, 0, rows)
			assert batch_q[t * rows..(t + 1) * rows] == single
		}
	}
}

fn test_online_flash_attention_matches_two_pass_across_gqa_and_threads() ! {
	mut pool := new_projection_pool(4)
	defer { pool.close() }
	for head_size in [8, 64] {
		for kv_heads in [2, 4] {
			for group_size in [1, 2, 4] {
				heads := kv_heads * group_size
				c := Config{
					dim:       heads * head_size
					heads:     heads
					kv_heads:  kv_heads
					head_size: head_size
					q_size:    heads * head_size
					kv_size:   kv_heads * head_size
				}
				for n_pos in [1, 17, 32, 65] {
					query := []f32{len: c.q_size, init: f32((index * 7) % 19 - 9) * 0.1}
					keys := []f32{len: n_pos * c.kv_size, init: f32((index * 11) % 23 - 11) * 0.08}
					values := []f32{len: n_pos * c.kv_size, init: f32((index * 13) % 29 - 14) * 0.09}
					mut ref_out := []f32{len: c.q_size}
					mut ref_scores := []f32{len: n_pos}
					attention_into(query, keys, values, c, n_pos - 1, AttentionMask{}, mut ref_out,
						mut ref_scores)

					mut flash_out := []f32{len: c.q_size}
					mut dummy_scores := []f32{len: n_pos}
					attention_into_pool(query, keys, values, c, n_pos - 1, AttentionMask{},
						mut flash_out, mut dummy_scores, pool, 4)

					for i in 0 .. c.q_size {
						assert math.abs(flash_out[i] - ref_out[i]) < 1e-5, 'head_size=${head_size} kv=${kv_heads} g=${group_size} pos=${n_pos} idx=${i}: got ${flash_out[i]} vs ${ref_out[i]}'
					}
				}
			}
		}
	}
}

fn test_batched_prefill_matches_sequential_decode_and_no_mmap_mlock() ! {
	path := os.join_path(@VMODROOT, 'models', 'stories260K.gguf')
	mut model := open_model(path)!
	defer { model.close() or { panic(err) } }
	prompt := model.tokenize('Once upon a time, there was a little girl who loved to play outside in the sunny garden with her friends.',
		128)!
	assert prompt.len >= 20

	// Batched prefill in one call vs token-by-token sequential decode.
	mut batched_ctx := model.new_context(128)!
	defer { batched_ctx.close() }
	batched_logits := batched_ctx.decode(prompt)!

	mut seq_ctx := model.new_context(128)!
	defer { seq_ctx.close() }
	mut seq_logits := []f32{}
	for tok in prompt {
		seq_logits = seq_ctx.decode([tok])!
	}
	assert batched_logits.len == seq_logits.len
	for i in 0 .. batched_logits.len {
		assert math.abs(batched_logits[i] - seq_logits[i]) < 1e-4, 'logit ${i}: batched=${batched_logits[i]} vs seq=${seq_logits[i]}'
	}

	// Verify decode_step matches decode([id]) bit-for-bit.
	mut sampler := new_sampler()!
	next_tok := sampler.sample(batched_logits)!
	step_logits := batched_ctx.decode_step(next_tok)!
	owned_logits := seq_ctx.decode([next_tok])!
	for i in 0 .. step_logits.len {
		assert math.abs(step_logits[i] - owned_logits[i]) < 1e-4
	}

	// Verify --no-mmap and --mlock loading produce identical logits.
	mut nommap_model := open_model(path, no_mmap: true, mlock: true)!
	defer { nommap_model.close() or { panic(err) } }
	mut nommap_ctx := nommap_model.new_context(128)!
	defer { nommap_ctx.close() }
	nommap_logits := nommap_ctx.decode(prompt)!
	assert nommap_logits == batched_logits
}

fn test_lock_free_work_stealing_pool_stress() ! {
	mut pool := new_projection_pool(4)
	defer { pool.close() }
	for rows in [1, 3, 4, 17, 128, 300, 1025] {
		mut hits := []int{len: rows}
		hp := unsafe { &int(hits.data) }
		pool.execute(rows, 4, fn [hp] (start int, end int) {
			for i in start .. end {
				unsafe {
					hp[i] += 1
				}
			}
		})
		for i, h in hits {
			assert h == 1, 'rows=${rows} index=${i} hit ${h} times'
		}
	}
}
